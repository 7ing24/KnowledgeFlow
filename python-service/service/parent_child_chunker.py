"""语义感知父子块切分器

父块生成（两阶段）：
  1. MarkdownHeaderTextSplitter 大纲粗切（提取 h1/h2/h3 并组装 breadcrumb）
  2. SemanticChunker 语义细切（针对超长小节或无大纲扁平文档）；无 embeddings 时降级为 RecursiveCharacterTextSplitter

子块生成：
  RecursiveCharacterTextSplitter 机械细切（小粒度保证检索精准），完整继承父块大纲元数据。

子块 embed 进 Milvus 做检索，父块存 MySQL 做 LLM 上下文。
"""

import os
import logging
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

logger = logging.getLogger(__name__)


class ParentChildChunker:
    """语义感知父子块切分器

    父块: 大纲粗切 (注入 breadcrumb) → 语义细切 → 存入 MySQL，检索时作为 LLM 上下文
    子块: 递归切分 → 继承父块元数据 → embed 存入 Milvus，做精准语义检索
    """

    def __init__(
        self,
        embeddings: Embeddings = None,
        parent_chunk_size: int = 1000,
        parent_chunk_overlap: int = 100,
        child_chunk_size: int = 300,
        child_chunk_overlap: int = 50,
        semantic_breakpoint_type: str = "percentile",
        semantic_breakpoint_amount: float = 90.0,
        semantic_buffer_size: int = 1,
    ):
        self.embeddings = embeddings
        self.parent_chunk_size = parent_chunk_size

        # 第一阶段：大纲先验粗切（支持 h1 ~ h4）
        self.headers_to_split_on = [
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
            ("####", "h4"),
        ]
        self.outline_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )

        # 第二阶段：语义细切（有 embeddings 时）
        self._semantic_splitter = None
        if embeddings:
            try:
                from langchain_experimental.text_splitter import SemanticChunker
                self._semantic_splitter = SemanticChunker(
                    embeddings,
                    buffer_size=semantic_buffer_size,
                    breakpoint_threshold_type=semantic_breakpoint_type,
                    breakpoint_threshold_amount=semantic_breakpoint_amount,
                )
            except Exception as e:
                logger.warning(f"SemanticChunker init failed, will use recursive fallback: {e}")

        # 语义切分降级 / 递归切分
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )

        # 子块切分器
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )

        logger.info(
            f"ParentChildChunker initialized: "
            f"parent_size={parent_chunk_size}, child_size={child_chunk_size}, "
            f"semantic={'enabled' if self._semantic_splitter else 'disabled (recursive fallback)'}"
        )

    # =========================================================================
    # 辅助方法：面包屑构建
    # =========================================================================

    def _build_breadcrumb(self, metadata: dict, default_source: str) -> str:
        """从 metadata 中按 h1 -> h4 提取标题，拼接为面包屑路径"""
        headers = []
        for _, key in self.headers_to_split_on:
            val = metadata.get(key)
            if val and str(val).strip():
                headers.append(str(val).strip())

        if headers:
            return " > ".join(headers)

        # 兜底：纯文本/扁平PDF/无标题图片，回退为 "文件名 > 第 N 页" 或 "文件名"
        file_name = os.path.basename(default_source) if default_source else "未知文档"
        page = metadata.get("page")
        if page is not None:
            return f"{file_name} > 第 {page} 页"
        return file_name

    # =========================================================================
    # 主切分流程
    # =========================================================================

    def split_documents(
        self, documents: List[Document]
    ) -> Tuple[List[Document], List[Document]]:
        """切分文档为带有大纲元数据的父块和子块

        Returns:
            (parent_docs, child_docs)
        """
        all_parents: List[Document] = []
        all_children: List[Document] = []
        global_parent_idx = 0

        for doc in documents:
            text = doc.page_content.strip()
            if not text:
                continue

            doc_id = doc.metadata.get("doc_id", "unknown")
            source = doc.metadata.get("source", "")

            # Step 1: 大纲粗切
            try:
                sections = self.outline_splitter.split_text(text)
            except Exception:
                sections = []

            # 若未匹配到 Markdown 标题（如纯 TXT / 扁平 PDF），保持原文档单块
            if not sections:
                sections = [Document(page_content=text, metadata={})]

            # Step 2: 遍历小节生成父块（超长则语义细切，并绑定 metadata）
            for section in sections:
                section_text = section.page_content.strip()
                if not section_text:
                    continue

                # 合并大纲提取出的元数据 (h1, h2, h3 等)
                section_meta = {**doc.metadata, **section.metadata}
                section_meta["breadcrumb"] = self._build_breadcrumb(section_meta, source)

                # 超长小节执行语义细切；长度适中则保持单块
                if len(section_text) <= self.parent_chunk_size:
                    sub_texts = [section_text]
                else:
                    sub_texts = self._semantic_split(section_text)

                # Step 3: 组装当前小节的父块与子块
                for parent_text in sub_texts:
                    if not parent_text.strip():
                        continue

                    parent_id = f"doc_{doc_id}_parent_{global_parent_idx}"
                    global_parent_idx += 1

                    # 1. 构造父块 Document
                    parent_meta = {
                        **section_meta,
                        "parent_id": parent_id,
                        "parent_chunk_index": global_parent_idx - 1,
                        "doc_level": "parent",
                    }
                    parent_doc = Document(page_content=parent_text, metadata=parent_meta)
                    all_parents.append(parent_doc)

                    # 2. 构造子块 Document（子块递归细切 + 尾部小块合并）
                    child_texts = self.child_splitter.split_text(parent_text)
                    if len(child_texts) >= 2 and len(child_texts[-1]) < 100:
                        child_texts[-2] = child_texts[-2] + child_texts[-1]
                        child_texts.pop()

                    for child_text in child_texts:
                        if not child_text.strip():
                            continue
                        all_children.append(Document(
                            page_content=child_text,
                            metadata={
                                **parent_meta,  # 完整继承父块的所有大纲元数据及 breadcrumb
                                "doc_level": "child",
                                "chunk_index": len(all_children),
                                "total_chunks": 0,  # 后续统一填充
                            },
                        ))

        # Step 4: 统一填充子块总数
        total = len(all_children)
        for child in all_children:
            child.metadata["total_chunks"] = total

        logger.info(
            f"ParentChildChunker: {len(documents)} raw docs → "
            f"{len(all_parents)} parents + {len(all_children)} children"
        )
        return all_parents, all_children

    def _semantic_split(self, text: str) -> List[str]:
        """语义切分，embeddings 不可用时降级为递归切分"""
        if self._semantic_splitter:
            try:
                return self._semantic_splitter.split_text(text)
            except Exception as e:
                logger.warning(f"SemanticChunker failed, falling back to recursive: {e}")
        return self.recursive_splitter.split_text(text)