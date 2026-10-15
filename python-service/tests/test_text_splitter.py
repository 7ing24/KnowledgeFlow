"""测试 ParentChildChunker 语义感知父子块切分器"""

import pytest
from langchain_core.documents import Document
from parsing.parent_child_chunker import ParentChildChunker


@pytest.fixture
def chunker():
    """无 embeddings 的切分器（降级为递归切分）"""
    return ParentChildChunker(
        embeddings=None,
        parent_chunk_size=500,
        parent_chunk_overlap=50,
        child_chunk_size=200,
        child_chunk_overlap=30,
    )


class TestParentChildChunker:
    """测试父子块切分器"""

    def test_empty_document(self, chunker):
        """空文档不产生任何块"""
        docs = [Document(page_content="", metadata={"source": "test"})]
        parents, children = chunker.split_documents(docs)
        assert parents == []
        assert children == []

    def test_short_text_single_parent(self, chunker):
        """短文本只产生一个父块"""
        docs = [Document(page_content="这是一段很短的文本。", metadata={"source": "test.txt"})]
        parents, children = chunker.split_documents(docs)
        assert len(parents) == 1
        assert len(children) >= 1
        assert parents[0].metadata["doc_level"] == "parent"
        assert parents[0].metadata["source"] == "test.txt"

    def test_markdown_outline_split(self, chunker):
        """Markdown 文档按大纲切分为多个父块"""
        md = """# 第一章 引言

这是引言的内容，介绍研究背景。

## 1.1 研究背景

详细的研究背景描述。

## 1.2 研究目标

研究目标的说明。

# 第二章 方法

方法论的描述。

## 2.1 数据收集

数据收集方法。
"""
        docs = [Document(page_content=md, metadata={"source": "paper.md", "file_type": "md"})]
        parents, children = chunker.split_documents(docs)
        # 大纲切分应产生多个父块
        assert len(parents) >= 3
        # 子块数量 >= 父块数量
        assert len(children) >= len(parents)

    def test_flat_text_semantic_split(self, chunker):
        """无标题的扁平长文本走递归切分"""
        # 构造足够长的文本触发切分
        text = "这是测试段落，用于验证递归切分的效果。" * 100
        docs = [Document(page_content=text, metadata={"source": "flat.txt"})]
        parents, children = chunker.split_documents(docs)
        assert len(parents) > 1
        assert len(children) >= len(parents)

    def test_parent_metadata_fields(self, chunker):
        """父块 metadata 包含必要字段"""
        docs = [Document(page_content="测试内容。" * 20, metadata={"source": "test.pdf", "page": 1})]
        parents, _ = chunker.split_documents(docs)
        for p in parents:
            assert "parent_id" in p.metadata
            assert "parent_chunk_index" in p.metadata
            assert p.metadata["doc_level"] == "parent"
            assert p.metadata["source"] == "test.pdf"
            assert p.metadata["page"] == 1

    def test_child_metadata_fields(self, chunker):
        """子块 metadata 包含 parent_id 和 chunk_index"""
        docs = [Document(page_content="测试内容。" * 20, metadata={"source": "test.pdf"})]
        parents, children = chunker.split_documents(docs)
        parent_ids = {p.metadata["parent_id"] for p in parents}
        for c in children:
            assert "parent_id" in c.metadata
            assert c.metadata["parent_id"] in parent_ids
            assert "chunk_index" in c.metadata
            assert "total_chunks" in c.metadata
            assert c.metadata["doc_level"] == "child"
            assert c.metadata["total_chunks"] == len(children)

    def test_child_links_to_parent(self, chunker):
        """子块的 parent_id 指向有效的父块"""
        text = "第一段内容。\n\n" + "很长的内容。" * 50 + "\n\n第三段内容。"
        docs = [Document(page_content=text, metadata={"source": "test.txt"})]
        parents, children = chunker.split_documents(docs)
        parent_ids = {p.metadata["parent_id"] for p in parents}
        for c in children:
            assert c.metadata["parent_id"] in parent_ids

    def test_tail_merge(self, chunker):
        """过小的尾部子块应合并到前一个"""
        # 构造一个恰好能触发尾部合并的文本
        text = "A" * 190 + "B" * 190 + "C" * 10  # 最后一段很短
        docs = [Document(page_content=text, metadata={"source": "test.txt"})]
        _, children = chunker.split_documents(docs)
        # 不应有 < 50 字符的子块（除非是唯一的块）
        for c in children:
            if len(children) > 1:
                assert len(c.page_content) >= 50

    def test_multiple_documents(self, chunker):
        """多个文档独立切分"""
        docs = [
            Document(page_content="文档一的内容。" * 10, metadata={"source": "a.txt"}),
            Document(page_content="文档二的内容。" * 10, metadata={"source": "b.txt"}),
        ]
        parents, children = chunker.split_documents(docs)
        sources = {p.metadata["source"] for p in parents}
        assert "a.txt" in sources
        assert "b.txt" in sources

    def test_doc_id_in_parent_id(self, chunker):
        """parent_id 包含 doc_id"""
        docs = [Document(page_content="测试。" * 20, metadata={"source": "test", "doc_id": "abc123"})]
        parents, _ = chunker.split_documents(docs)
        for p in parents:
            assert "doc_abc123_parent_" in p.metadata["parent_id"]
