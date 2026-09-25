import os
import re
import mimetypes
import requests
import tempfile
import logging
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from typing import Tuple

from langchain_core.documents import Document
from service.table_extractor import extract_html
from service.cleaner import clean_documents
from core.config import config

logger = config.logger

# 自适应编码探测顺序
_TXT_ENCODINGS = ['utf-8', 'utf-8-sig', 'gb18030', 'gbk', 'utf-16', 'big5']


def read_text_file_safe(file_path: str) -> str:
    """安全读取文本文件，自动探测编码，绝不抛出 UnicodeDecodeError"""
    for enc in _TXT_ENCODINGS:
        try:
            with open(file_path, 'r', encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
    # 兜底：忽略无法解码的字节
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()


# Frontmatter 正则：匹配文档开头 --- 包裹的 YAML 块
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _parse_frontmatter(raw_text: str) -> tuple:
    """剥离 YAML Frontmatter，返回 (正文, frontmatter_dict 或 None)"""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return raw_text, None

    content = raw_text[match.end():]
    yaml_block = match.group(1)

    # 尝试用 PyYAML 解析
    props: Optional[Dict[str, Any]] = None
    try:
        import yaml
        props = yaml.safe_load(yaml_block)
        if not isinstance(props, dict):
            props = None
    except Exception:
        # PyYAML 未安装或解析失败，直接丢弃 frontmatter
        pass

    return content, props


def parse_markdown(file_path: str) -> List[Document]:
    """解析 Markdown 文件：安全编码读取 + Frontmatter 剥离 + 元数据规范化"""
    raw_text = read_text_file_safe(file_path)
    content, frontmatter = _parse_frontmatter(raw_text)

    if not content.strip():
        logger.warning(f"Markdown 文件内容为空（去除 frontmatter 后）: {file_path}")
        return []

    metadata: Dict[str, Any] = {"source": file_path, "file_type": "md"}
    if frontmatter:
        metadata["frontmatter"] = frontmatter

    return [Document(page_content=content.strip(), metadata=metadata)]


class DocumentParser:
    def __init__(self):
        # 共享 OCR 引擎（RapidOCR），PDF 和独立图片共用
        from rapidocr_onnxruntime import RapidOCR
        self.ocr_engine = RapidOCR()

        # 增强型 PDF 解析器
        from service.enhanced_pdf_parser import EnhancedPDFParser
        self.pdf_parser = EnhancedPDFParser(
            ocr_engine=self.ocr_engine,
            ocr_threshold=30,
        )

        # 增强型 DOCX 解析器
        from service.enhanced_docx_parser import EnhancedDocxParser
        self.docx_parser = EnhancedDocxParser()

        # 父子块切分器（唯一的切分入口）
        embeddings = None
        try:
            from core.vector_store import vector_store_manager
            embeddings = vector_store_manager.embeddings
        except Exception:
            logger.warning("Cannot access shared embeddings, will use recursive fallback")

        from service.parent_child_chunker import ParentChildChunker
        self.chunker = ParentChildChunker(
            embeddings=embeddings,
            parent_chunk_size=config.CHUNK_SIZE,
            parent_chunk_overlap=config.CHUNK_OVERLAP,
            child_chunk_size=config.CHILD_CHUNK_SIZE,
            child_chunk_overlap=config.CHILD_CHUNK_OVERLAP,
            semantic_breakpoint_type=config.SEMANTIC_BREAKPOINT_TYPE,
            semantic_breakpoint_amount=config.SEMANTIC_BREAKPOINT_AMOUNT,
            semantic_buffer_size=config.SEMANTIC_BUFFER_SIZE,
        )

        logger.info(f"DocumentParser initialized with chunk_size={config.CHUNK_SIZE}, child_size={config.CHILD_CHUNK_SIZE}")

    # =========================================================================
    # 独立图片 OCR（使用 RapidOCR）
    # =========================================================================

    def _ocr_image(self, image_path: str) -> List[Document]:
        """对单张图片执行 OCR（含 EXIF 扶正 + 色彩标准化 + 超大图缩放）"""
        try:
            from PIL import Image, ImageOps
            logger.info(f"Processing image file: {image_path}")

            img = Image.open(image_path)

            # 1. EXIF 姿态自动校正（手机侧拍/倒拍）
            img = ImageOps.exif_transpose(img)

            # 2. 色彩模式标准化（RGBA/P → RGB）
            if img.mode in ("RGBA", "P", "LA"):
                img = img.convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")

            # 3. 超大图自适应降采样（防 OOM）
            max_dimension = 2560
            if max(img.size) > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
                logger.info(f"Resized image to {img.size}")

            result, _ = self.ocr_engine(img)

            if result:
                text = "\n".join([line[1] for line in result])
            else:
                text = "图片中未识别到文字"
                logger.warning("No text detected in image")

            return [Document(
                page_content=text,
                metadata={"source": image_path, "page": 1, "file_type": "image"},
            )]
        except Exception as e:
            logger.error(f"Failed to OCR image {image_path}: {e}")
            return [Document(
                page_content=f"图片OCR处理失败: {str(e)}",
                metadata={"source": image_path, "page": 1,
                          "file_type": "image", "error": str(e)},
            )]

    # =========================================================================
    # 表格文件解析（CSV / Excel）
    # =========================================================================

    def _parse_spreadsheet(self, file_path: str) -> List[Document]:
        """解析表格文件：CSV / XLSX / XLS → Markdown Table"""
        import pandas as pd

        ext = os.path.splitext(file_path)[1].lower()

        if ext == '.csv':
            return self._parse_csv(file_path)
        else:
            return self._parse_excel(file_path)

    def _parse_csv(self, file_path: str) -> List[Document]:
        """CSV → 单个 Markdown Table Document"""
        import pandas as pd

        # 自适应编码读取
        text = read_text_file_safe(file_path)
        from io import StringIO
        try:
            df = pd.read_csv(StringIO(text))
        except Exception:
            # 兜底：尝试不同分隔符
            df = pd.read_csv(StringIO(text), sep='\t')

        if df.empty:
            logger.warning(f"CSV 文件为空: {file_path}")
            return []

        md_table = df.to_markdown(index=False)
        return [Document(
            page_content=md_table,
            metadata={"source": file_path, "file_type": "csv", "has_table": True},
        )]

    def _parse_excel(self, file_path: str) -> List[Document]:
        """Excel → 每个 Sheet 一个 Markdown Table Document"""
        import pandas as pd

        xls = pd.ExcelFile(file_path)
        documents = []

        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet_name)
            if df.empty:
                logger.info(f"跳过空 Sheet: {sheet_name}")
                continue

            md_content = f"### Sheet: {sheet_name}\n\n" + df.to_markdown(index=False)
            documents.append(Document(
                page_content=md_content,
                metadata={
                    "source": file_path,
                    "sheet_name": sheet_name,
                    "file_type": "excel",
                    "has_table": True,
                },
            ))

        if not documents:
            logger.warning(f"Excel 所有 Sheet 均为空: {file_path}")

        return documents

    # =========================================================================
    # 主解析入口
    # =========================================================================

    def parse(self, file_path: str) -> Tuple[List[Document], List[Document]]:
        """
        根据文件扩展名选择合适的加载器解析文档，然后统一执行父子块切分。
        支持本地路径和 HTTP/HTTPS URL。

        Returns:
            (parent_docs, child_docs)
        """
        parsed = urlparse(file_path)
        is_url = parsed.scheme in ('http', 'https')
        temp_file = None

        try:
            target_path = file_path

            # 如果是 URL，先下载到临时文件
            if is_url:
                try:
                    response = requests.get(file_path, stream=True, timeout=30)
                    response.raise_for_status()

                    # 推断扩展名：优先从 URL 路径取，否则从 Content-Type 推导
                    ext = os.path.splitext(parsed.path)[1].lower()
                    if not ext:
                        content_type = response.headers.get('Content-Type', '').split(';')[0].strip()
                        ext = mimetypes.guess_extension(content_type) or '.txt'

                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
                    for chunk in response.iter_content(chunk_size=8192):
                        temp_file.write(chunk)
                    temp_file.close()
                    target_path = temp_file.name
                except Exception as e:
                    raise Exception(f"Failed to download file from URL: {e}")
            else:
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"File not found: {file_path}")

            ext = os.path.splitext(target_path)[1].lower()

            if ext == '.pdf':
                documents = self.pdf_parser.parse(target_path)
            elif ext == '.docx':
                documents = self.docx_parser.parse(target_path)
            elif ext == '.txt':
                text = read_text_file_safe(target_path)
                if not text.strip():
                    logger.warning(f"文件内容为空: {target_path}")
                    return [], []
                documents = [Document(
                    page_content=text,
                    metadata={"source": target_path, "file_type": "txt"},
                )]
            elif ext == '.md':
                documents = parse_markdown(target_path)
            elif ext in ['.html', '.htm']:
                documents = extract_html(target_path)
            elif ext in ['.xlsx', '.xls', '.csv']:
                documents = self._parse_spreadsheet(target_path)
            elif ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.tif', '.webp']:
                documents = self._ocr_image(target_path)
            else:
                raise ValueError(f"Unsupported file type: {ext}")

            # 清洗（加载后、切分前统一执行）
            if config.ENABLE_CLEANING:
                documents = clean_documents(documents)

            # 统一父子块切分
            return self.chunker.split_documents(documents)

        finally:
            # 清理临时文件
            if temp_file and os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except OSError:
                    pass
