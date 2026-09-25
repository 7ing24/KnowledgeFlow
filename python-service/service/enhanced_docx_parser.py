"""增强型 DOCX 解析器

使用 python-docx 按原生阅读流遍历段落与表格，支持标题识别、
表格结构化提取为 Markdown Table，保持排版保真度。
"""

import logging
import re
from typing import List

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# 标题样式名 → Markdown 前缀映射（支持中英文）
_HEADING_MAP = {
    "heading 1": "# ",
    "heading 2": "## ",
    "heading 3": "### ",
    "heading 4": "#### ",
    "标题 1": "# ",
    "标题 2": "## ",
    "标题 3": "### ",
    "标题 4": "#### ",
}


class EnhancedDocxParser:
    """增强型 DOCX 解析器：标题识别 + 表格结构化 + 阅读流保序"""

    def parse(self, file_path: str) -> List[Document]:
        """解析 DOCX 文件，返回单个 Document"""
        from docx import Document as DocxDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph
        from docx.oxml.ns import qn

        doc = DocxDocument(file_path)
        parts = []
        has_table = False

        for child in doc.element.body.iterchildren():
            if child.tag == qn("w:p"):
                para = Paragraph(child, doc)
                text = self._extract_paragraph(para)
                if text:
                    parts.append(text)
            elif child.tag == qn("w:tbl"):
                table = Table(child, doc)
                md = self._extract_table(table)
                if md:
                    parts.append(md)
                    has_table = True

        content = "\n\n".join(parts)
        if not content.strip():
            return []

        return [Document(
            page_content=content,
            metadata={"source": file_path, "file_type": "docx", "has_table": has_table},
        )]

    # =========================================================================
    # 段落提取（含标题识别）
    # =========================================================================

    def _extract_paragraph(self, para) -> str:
        """提取段落文本，识别标题样式并注入 Markdown 前缀"""
        text = para.text.strip()
        if not text:
            return ""

        # 检查段落样式名
        style_name = ""
        if para.style and para.style.name:
            style_name = para.style.name.strip().lower()

        prefix = _HEADING_MAP.get(style_name, "")
        if prefix:
            # 清洗标题文本中的换行
            text = re.sub(r"\s*\n\s*", " ", text)
            return prefix + text

        return text

    # =========================================================================
    # 表格提取（Markdown Table）
    # =========================================================================

    def _extract_table(self, table) -> str:
        """提取表格为标准 Markdown Table"""
        rows = []
        for row in table.rows:
            cells = []
            for cell in row.cells:
                # 清洗单元格：硬换行替换为空格，去除首尾空白
                text = cell.text.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
                text = text.replace("|", "\\|").strip()
                cells.append(text)
            rows.append(cells)

        if not rows:
            return ""

        # 过滤全空行
        rows = [r for r in rows if any(c.strip() for c in r)]
        if not rows:
            return ""

        # 补齐列数
        max_cols = max(len(r) for r in rows)
        norm = []
        for r in rows:
            row = r + [""] * (max_cols - len(r))
            norm.append(row[:max_cols])

        lines = []
        # 表头（第一行）
        lines.append("| " + " | ".join(norm[0]) + " |")
        lines.append("|" + " --- |" * max_cols)
        # 数据行
        for r in norm[1:]:
            lines.append("| " + " | ".join(r) + " |")

        return "\n".join(lines)
