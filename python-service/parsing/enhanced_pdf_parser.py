"""增强型 PDF 解析器

使用 pdfplumber 提取表格、PyMuPDF (fitz) 提取文本与双栏重排、
RapidOCR 逐页兜底 OCR，输出 LangChain Document 列表。

内部统一 element 格式：
    {"type": "text"|"table", "bbox": (x0, y0, x1, y1), "text": "..."}

bbox 坐标规范：x 从左到右增长，y 从上到下增长（与 PyMuPDF 一致）。
pdfplumber 的 (x0, top, x1, bottom) 在提取时即转换为 (x0, y0, x1, y1)。
"""

import logging
from typing import List, Tuple, Dict

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class EnhancedPDFParser:
    """增强型 PDF 解析器：表格提取 + 双栏重排 + 逐页 OCR 兜底"""

    def __init__(self, ocr_engine=None, ocr_threshold: int = 30):
        """
        Args:
            ocr_engine: 共享的 RapidOCR 实例（由 DocumentParser 传入）
            ocr_threshold: 单页文本长度低于此值且无表格时触发 OCR
        """
        self.ocr_engine = ocr_engine
        self.ocr_threshold = ocr_threshold

    # =========================================================================
    # 主入口
    # =========================================================================

    def parse(self, file_path: str) -> List[Document]:
        """逐页解析 PDF，返回 List[Document]（每页一个 Document）"""
        import pdfplumber
        import fitz  # PyMuPDF

        documents = []
        try:
            plumber_pdf = pdfplumber.open(file_path)
            fitz_doc = fitz.open(file_path)
        except Exception as e:
            logger.error(f"[EnhancedPDFParser] 打开 PDF 失败: {e}")
            raise

        try:
            for page_idx in range(len(plumber_pdf.pages)):
                plumber_page = plumber_pdf.pages[page_idx]
                fitz_page = fitz_doc[page_idx]
                page_width = fitz_page.rect.width

                # 1. pdfplumber 提取表格 → 统一的 table element 列表
                #    bbox 已在 _extract_tables 内部转为 (x0, y0, x1, y1)
                table_elements = self._extract_tables(plumber_page)

                # 2. PyMuPDF 提取文本块，过滤与表格重叠的区域
                text_elements = self._extract_text_blocks(fitz_page, table_elements)

                # 3. 统一阅读顺序排序（单栏 / 双栏自适应）
                elements = self._reorder_elements(text_elements, table_elements, page_width)

                # 4. 拼接文本
                content = self._merge_reading_flow(elements)

                # 5. 逐页 OCR 兜底
                is_ocr = False
                if len(content.strip()) < self.ocr_threshold and not table_elements:
                    ocr_text = self._ocr_page(fitz_doc, page_idx)
                    if ocr_text and ocr_text.strip():
                        content = ocr_text
                        is_ocr = True

                if not content.strip():
                    continue

                documents.append(Document(
                    page_content=content,
                    metadata={
                        "source": file_path,
                        "page": page_idx + 1,
                        "has_table": len(table_elements) > 0,
                        "is_ocr": is_ocr,
                    },
                ))
        finally:
            plumber_pdf.close()
            fitz_doc.close()

        logger.info(
            f"[EnhancedPDFParser] 解析完成: {len(documents)} 页, "
            f"表格页: {sum(1 for d in documents if d.metadata.get('has_table'))}, "
            f"OCR 页: {sum(1 for d in documents if d.metadata.get('is_ocr'))}"
        )
        return documents

    # =========================================================================
    # 表格提取（pdfplumber）
    # =========================================================================

    def _extract_tables(self, plumber_page) -> List[Dict]:
        """提取页面中的所有表格，返回统一的 table element 列表。

        pdfplumber 的 bbox 格式为 (x0, top, x1, bottom)，
        这里显式转换为统一的 (x0, y0, x1, y1)，其中 y0=top, y1=bottom。
        """
        tables = plumber_page.find_tables() or []
        elements = []

        for t in tables:
            rows = t.extract() or []
            md = self._table_to_markdown(rows)
            if md:
                # pdfplumber bbox: (x0, top, x1, bottom) → 统一为 (x0, y0, x1, y1)
                x0, top, x1, bottom = t.bbox
                elements.append({
                    "type": "table",
                    "bbox": (x0, top, x1, bottom),
                    "text": md,
                })

        return elements

    def _table_to_markdown(self, rows: List[List]) -> str:
        """二维表格 → Markdown 表格"""
        if not rows:
            return ""

        # 过滤全空行
        rows = [r for r in rows if r is not None and any((c or "").strip() for c in r)]
        if not rows:
            return ""

        max_cols = max(len(r) for r in rows)
        # 补齐列数
        norm = []
        for r in rows:
            row = list(r) + [""] * (max_cols - len(r))
            norm.append(row[:max_cols])

        def _clean(text) -> str:
            if text is None:
                return ""
            text = str(text).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
            text = text.replace("|", "\\|")
            return text.strip()

        lines = []
        header = norm[0]
        lines.append("| " + " | ".join(_clean(c) for c in header) + " |")
        lines.append("|" + " --- |" * max_cols)
        for r in norm[1:]:
            lines.append("| " + " | ".join(_clean(c) for c in r) + " |")
        return "\n".join(lines)

    # =========================================================================
    # 文本块提取（PyMuPDF）
    # =========================================================================

    def _extract_text_blocks(self, fitz_page, table_elements: List[Dict]) -> List[Dict]:
        """提取页面文本块，过滤落入表格区域的重复文本。

        过滤规则：文本块与表格 bbox 相交面积 / 文本块自身面积 > 0.6 则跳过。
        使用统一的 (x0, y0, x1, y1) 坐标进行计算。
        """
        raw_blocks = fitz_page.get_text("blocks")  # (x0, y0, x1, y1, text, block_no, type)
        table_bboxes = [te["bbox"] for te in table_elements]
        blocks = []

        for b in raw_blocks:
            # type=0 为文本块，type=1 为图片块
            if b[6] != 0:
                continue

            bx0, by0, bx1, by1 = b[0], b[1], b[2], b[3]
            text = b[4].strip()
            if not text:
                continue

            # 检查是否落在表格区域内（使用统一坐标）
            block_area = max(bx1 - bx0, 0.01) * max(by1 - by0, 0.01)
            in_table = False
            for tx0, ty0, tx1, ty1 in table_bboxes:
                ix0 = max(bx0, tx0)
                iy0 = max(by0, ty0)
                ix1 = min(bx1, tx1)
                iy1 = min(by1, ty1)
                inter_area = max(ix1 - ix0, 0) * max(iy1 - iy0, 0)
                if inter_area / block_area > 0.6:
                    in_table = True
                    break

            if in_table:
                continue

            blocks.append({
                "type": "text",
                "bbox": (bx0, by0, bx1, by1),
                "text": text,
            })

        return blocks

    # =========================================================================
    # 阅读顺序排序（唯一的排序入口）
    # =========================================================================

    def _reorder_elements(
        self,
        text_elements: List[Dict],
        table_elements: List[Dict],
        page_width: float,
    ) -> List[Dict]:
        """将文本和表格元素统一按阅读顺序排序。

        单栏：按 (y0, x0) 排序。
        双栏：以页面中线为界，按 segment 组织（跨栏元素 → 左栏 → 右栏）。
        跨栏元素按 y 位置自然插入阅读流中，不强制排到页面最前。
        """
        all_elements = text_elements + table_elements
        if not all_elements:
            return []

        # 分离跨栏元素与普通元素
        wide_threshold = page_width * 0.6
        wide = []
        normal = []
        for el in all_elements:
            el_w = el["bbox"][2] - el["bbox"][0]
            if el_w > wide_threshold:
                wide.append(el)
            else:
                normal.append(el)

        if not normal:
            # 全是跨栏元素，按 y0 排序
            wide.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
            return wide

        # 检测是否为双栏布局
        center_line = page_width / 2
        left_count = sum(1 for e in normal if (e["bbox"][0] + e["bbox"][2]) / 2 < center_line)
        right_count = len(normal) - left_count
        is_dual_column = min(left_count, right_count) / len(normal) >= 0.3

        if is_dual_column:
            return self._sort_dual_column(all_elements, center_line, page_width)
        else:
            # 单栏：先按 y0 排序，y0 接近时按 x0 排序
            all_elements.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
            return all_elements

    def _sort_dual_column(
        self,
        elements: List[Dict],
        center_line: float,
        page_width: float,
    ) -> List[Dict]:
        """双栏阅读顺序排序。

        按 y 位置划分 segment：跨栏元素作为 segment 分界，
        每个 segment 内部按 左栏 → 右栏 排列。
        """
        wide_threshold = page_width * 0.6

        # 按 y0 排序所有元素
        elements.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))

        # 将元素分为 wide（跨栏）和 normal（普通），保留排序后的索引用于稳定分段
        indexed = []
        for el in elements:
            el_w = el["bbox"][2] - el["bbox"][0]
            indexed.append((el, el_w > wide_threshold))

        # 按 y 位置划分 segment
        segments: List[Tuple[List[Dict], List[Dict]]] = []
        current_left: List[Dict] = []
        current_right: List[Dict] = []

        for el, is_wide in indexed:
            if is_wide:
                # 跨栏元素：关闭当前 segment，自身独立成段
                if current_left or current_right:
                    segments.append((current_left, current_right))
                    current_left, current_right = [], []
                segments.append(([el], []))
            else:
                cx = (el["bbox"][0] + el["bbox"][2]) / 2
                if cx < center_line:
                    current_left.append(el)
                else:
                    current_right.append(el)

        # 收尾
        if current_left or current_right:
            segments.append((current_left, current_right))

        # 每个 segment 内部已经是按 y0 排好序的（因为外层已排序）
        # 按 segment 顺序展开：每个 segment = wide_element 或 (left_col + right_col)
        result: List[Dict] = []
        for left_col, right_col in segments:
            result.extend(left_col)
            result.extend(right_col)

        return result

    # =========================================================================
    # 文本拼接（不再改变顺序）
    # =========================================================================

    def _merge_reading_flow(self, elements: List[Dict]) -> str:
        """将已排好序的元素拼接为最终文本。不做任何排序。"""
        if not elements:
            return ""
        parts = [el["text"] for el in elements if el["text"].strip()]
        return "\n\n".join(parts)

    # =========================================================================
    # 逐页 OCR 兜底
    # =========================================================================

    def _ocr_page(self, fitz_doc, page_index: int) -> str:
        """fitz get_pixmap(dpi=150) → RapidOCR 识别"""
        if not self.ocr_engine:
            logger.warning("[EnhancedPDFParser] OCR 引擎未初始化，跳过 OCR")
            return ""

        try:
            page = fitz_doc[page_index]
            pix = page.get_pixmap(dpi=150)
            img_bytes = pix.tobytes("png")

            result, _ = self.ocr_engine(img_bytes)
            if result:
                text = "\n".join([line[1] for line in result])
                logger.info(
                    f"[EnhancedPDFParser] OCR 第 {page_index + 1} 页, "
                    f"识别 {len(result)} 行, {len(text)} 字符"
                )
                return text
            return ""
        except Exception as e:
            logger.error(f"[EnhancedPDFParser] OCR 第 {page_index + 1} 页失败: {e}")
            return ""
