"""EnhancedPDFParser 阅读顺序测试

使用 mock 对象模拟 fitz / pdfplumber 页面，验证：
  Case 1: 单栏文本 → 按 y 排序
  Case 2: 双栏文本 → 左栏全部在右栏之前
  Case 3: 左栏包含表格 → 表格跟随左栏
  Case 4: 跨栏标题 + 双栏正文 → 标题在前，正文按栏排序
  Case 5: 表格区域文本去重 → 不出现重复的原始文本
"""

import sys
import os
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from parsing.enhanced_pdf_parser import EnhancedPDFParser


# ---------------------------------------------------------------------------
# Mock 对象
# ---------------------------------------------------------------------------

class MockFitzBlock:
    """模拟 fitz page.get_text('blocks') 返回的 block 元组"""
    def __init__(self, x0, y0, x1, y1, text, block_no=0, block_type=0):
        self._data = (x0, y0, x1, y1, text, block_no, block_type)

    def __iter__(self):
        return iter(self._data)

    def __getitem__(self, idx):
        return self._data[idx]


class MockFitzPage:
    """模拟 fitz page"""
    def __init__(self, blocks, width=595, height=842):
        self._blocks = [MockFitzBlock(*b) for b in blocks]
        self.rect = MagicMock()
        self.rect.width = width
        self.rect.height = height

    def get_text(self, mode):
        return self._blocks


class MockPlumberTable:
    """模拟 pdfplumber table 对象"""
    def __init__(self, bbox, rows):
        self.bbox = bbox       # (x0, top, x1, bottom) — pdfplumber 原始格式
        self._rows = rows

    def extract(self):
        return self._rows


class MockPlumberPage:
    """模拟 pdfplumber page"""
    def __init__(self, tables=None):
        self._tables = tables or []

    def find_tables(self):
        return self._tables


class MockFitzDoc:
    """模拟 fitz Document — 支持索引和 len"""
    def __init__(self, pages):
        self._pages = pages

    def __getitem__(self, idx):
        return self._pages[idx]

    def __len__(self):
        return len(self._pages)

    def close(self):
        pass


class MockPlumberDoc:
    """模拟 pdfplumber Document — 支持索引和 .pages 访问"""
    def __init__(self, pages):
        self.pages = pages

    def __getitem__(self, idx):
        return self.pages[idx]

    def __len__(self):
        return len(self.pages)

    def close(self):
        pass


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------

def run_parser(fitz_blocks, plumber_tables, page_width=595, page_height=842):
    """构造 mock 对象并运行 parser.parse()，返回首页 content。

    parse() 内部通过 `import fitz` / `import pdfplumber` 获取模块，
    所以这里 patch sys.modules 使 import 返回 mock 模块对象。
    """
    fitz_page = MockFitzPage(fitz_blocks, width=page_width, height=page_height)
    fitz_doc = MockFitzDoc([fitz_page])
    plumber_page = MockPlumberPage(plumber_tables)
    plumber_doc = MockPlumberDoc([plumber_page])

    # 构造 mock 模块对象，让 import fitz / import pdfplumber 返回它们
    mock_fitz = MagicMock()
    mock_fitz.open.return_value = fitz_doc

    mock_plumber = MagicMock()
    mock_plumber.open.return_value = plumber_doc

    with patch.dict("sys.modules", {"fitz": mock_fitz, "pdfplumber": mock_plumber}):
        parser = EnhancedPDFParser(ocr_engine=None, ocr_threshold=30)
        docs = parser.parse("dummy.pdf")

    return docs[0].page_content if docs else ""


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------

class TestReadingOrder:
    """阅读顺序测试集"""

    # -----------------------------------------------------------------------
    # Case 1: 单栏文本 → 按 y0 排序
    # -----------------------------------------------------------------------
    def test_single_column(self):
        """单栏：A(y=50) → B(y=150) → C(y=250)"""
        fitz_blocks = [
            (100, 50,  400, 62,  "A", 0, 0),
            (100, 150, 400, 162, "B", 0, 0),
            (100, 250, 400, 262, "C", 0, 0),
        ]
        content = run_parser(fitz_blocks, plumber_tables=[])
        lines = [l for l in content.split("\n\n") if l.strip()]
        assert lines == ["A", "B", "C"], f"Expected [A, B, C], got {lines}"

    # -----------------------------------------------------------------------
    # Case 2: 双栏文本 → 左栏全部在右栏之前
    # -----------------------------------------------------------------------
    def test_dual_column(self):
        """双栏：
        左栏 A(y=100) B(y=200) C(y=300)
        右栏 D(y=100) E(y=200) F(y=300)
        期望：A B C D E F
        """
        fitz_blocks = [
            (50,  100, 250, 112, "A", 0, 0),
            (50,  200, 250, 212, "B", 0, 0),
            (50,  300, 250, 312, "C", 0, 0),
            (345, 100, 545, 112, "D", 0, 0),
            (345, 200, 545, 212, "E", 0, 0),
            (345, 300, 545, 312, "F", 0, 0),
        ]
        content = run_parser(fitz_blocks, plumber_tables=[])
        lines = [l for l in content.split("\n\n") if l.strip()]
        assert lines == ["A", "B", "C", "D", "E", "F"], f"Got {lines}"

    # -----------------------------------------------------------------------
    # Case 3: 左栏包含表格 → 表格跟随左栏
    # -----------------------------------------------------------------------
    def test_table_in_left_column(self):
        """左栏: A → table → B，右栏: D → E → F
        期望: A table B D E F
        """
        fitz_blocks = [
            (50,  50,  250, 62,  "A", 0, 0),
            (50,  180, 250, 192, "B", 0, 0),
            (345, 50,  545, 62,  "D", 0, 0),
            (345, 120, 545, 132, "E", 0, 0),
            (345, 200, 545, 212, "F", 0, 0),
        ]
        # pdfplumber bbox 格式: (x0, top, x1, bottom)
        table = MockPlumberTable(
            bbox=(50, 100, 250, 160),
            rows=[["X", "Y"], ["1", "2"]],
        )
        content = run_parser(fitz_blocks, plumber_tables=[table])
        lines = [l for l in content.split("\n\n") if l.strip()]
        expected_table = "| X | Y |\n| --- | --- |\n| 1 | 2 |"
        assert lines == ["A", expected_table, "B", "D", "E", "F"], f"Got {lines}"

    # -----------------------------------------------------------------------
    # Case 4: 跨栏标题 + 双栏正文 + 跨栏图注
    # -----------------------------------------------------------------------
    def test_wide_title_and_figure(self):
        """Title(跨栏) → 双栏正文 A-F → Figure(跨栏)
        期望: Title A B C D E F Figure
        """
        fitz_blocks = [
            (50,  30,  545, 45,  "Title", 0, 0),   # 跨栏
            (50,  100, 250, 112, "A", 0, 0),
            (50,  200, 250, 212, "B", 0, 0),
            (50,  300, 250, 312, "C", 0, 0),
            (345, 100, 545, 112, "D", 0, 0),
            (345, 200, 545, 212, "E", 0, 0),
            (345, 300, 545, 312, "F", 0, 0),
            (50,  400, 545, 415, "Figure", 0, 0),  # 跨栏
        ]
        content = run_parser(fitz_blocks, plumber_tables=[])
        lines = [l for l in content.split("\n\n") if l.strip()]
        assert lines == ["Title", "A", "B", "C", "D", "E", "F", "Figure"], \
            f"Got {lines}"

    # -----------------------------------------------------------------------
    # Case 5: 表格区域文本去重
    # -----------------------------------------------------------------------
    def test_table_text_dedup(self):
        """文本块 "T_a_b" 与表格区域重叠 → 仅保留 Markdown 表格，不出现原始文本"""
        # 表格覆盖 y=110..160
        # 文本块 (100,120,200,132) 完全在表格内 → 过滤
        # 文本块 (100,170,200,182) 不重叠 → 保留
        fitz_blocks = [
            (100, 50,  200, 62,  "A", 0, 0),
            (100, 120, 200, 132, "T_a_b", 0, 0),   # 在表格区域内
            (100, 170, 200, 182, "B", 0, 0),
        ]
        table = MockPlumberTable(
            bbox=(80, 110, 220, 160),
            rows=[["T", "a", "b"], ["1", "2", "3"]],
        )
        content = run_parser(fitz_blocks, plumber_tables=[table])
        lines = [l for l in content.split("\n\n") if l.strip()]
        # "T_a_b" 应被过滤，仅出现 Markdown 表格
        assert "T_a_b" not in lines, f"'T_a_b' should be filtered out, got {lines}"
        assert lines[0] == "A"
        assert "T | a | b" in lines[1]  # Markdown 表格内容
        assert lines[2] == "B"

    # -----------------------------------------------------------------------
    # 补充：空页面
    # -----------------------------------------------------------------------
    def test_empty_page(self):
        """空页面不应崩溃"""
        content = run_parser(fitz_blocks=[], plumber_tables=[])
        assert content == ""

    # -----------------------------------------------------------------------
    # 补充：单栏 y0 相近时按 x0 排序
    # -----------------------------------------------------------------------
    def test_single_column_same_y_sort_by_x(self):
        """单栏，两个块 y0 相同，按 x0 从左到右排序"""
        fitz_blocks = [
            (300, 100, 400, 112, "Right", 0, 0),
            (100, 100, 200, 112, "Left", 0, 0),
        ]
        content = run_parser(fitz_blocks, plumber_tables=[])
        lines = [l for l in content.split("\n\n") if l.strip()]
        assert lines == ["Left", "Right"], f"Expected [Left, Right], got {lines}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
