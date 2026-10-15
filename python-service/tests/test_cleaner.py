"""cleaner.py 文本清洗测试，重点覆盖乱码处理"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from parsing.cleaner import clean_text, clean_documents
from langchain_core.documents import Document


class TestGarbledCleaning:
    """乱码清洗测试集"""

    # -------------------------------------------------------------------
    # mojibake：UTF-8 被错误按 Latin-1 解码
    # -------------------------------------------------------------------
    def test_utf8_latin1_mojibake(self):
        """UTF-8→Latin-1 典型乱码序列应被移除

        é(C3 A9) è(C3 A8) ö(C3 B6) ü(C3 BC) 的 UTF-8 字节
        被错误按 Latin-1 解码为 Ã© Ã¨ Ã¶ Ã¼
        """
        garbled = "Ã©Ã¨Ã¶Ã¼"
        result = clean_text(garbled)
        assert "Ã" not in result
        assert result.strip() == ""

    def test_gbk_luanmajin(self):
        """GBK 乱码特征词 '锟斤拷' 应被移除"""
        text = "这是一段锟斤拷锟斤拷的乱码文本"
        result = clean_text(text)
        assert "锟斤拷" not in result
        assert "乱码文本" in result

    def test_msvc_uninitialized(self):
        """MSVC 未初始化内存特征 '烫烫烫' 应被移除"""
        text = "数据烫烫烫烫结尾"
        result = clean_text(text)
        assert "烫烫烫" not in result
        assert "数据" in result
        assert "结尾" in result

    def test_replacement_chars(self):
        """连续替换字符 �� 应被移除"""
        text = "正常文本\ufffd\ufffd\ufffd更多正常文本"
        result = clean_text(text)
        assert "\ufffd" not in result
        assert "正常文本" in result
        assert "更多正常文本" in result

    # -------------------------------------------------------------------
    # 连续组合用变音符号
    # -------------------------------------------------------------------
    def test_combining_diacritics(self):
        """连续 3 个以上组合用变音符号应被移除"""
        text = "abc\u0300\u0301\u0302\u0303def"  # a + 4个组合符号
        result = clean_text(text)
        assert "abc" in result
        assert "def" in result
        # 组合符号应被清除
        assert "\u0300" not in result

    def test_single_combining_kept(self):
        """单个组合符号（如 é）不应被误删"""
        text = "caf\u00e9"  # café，这里的 é 是预组合字符，不是组合序列
        result = clean_text(text)
        assert "caf\u00e9" in result

    # -------------------------------------------------------------------
    # 纯符号行
    # -------------------------------------------------------------------
    def test_symbol_only_line_removed(self):
        """纯符号/数字行应被移除"""
        text = "正常第一行\n!@#$%^&*()\n正常第二行"
        result = clean_text(text)
        assert "正常第一行" in result
        assert "正常第二行" in result
        assert "!@#$%^&*()" not in result

    def test_pure_digits_kept(self):
        """纯数字行保留（可能是正文数据），特定页码格式由 _is_page_number_line 处理"""
        text = "正文\n12345\n更多正文"
        result = clean_text(text)
        assert "正文" in result
        assert "更多正文" in result
        # 纯数字不属于"纯符号行"，保留
        assert "12345" in result

    def test_page_number_removed(self):
        """特定页码格式应被移除"""
        text = "正文\n第3页\n更多正文"
        result = clean_text(text)
        assert "正文" in result
        assert "更多正文" in result
        assert "第3页" not in result

    def test_text_with_digits_kept(self):
        """包含数字的正常文本行不应被移除"""
        text = "2024年GDP增长5%"
        result = clean_text(text)
        assert "2024年GDP增长5%" in result

    # -------------------------------------------------------------------
    # 正常文本不应被误删
    # -------------------------------------------------------------------
    def test_normal_chinese_preserved(self):
        """正常中文文本不应受影响"""
        text = "人工智能（Artificial Intelligence）是计算机科学的一个分支"
        result = clean_text(text)
        assert result == text

    def test_english_preserved(self):
        """正常英文文本不应受影响"""
        text = "Machine learning is a subset of artificial intelligence."
        result = clean_text(text)
        assert result == text

    def test_mixed_content_preserved(self):
        """中英混排+数字+标点不应被误删"""
        text = "GPT-4模型在2023年发布，参数量达到1.8万亿。"
        result = clean_text(text)
        assert "GPT-4" in result
        assert "1.8万亿" in result

    def test_japanese_preserved(self):
        """日文文本不应被误删"""
        text = "これは日本語のテストです。"
        result = clean_text(text)
        assert result == text

    # -------------------------------------------------------------------
    # 集成测试：clean_documents
    # -------------------------------------------------------------------
    def test_clean_documents_with_garbled(self):
        """clean_documents 应正确处理包含乱码的 Document 列表"""
        docs = [
            Document(page_content="正常文档内容\ufffd\ufffd\ufffd"),
            Document(page_content="锟斤拷锟斤拷纯乱码\ufffd\ufffd\ufffd!@#$%"),
        ]
        cleaned = clean_documents(docs)
        # 第一个文档应保留（有正常内容）
        assert len(cleaned) >= 1
        assert "正常文档内容" in cleaned[0].page_content
        # 乱码部分应被清理
        assert "\ufffd" not in cleaned[0].page_content


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
