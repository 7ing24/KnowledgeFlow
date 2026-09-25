"""统一 LLM 调用服务

核心方法:
    generate(input, stream=False, stop=None) → str | Generator[str]
        input: str (prompt) 或 List[Dict] (messages)

公开 API:
    get_answer(question, context_docs, conversation_context) → str
    get_answer_stream(question, context_docs, conversation_context) → Generator[str]
    generate_title(question) → str
"""

import os
import re
import json
import time
import threading
import requests
from typing import Generator, Optional, Dict, Any, List, Union
from PIL import Image
import pytesseract

from core.config import config
from core.llm_fallback import (
    fallback_handler,
    LLMServiceError,
    CircuitBreakerOpenError,
    TokenCallback as FallbackTokenCallback,
)

if config.TESSERACT_PATH:
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_PATH


class _TokenUsage:
    """Token 用量辅助类"""

    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.total_tokens = input_tokens + output_tokens

    def to_dict(self):
        return {
            "input_tokens": self.input_tokens or None,
            "output_tokens": self.output_tokens or None,
            "total_tokens": self.total_tokens or None,
        }


class LLMService:
    MAX_OUTPUT_TOKENS = 2048
    REACT_STOP = ["\nThought:", "\nObservation:"]

    # ── 系统 Prompt ─────────────────────────────────────────────
    ANSWER_PROMPT = """你是一个专业的AI知识库助手。请根据提供的知识库信息回答用户问题。

重要规则：
1. 如果知识库中有相关信息，请优先引用知识库内容进行回答
2. 如果知识库中没有相关信息，请说明"抱歉，知识库中暂无相关信息回答该问题。"，不要根据你的先验知识进行回答
3. 如果是问候、自我介绍等问题，可以直接回答，不需要强行引用知识库
4. 回答要自然、友好，避免机械和死板
5. 不要提及"AI服务不可用"、"系统错误"等技术问题，你始终处于正常工作状态
6. 禁止在回答中出现"doc_id"、内部ID等系统技术信息。引用来源时用文档名称即可
7. 使用简洁的排版，段落之间最多空一行，不要堆砌大量空行

对话历史（仅供参考，可能包含过时信息）：
{conversation_context}

相关知识库：
{knowledge_context}

用户当前问题：
{question}

请给出自然、友好的回答："""

    TITLE_PROMPT = """请为以下用户问题生成一个简短的标题（Summary）。

用户问题：
{question}

要求：
1. 标题应概括问题的主要内容。
2. 长度控制在10个字以内。
3. 不需要任何前缀或后缀，直接返回标题文本。

标题："""

    def __init__(self):
        self._local = threading.local()
        api_key = config.DASHSCOPE_API_KEY
        if not api_key:
            config.logger.warning(
                "DASHSCOPE_API_KEY not found. LLM features will not work properly."
            )

    # ═════════════════════════════════════════════════════════════
    # 核心：统一 generate 方法
    # ═════════════════════════════════════════════════════════════

    def generate(
        self,
        input: Union[str, List[Dict[str, str]]],
        stream: bool = False,
        stop: Optional[List[str]] = None,
        temperature: float = 0.2,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> Union[str, Generator[str, None, None]]:
        """统一 LLM 调用入口

        Args:
            input: str（单条 prompt）或 List[Dict]（messages，支持 system/user/assistant 角色）
            stream: 是否流式返回
            stop: 停止词列表（ReAct 场景传 ["\\nThought:", "\\nObservation:"]）
            temperature: 温度
            max_tokens: 最大输出 token

        Returns:
            stream=False → str
            stream=True  → Generator[str, None, None]
        """
        if not config.DASHSCOPE_API_KEY:
            return self._handle_no_api_key(stream)

        messages = self._to_messages(input)

        if stream:
            return self._stream(messages, stop=stop, temperature=temperature, max_tokens=max_tokens)
        else:
            return self._sync(messages, stop=stop, temperature=temperature, max_tokens=max_tokens)

    # ── 内部：同步调用 ───────────────────────────────────────────

    def _sync(
        self, messages: List[Dict[str, str]],
        stop: Optional[List[str]] = None,
        temperature: float = 0.2,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> str:
        import dashscope

        def _call():
            params = dict(
                model=config.DASHSCOPE_MODEL,
                messages=messages,
                api_key=config.DASHSCOPE_API_KEY,
                result_format="message",
                max_tokens=max_tokens,
                temperature=temperature,
                repetition_penalty=1.15,
            )
            if stop:
                params["stop"] = stop
            resp = dashscope.Generation.call(**params)

            if resp.status_code == 200 and resp.output and resp.output.choices:
                text = resp.output.choices[0].message.content
                cb = _TokenUsage(0, 0)
                if resp.usage:
                    cb = _TokenUsage(resp.usage.input_tokens, resp.usage.output_tokens)
                self._set_token_usage(cb)
                return text
            else:
                code = getattr(resp, "status_code", "unknown")
                msg = getattr(resp, "message", "")
                raise LLMServiceError(f"DashScope API error: status={code} message={msg}")

        try:
            return fallback_handler.invoke(_call, scene="generation")
        except CircuitBreakerOpenError:
            return fallback_handler.registry.get("circuit_open")
        except LLMServiceError:
            return fallback_handler.registry.get("generation")

    # ── 内部：流式调用 ───────────────────────────────────────────

    def _stream(
        self, messages: List[Dict[str, str]],
        stop: Optional[List[str]] = None,
        temperature: float = 0.2,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> Generator[str, None, None]:
        import dashscope

        params = dict(
            model=config.DASHSCOPE_MODEL,
            messages=messages,
            api_key=config.DASHSCOPE_API_KEY,
            result_format="message",
            stream=True,
            incremental_output=True,
            max_tokens=max_tokens,
            temperature=temperature,
            repetition_penalty=1.15,
        )
        if stop:
            params["stop"] = stop

        token_usage = None
        try:
            responses = dashscope.Generation.call(**params)
            for resp in responses:
                if resp.status_code == 200 and resp.output and resp.output.choices:
                    piece = resp.output.choices[0].message.content
                    if resp.usage:
                        token_usage = resp.usage
                    if piece:
                        yield piece
                else:
                    code = getattr(resp, "status_code", "unknown")
                    msg = getattr(resp, "message", "")
                    raise LLMServiceError(f"DashScope stream error: status={code} message={msg}")
        except LLMServiceError:
            raise
        except Exception as e:
            config.logger.error(f"LLM Stream Error: {e}")
            raise

        if token_usage is not None:
            input_tokens = (
                getattr(token_usage, "input_tokens", 0)
                or getattr(token_usage, "prompt_tokens", 0) or 0
            )
            output_tokens = (
                getattr(token_usage, "output_tokens", 0)
                or getattr(token_usage, "completion_tokens", 0) or 0
            )
            self._set_token_usage(_TokenUsage(input_tokens, output_tokens))

    # ── 工具方法 ─────────────────────────────────────────────────

    @staticmethod
    def _to_messages(input: Union[str, List[Dict[str, str]]]) -> List[Dict[str, str]]:
        """统一输入格式为 messages 列表"""
        if isinstance(input, str):
            return [{"role": "user", "content": input}]
        return input

    @staticmethod
    def _handle_no_api_key(stream: bool):
        msg = fallback_handler.registry.get("no_api_key")
        if stream:
            def _empty():
                yield msg
            return _empty()
        return msg

    # ═════════════════════════════════════════════════════════════
    # Token 追踪（thread-local）
    # ═════════════════════════════════════════════════════════════

    def _set_token_usage(self, token_cb):
        self._local.last_token_callback = token_cb

    def get_last_token_usage(self) -> Dict[str, Optional[int]]:
        token_cb = getattr(self._local, "last_token_callback", None)
        if token_cb:
            return token_cb.to_dict()
        return {}

    # ═════════════════════════════════════════════════════════════
    # 公开 API — 知识问答
    # ═════════════════════════════════════════════════════════════

    def get_answer(
        self,
        question: str,
        context_docs: list,
        conversation_context: str = "",
    ) -> str:
        start_time = time.time()
        prompt = self._build_answer_prompt(question, context_docs, conversation_context)

        try:
            result = self.generate(prompt)
            config.logger.info(f"LLM get_answer completed in {time.time() - start_time:.4f}s")
            return result
        except Exception as e:
            config.logger.error(f"LLM Error: {e}")
            return fallback_handler.registry.get("generation")

    def get_answer_stream(
        self,
        question: str,
        context_docs: list,
        conversation_context: str = "",
    ) -> Generator[str, None, None]:
        start_time = time.time()
        prompt = self._build_answer_prompt(question, context_docs, conversation_context)

        try:
            yield json.dumps({"type": "start", "content": ""})
            full_response = ""
            for chunk in self.generate(prompt, stream=True):
                full_response += chunk
                yield json.dumps({"type": "token", "content": chunk})
            yield json.dumps({"type": "end", "content": full_response})
            config.logger.info(f"LLM get_answer_stream completed in {time.time() - start_time:.4f}s")
        except Exception as e:
            config.logger.error(f"LLM Stream Error: {e}")
            yield json.dumps({"type": "error", "content": fallback_handler.registry.get("generation")})

    def _build_answer_prompt(self, question: str, context_docs: list, conversation_context: str) -> str:
        processed_question = self._process_question_with_images(question)

        if not context_docs:
            knowledge_context = "（无相关知识库信息）"
        else:
            knowledge_context = "\n\n".join(
                doc.page_content if hasattr(doc, "page_content") else str(doc)
                for doc in context_docs
            )

        if isinstance(conversation_context, dict):
            conversation_context = conversation_context.get("text", "")
        cleaned_context = self._clean_conversation_context(conversation_context)
        if not cleaned_context or cleaned_context.strip() == "":
            cleaned_context = "（无对话历史）"

        return self.ANSWER_PROMPT.format(
            conversation_context=cleaned_context,
            knowledge_context=knowledge_context,
            question=processed_question,
        )

    # ═════════════════════════════════════════════════════════════
    # 公开 API — 标题生成
    # ═════════════════════════════════════════════════════════════

    def generate_title(self, question: str) -> str:
        start_time = time.time()
        try:
            title = self.generate(self.TITLE_PROMPT.format(question=question))
            result = title.strip().strip('"').strip("'")
            config.logger.info(f"LLM generate_title completed in {time.time() - start_time:.4f}s")
            return result
        except Exception as e:
            config.logger.error(f"LLM Title Generation Error: {e}")
            return fallback_handler.registry.get("title")

    # ═════════════════════════════════════════════════════════════
    # 辅助：图片 OCR / 对话清理
    # ═════════════════════════════════════════════════════════════

    def _extract_text_from_image(self, image_url: str) -> str:
        try:
            if image_url.startswith("/api/"):
                image_url = f"http://localhost:8080{image_url}"

            config.logger.info(f"Downloading image from: {image_url}")
            response = requests.get(image_url, timeout=10)
            response.raise_for_status()

            temp_path = os.path.join(config.TEMP_DIR, "temp_image.png")
            with open(temp_path, "wb") as f:
                f.write(response.content)

            image = Image.open(temp_path)
            text = pytesseract.image_to_string(image, lang="chi_sim+eng")

            if os.path.exists(temp_path):
                os.remove(temp_path)

            return text.strip() if text.strip() else "图片中未识别到文字"
        except Exception as e:
            config.logger.error(f"Error extracting text from image: {e}")
            return f"无法从图片中提取文字: {str(e)}"

    def _process_question_with_images(self, question: str) -> str:
        image_urls = re.findall(r"图片URL: (/api/[^\n]+)", question)
        if not image_urls:
            return question

        processed_question = question
        for image_url in image_urls:
            image_text = self._extract_text_from_image(image_url)
            processed_question += f"\n\n图片内容: {image_text}"
        return processed_question

    @staticmethod
    def _clean_conversation_context(context: str) -> str:
        if not context:
            return ""

        error_keywords = [
            "AI服务暂时不可用", "服务不可用", "系统错误", "无法连接",
            "网络错误", "超时", "API密钥", "配置错误",
        ]
        lines = context.split("\n")
        cleaned_lines = [line for line in lines if not any(kw in line for kw in error_keywords)]
        return "\n".join(cleaned_lines)


# ═══════════════════════════════════════════════════════════════
# 全局单例
# ═══════════════════════════════════════════════════════════════

llm_service = LLMService()
llm = llm_service