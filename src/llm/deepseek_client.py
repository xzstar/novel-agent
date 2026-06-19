"""
DeepSeek LLM 客户端

封装 DeepSeek API 调用，提供统一的 LLM 接口。
支持流式输出、重试、超时控制。
"""

import os
import time
import logging
from typing import Optional, Generator

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """DeepSeek LLM 客户端"""

    def __init__(self, config: dict):
        self.config = config
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY 环境变量未设置")

        self.model = config.get("model", "deepseek-chat")
        self.base_url = config.get("base_url", "https://api.deepseek.com")
        self.temperature = config.get("temperature", 0.75)
        self.max_tokens = config.get("max_tokens", 8192)
        self.timeout = config.get("timeout", 120)

        self._llm = self._create_llm()
        self._llm_with_parser = self._llm | StrOutputParser()

    def _create_llm(self) -> ChatDeepSeek:
        """创建 LangChain DeepSeek 实例"""
        return ChatDeepSeek(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
    ) -> str:
        """
        标准对话接口

        Args:
            system_prompt: 系统提示词
            user_prompt: 用户输入
            temperature: 可选温度覆盖

        Returns:
            模型回复文本
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        llm = self._llm
        if temperature is not None and temperature != self.temperature:
            llm = self._create_llm()  # 用新温度创建实例
            llm.temperature = temperature

        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"DeepSeek API 调用失败: {e}")
            raise

    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Generator[str, None, None]:
        """
        流式对话接口，适合长文本生成

        Yields:
            逐 token 输出
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            for chunk in self._llm.stream(messages):
                if chunk.content:
                    yield chunk.content
        except Exception as e:
            logger.error(f"DeepSeek 流式调用失败: {e}")
            raise

    def chat_with_context(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict],
        temperature: Optional[float] = None,
    ) -> str:
        """
        带历史上下文的对话

        Args:
            system_prompt: 系统提示词
            user_prompt: 当前用户输入
            history: 历史消息列表 [{"role": "user"/"assistant", "content": "..."}]
            temperature: 可选温度覆盖
        """
        messages = [SystemMessage(content=system_prompt)]

        for msg in history:
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=msg["content"]))

        messages.append(HumanMessage(content=user_prompt))

        llm = self._llm
        if temperature is not None:
            llm = self._create_llm()
            llm.temperature = temperature

        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"DeepSeek 带上下文调用失败: {e}")
            raise

    def chat_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 3,
        retry_delay: float = 5.0,
    ) -> str:
        """带重试的对话接口"""
        last_error = None
        for attempt in range(max_retries):
            try:
                return self.chat(system_prompt, user_prompt)
            except Exception as e:
                last_error = e
                logger.warning(f"第 {attempt + 1} 次重试，原因: {e}")
                time.sleep(retry_delay * (attempt + 1))
        raise RuntimeError(f"重试 {max_retries} 次后仍失败: {last_error}")
