"""
短期记忆 - 滑动窗口

保留当前章节写作的即时上下文（最近 N 轮对话）。
使用 LangGraph Checkpointer 实现线程级状态持久化。
"""

import logging
from collections import deque
from typing import Optional

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

logger = logging.getLogger(__name__)


class ShortTermMemory:
    """短期记忆：滑动窗口"""

    def __init__(self, config: dict):
        self.window_size = config.get("window_size", 5)
        self.max_tokens = config.get("max_tokens", 4096)
        self._messages: deque[dict] = deque(maxlen=self.window_size * 2)

    def add(self, role: str, content: str) -> None:
        """
        添加一条消息到短期记忆

        Args:
            role: "user" / "assistant" / "system"
            content: 消息内容
        """
        self._messages.append({"role": role, "content": content})
        logger.debug(f"短期记忆添加: role={role}, content_len={len(content)}")

    def add_user(self, content: str) -> None:
        self.add("user", content)

    def add_assistant(self, content: str) -> None:
        self.add("assistant", content)

    def get_messages(self) -> list[BaseMessage]:
        """获取 LangChain 格式的消息列表"""
        result = []
        for msg in self._messages:
            if msg["role"] == "user":
                result.append(HumanMessage(content=msg["content"]))
            elif msg["role"] == "assistant":
                result.append(AIMessage(content=msg["content"]))
            elif msg["role"] == "system":
                result.append(SystemMessage(content=msg["content"]))
        return result

    def get_text(self) -> str:
        """获取纯文本格式的历史"""
        lines = []
        for msg in self._messages:
            prefix = {"user": "用户", "assistant": "助手", "system": "系统"}.get(
                msg["role"], msg["role"]
            )
            lines.append(f"【{prefix}】{msg['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """清空短期记忆（新章节开始时调用）"""
        self._messages.clear()

    def trim_by_tokens(self, tokenizer=None) -> None:
        """
        按 token 数裁剪短期记忆
        如果没有传入 tokenizer，则按字符数粗略估算
        """
        if tokenizer:
            total_tokens = 0
            to_remove = 0
            for msg in self._messages:
                total_tokens += len(tokenizer.encode(msg["content"]))
                if total_tokens > self.max_tokens:
                    break
                to_remove += 1
            for _ in range(to_remove):
                if self._messages:
                    self._messages.popleft()
        else:
            # 粗略估算：1个中文字 ≈ 2 token
            total = sum(len(m["content"]) * 2 for m in self._messages)
            while total > self.max_tokens and self._messages:
                removed = self._messages.popleft()
                total -= len(removed["content"]) * 2

    @property
    def size(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return f"ShortTermMemory(messages={self.size}, window={self.window_size})"
