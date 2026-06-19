"""
记忆管理器 - 统一管理三层记忆

对外提供统一的读写接口，内部协调短期/中期/长期三层。
"""

import logging
from typing import Optional

from .short_term import ShortTermMemory
from .mid_term import MidTermMemory, ChapterSummary
from .long_term import LongTermMemory

logger = logging.getLogger(__name__)


class MemoryManager:
    """三层记忆统一管理"""

    def __init__(
        self,
        short_term_config: dict,
        mid_term_config: dict,
        long_term_config: dict,
        llm_client=None,
        embeddings=None,
    ):
        self.short_term = ShortTermMemory(short_term_config)
        self.mid_term = MidTermMemory(mid_term_config, llm_client)
        self.long_term = LongTermMemory(long_term_config, embeddings=embeddings)
        self.llm_client = llm_client

    def initialize(self) -> None:
        """初始化长期记忆（加载/创建向量库）"""
        self.long_term.initialize()
        logger.info("记忆系统初始化完成")

    def on_chapter_start(self, volume: int, chapter: int) -> str:
        """
        章节开始时，构建写作上下文

        Returns:
            组合了三层记忆的写作上下文
        """
        context_parts = []

        # 1. 长期记忆：检索相关的角色设定和世界观
        recent_summaries = self.mid_term.get_recent_summaries(3)
        if recent_summaries:
            last_summary = recent_summaries[-1]
            query = last_summary.summary
        else:
            query = "玄幻修仙 世界设定 主角"

        long_term_docs = self.long_term.search(query, top_k=5)
        if long_term_docs:
            context_parts.append("=== 相关设定 ===")
            for doc in long_term_docs:
                context_parts.append(f"[{doc.metadata.get('type', '未知')}] {doc.page_content}")

        # 2. 中期记忆：最近的章节摘要
        summaries = self.mid_term.get_recent_summaries(3)
        if summaries:
            context_parts.append("\n=== 近期剧情摘要 ===")
            for s in summaries:
                context_parts.append(
                    f"卷{s.volume} 第{s.chapter}章「{s.title}」: {s.summary}"
                )
                if s.key_events:
                    context_parts.append(f"  关键事件: {'; '.join(s.key_events)}")

        # 3. 短期记忆：当前写作对话
        short_term_text = self.short_term.get_text()
        if short_term_text:
            context_parts.append("\n=== 当前写作上下文 ===")
            context_parts.append(short_term_text)

        return "\n".join(context_parts)

    def on_chapter_end(
        self,
        volume: int,
        chapter: int,
        title: str,
        content: str,
    ) -> None:
        """
        章节结束时，更新三层记忆

        Args:
            volume: 卷号
            chapter: 章号
            title: 章节标题
            content: 章节正文
        """
        # 1. 中期记忆：生成章节摘要
        summary = self.mid_term.add_chapter(volume, chapter, title, content)

        # 2. 长期记忆：提取新出现的角色/设定/伏笔
        if summary and self.llm_client:
            self._extract_long_term_facts(summary, content)

        # 3. 短期记忆：清空，为下一章做准备
        self.short_term.clear()

        # 4. 持久化
        self.mid_term.save()
        self.long_term.save()

        logger.info(f"章节记忆更新完成: 卷{volume} 第{chapter}章")

    def _extract_long_term_facts(
        self, summary: ChapterSummary, content: str
    ) -> None:
        """从章节内容中提取长期事实，存入长期记忆"""
        system_prompt = """你是一个小说内容分析专家。请从给定的小说章节中提取以下类型的信息：

1. 新角色（之前未出现的角色，包含姓名、身份、能力、关系等）
2. 新设定（新的修炼体系、法术、物品、地点等）
3. 伏笔/悬念（埋下的伏笔、未解之谜、悬念线索）

对每条信息，给出类型标签和简洁描述。严格按 JSON 格式输出：
[
  {"type": "character", "content": "角色描述", "id": "char_xxx"},
  {"type": "worldbuilding", "content": "设定描述", "id": "wb_xxx"},
  {"type": "foreshadowing", "content": "伏笔描述", "id": "fs_xxx"}
]

如果没有发现新信息，输出空数组 []"""

        user_prompt = f"""章节标题：{summary.title}
涉及角色：{', '.join(summary.characters_involved)}
关键事件：{'; '.join(summary.key_events)}

章节内容（节选）：
{content[:3000]}

请提取新的长期事实。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            import json

            facts = json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
            for fact in facts:
                self.long_term.add(
                    content=fact["content"],
                    doc_type=fact["type"],
                    doc_id=fact["id"],
                )
            logger.info(f"提取并存储了 {len(facts)} 条长期事实")
        except Exception as e:
            logger.error(f"长期事实提取失败: {e}")

    def search(self, query: str, top_k: int = 5) -> str:
        """
        统一检索接口：同时从三层记忆中检索

        Returns:
            组合检索结果文本
        """
        results = []

        # 长期记忆检索
        long_docs = self.long_term.search(query, top_k=top_k)
        if long_docs:
            results.append("【设定与角色】")
            for doc in long_docs:
                results.append(f"  {doc.page_content}")

        # 中期记忆检索（基于关键词匹配摘要）
        recent = self.mid_term.get_recent_summaries(5)
        if recent:
            results.append("【近期剧情】")
            for s in recent:
                if any(kw in s.summary for kw in query.split() if len(kw) > 1):
                    results.append(
                        f"  卷{s.volume}第{s.chapter}章: {s.summary}"
                    )

        # 短期记忆
        short_text = self.short_term.get_text()
        if short_text:
            results.append("【当前上下文】")
            results.append(f"  {short_text[:500]}")

        return "\n".join(results)

    def save_all(self) -> None:
        """保存所有记忆"""
        self.mid_term.save()
        self.long_term.save()
        logger.info("所有记忆已保存")
