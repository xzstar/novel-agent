"""
中期记忆 - Checkpoint + 摘要压缩

对已写章节内容做定期摘要，保持跨章节的剧情连贯。
避免上下文无限膨胀。
"""

import json
import logging
import os
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)


class ChapterSummary:
    """单章摘要数据结构"""

    def __init__(
        self,
        volume: int,
        chapter: int,
        title: str,
        summary: str,
        key_events: list[str],
        characters_involved: list[str],
        timestamp: Optional[str] = None,
    ):
        self.volume = volume
        self.chapter = chapter
        self.title = title
        self.summary = summary
        self.key_events = key_events
        self.characters_involved = characters_involved
        self.timestamp = timestamp or datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "volume": self.volume,
            "chapter": self.chapter,
            "title": self.title,
            "summary": self.summary,
            "key_events": self.key_events,
            "characters_involved": self.characters_involved,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ChapterSummary":
        return cls(**data)


class MidTermMemory:
    """中期记忆：章节摘要存储与检索"""

    def __init__(self, config: dict, llm_client=None):
        self.config = config
        self.summary_interval = config.get("summary_interval", 3)
        self.max_summary_tokens = config.get("max_summary_tokens", 2048)
        self.llm_client = llm_client

        # 存储所有章节摘要
        self._summaries: list[ChapterSummary] = []
        # 卷级别摘要
        self._volume_summaries: dict[int, str] = {}

        self._save_path = "./data/plot_summaries"

    def add_chapter(
        self,
        volume: int,
        chapter: int,
        title: str,
        content: str,
    ) -> Optional[ChapterSummary]:
        """
        添加章节内容，自动生成摘要

        Args:
            volume: 卷号
            chapter: 章号
            title: 章节标题
            content: 章节正文

        Returns:
            生成的摘要，如果 LLM 不可用则返回 None
        """
        if not self.llm_client:
            logger.warning("LLM 客户端未设置，跳过摘要生成")
            return None

        summary = self._generate_summary(volume, chapter, title, content)
        if summary:
            self._summaries.append(summary)
            logger.info(
                f"已生成摘要: 卷{volume} 第{chapter}章「{title}」"
            )

            # 检查是否需要生成卷级摘要
            if len(self._summaries) % self.summary_interval == 0:
                self._generate_volume_summary(volume)

            return summary
        return None

    def _generate_summary(
        self, volume: int, chapter: int, title: str, content: str
    ) -> Optional[ChapterSummary]:
        """用 LLM 生成章节摘要"""
        system_prompt = """你是一个小说摘要专家。请对给定的小说章节生成结构化摘要。

输出格式：
1. 摘要（200字以内，概括本章核心剧情）
2. 关键事件（3-5个，每项一句话）
3. 涉及角色（列出本章出场的主要角色）

严格按以下 JSON 格式输出：
{
  "summary": "...",
  "key_events": ["...", "..."],
  "characters_involved": ["...", "..."]
}"""

        user_prompt = f"""卷 {volume} · 第 {chapter} 章「{title}」

正文内容：
{content}

请生成结构化摘要。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            # 尝试解析 JSON
            data = json.loads(response.strip().strip("```json").strip("```").strip())
            return ChapterSummary(
                volume=volume,
                chapter=chapter,
                title=title,
                summary=data.get("summary", ""),
                key_events=data.get("key_events", []),
                characters_involved=data.get("characters_involved", []),
            )
        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"摘要生成失败: {e}")
            # 降级：手动截取前200字作为摘要
            return ChapterSummary(
                volume=volume,
                chapter=chapter,
                title=title,
                summary=content[:200] + "...",
                key_events=[],
                characters_involved=[],
            )

    def _generate_volume_summary(self, volume: int) -> None:
        """生成卷级摘要"""
        volume_chapters = [
            s for s in self._summaries if s.volume == volume
        ]
        if not volume_chapters or not self.llm_client:
            return

        chapter_summaries = "\n".join(
            f"第{s.chapter}章「{s.title}」: {s.summary}"
            for s in volume_chapters
        )

        system_prompt = "你是一个小说摘要专家。请根据以下各章摘要，生成一段卷级摘要（500字以内），概括本卷的核心剧情走向和关键转折。"

        user_prompt = f"第 {volume} 卷 各章摘要：\n{chapter_summaries}\n\n请生成卷级摘要。"

        try:
            summary = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            self._volume_summaries[volume] = summary
            logger.info(f"已生成卷 {volume} 摘要")
        except Exception as e:
            logger.error(f"卷级摘要生成失败: {e}")

    def get_recent_summaries(self, n: int = 3) -> list[ChapterSummary]:
        """获取最近 N 章的摘要"""
        return self._summaries[-n:] if self._summaries else []

    def get_volume_summary(self, volume: int) -> Optional[str]:
        """获取卷级摘要"""
        return self._volume_summaries.get(volume)

    def get_all_summaries_text(self) -> str:
        """获取所有摘要的文本形式，用于构建上下文"""
        lines = []
        for vol in sorted(set(s.volume for s in self._summaries)):
            vol_summary = self._volume_summaries.get(vol, "")
            if vol_summary:
                lines.append(f"【第{vol}卷摘要】{vol_summary}")
            chapters = [s for s in self._summaries if s.volume == vol]
            for s in sorted(chapters, key=lambda x: x.chapter):
                lines.append(
                    f"  第{s.chapter}章「{s.title}」: {s.summary}"
                )
        return "\n".join(lines)

    def save(self, path: Optional[str] = None) -> None:
        """持久化保存摘要"""
        save_path = path or self._save_path
        os.makedirs(save_path, exist_ok=True)

        # 保存章节摘要
        summaries_data = [s.to_dict() for s in self._summaries]
        with open(os.path.join(save_path, "chapter_summaries.json"), "w", encoding="utf-8") as f:
            json.dump(summaries_data, f, ensure_ascii=False, indent=2)

        # 保存卷级摘要
        with open(os.path.join(save_path, "volume_summaries.json"), "w", encoding="utf-8") as f:
            json.dump(self._volume_summaries, f, ensure_ascii=False, indent=2)

        logger.info(f"中期记忆已保存至 {save_path}")

    def load(self, path: Optional[str] = None) -> None:
        """加载持久化的摘要"""
        load_path = path or self._save_path

        chapter_path = os.path.join(load_path, "chapter_summaries.json")
        if os.path.exists(chapter_path):
            with open(chapter_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._summaries = [ChapterSummary.from_dict(d) for d in data]

        volume_path = os.path.join(load_path, "volume_summaries.json")
        if os.path.exists(volume_path):
            with open(volume_path, "r", encoding="utf-8") as f:
                self._volume_summaries = json.load(f)

        # 确保 key 是 int
        self._volume_summaries = {
            int(k): v for k, v in self._volume_summaries.items()
        }

        logger.info(
            f"中期记忆已加载: {len(self._summaries)} 章摘要, "
            f"{len(self._volume_summaries)} 卷摘要"
        )

    @property
    def total_chapters(self) -> int:
        return len(self._summaries)

    def __repr__(self) -> str:
        return f"MidTermMemory(chapters={self.total_chapters})"
