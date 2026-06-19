"""
章节细纲规划器

将卷级大纲拆解为章节级别的写作要点。
每章包含：标题、场景、角色、冲突、节奏标记。
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ChapterPlanner:
    """章节细纲规划器"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def plan_chapters(
        self,
        volume_outline: dict,
        previous_chapters_summary: str = "",
        world_setting: str = "",
    ) -> list[dict]:
        """
        为一卷生成章节细纲

        Args:
            volume_outline: 卷级大纲
            previous_chapters_summary: 前文摘要
            world_setting: 世界观设定

        Returns:
            章节细纲列表
        """
        system_prompt = self._build_chapter_plan_prompt()

        user_prompt = f"""请为以下卷大纲生成章节细纲：

## 卷大纲
卷号：{volume_outline.get('volume', 1)}
卷名：{volume_outline.get('title', '')}
主题：{volume_outline.get('theme', '')}
大纲：{volume_outline.get('outline', '')}
关键事件：{json.dumps(volume_outline.get('key_events', []), ensure_ascii=False)}
角色成长线：{volume_outline.get('character_arcs', '')}
结尾悬念：{volume_outline.get('cliffhanger', '')}

## 世界观
{world_setting[:1000] if world_setting else '参考卷大纲中的设定'}

## 前文摘要
{previous_chapters_summary or '这是第一卷，无需前文摘要'}

请生成章节细纲。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=3
            )
            chapters = json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
            logger.info(f"章节细纲生成: {len(chapters)} 章")
            return chapters
        except Exception as e:
            logger.error(f"章节细纲生成失败: {e}")
            return self._generate_fallback_chapters(volume_outline)

    def plan_single_chapter(
        self,
        volume_outline: dict,
        chapter_index: int,
        previous_chapter_text: str = "",
        previous_chapters_summary: str = "",
    ) -> dict:
        """
        为单章生成细纲（更精细的控制）

        Args:
            volume_outline: 卷级大纲
            chapter_index: 章节序号（从1开始）
            previous_chapter_text: 上一章正文（最后500字）
            previous_chapters_summary: 前文摘要
        """
        system_prompt = """你是一个玄幻小说章节规划专家。根据卷级大纲和前文内容，
为指定章节生成详细的写作细纲。

输出 JSON 格式：
{
  "chapter": 章节序号,
  "title": "章节标题（4-6字，有文学感）",
  "scenes": [
    {
      "location": "场景地点",
      "characters": ["出场角色"],
      "action": "场景中的主要动作/事件",
      "emotion": "情感基调",
      "purpose": "这个场景在剧情中的作用"
    }
  ],
  "conflict": "本章核心冲突",
  "climax": "本章高潮时刻",
  "ending_hook": "章末悬念/钩子",
  "pacing": "节奏标记（slow/medium/fast/climax）",
  "key_dialogue_hints": ["关键对话提示1", "..."],
  "foreshadowing": "本章埋下的伏笔（如有）",
  "callback": "本章回收的伏笔（如有）"
}"""

        user_prompt = f"""卷大纲：{json.dumps(volume_outline, ensure_ascii=False, indent=2)[:2000]}

前文摘要：{previous_chapters_summary[-500:] or '无'}
上一章结尾：{previous_chapter_text[-500:] or '无'}

请为第 {chapter_index} 章生成写作细纲。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            return json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
        except Exception as e:
            logger.error(f"单章细纲生成失败: {e}")
            return {
                "chapter": chapter_index,
                "title": f"第{chapter_index}章",
                "scenes": [],
                "conflict": "待规划",
                "pacing": "medium",
            }

    def _build_chapter_plan_prompt(self) -> str:
        return """你是一个玄幻小说章节规划大师。请根据卷级大纲生成章节细纲。

## 规划原则
1. 每章 2000-4000 字，有明确的场景和冲突
2. 节奏要有起伏：快-慢-快-慢，避免一成不变
3. 章末必须有钩子（悬念/转折/新信息），引导继续阅读
4. 角色出场要自然，不要一次性堆砌
5. 伏笔埋设和回收要有计划
6. 对话提示要体现角色性格差异

## 节奏安排建议
- 开篇2-3章：快节奏，建立悬念和核心设定
- 中间章节：快慢交替，推进剧情+角色塑造
- 每5章一个小高潮
- 卷末2-3章：高潮+大转折

## 输出格式
严格按 JSON 数组格式输出：
[
  {
    "chapter": 1,
    "title": "章节标题",
    "scenes": [
      {
        "location": "场景地点",
        "characters": ["出场角色"],
        "action": "主要事件",
        "emotion": "情感基调",
        "purpose": "场景作用"
      }
    ],
    "conflict": "核心冲突",
    "climax": "高潮时刻",
    "ending_hook": "章末钩子",
    "pacing": "slow/medium/fast/climax",
    "key_dialogue_hints": ["对话提示"],
    "foreshadowing": "埋伏笔",
    "callback": "回收伏笔"
  },
  ...
]"""

    def _generate_fallback_chapters(self, volume_outline: dict) -> list[dict]:
        """降级：生成基础章节骨架"""
        chapters = []
        for i in range(30):  # 默认30章
            chapters.append({
                "chapter": i + 1,
                "title": f"第{i+1}章",
                "scenes": [],
                "conflict": "待规划",
                "pacing": "medium" if i % 5 != 4 else "climax",
            })
        return chapters
