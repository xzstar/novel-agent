"""
大纲规划器

根据小说题材、世界观和用户输入，生成整部小说的卷级大纲。
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class OutlinePlanner:
    """大纲规划器"""

    def __init__(self, llm_client=None, config: Optional[dict] = None):
        self.llm_client = llm_client
        self.config = config or {}

    def generate_volume_outline(
        self,
        title: str,
        genre: str,
        world_setting: str,
        total_volumes: int = 5,
        chapters_per_volume: int = 30,
        main_character: str = "",
        core_conflict: str = "",
    ) -> dict:
        """
        生成整部小说的卷级大纲

        Returns:
            {
                "title": "小说标题",
                "genre": "题材",
                "world_setting": "世界观概述",
                "volumes": [
                    {
                        "volume": 1,
                        "title": "卷名",
                        "theme": "本卷主题",
                        "outline": "本卷大纲（500字）",
                        "key_events": ["事件1", "事件2", ...],
                        "character_arcs": "角色成长线",
                        "cliffhanger": "本卷结尾悬念"
                    },
                    ...
                ]
            }
        """
        system_prompt = self._build_outline_prompt(
            total_volumes, chapters_per_volume
        )

        user_prompt = f"""请为以下小说生成完整的卷级大纲：

小说标题：{title}
题材：{genre}
世界观设定：
{world_setting}

主角设定：{main_character or '请自行设计'}
核心冲突：{core_conflict or '请自行设计'}

请生成 {total_volumes} 卷的大纲。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=3
            )
            outline = json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
            logger.info(f"大纲生成完成: {len(outline.get('volumes', []))} 卷")
            return outline
        except Exception as e:
            logger.error(f"大纲生成失败: {e}")
            return self._generate_fallback_outline(title, genre, total_volumes)

    def refine_volume_outline(
        self,
        existing_outline: dict,
        volume_index: int,
        feedback: str,
    ) -> dict:
        """
        根据反馈修改某一卷的大纲

        Args:
            existing_outline: 现有完整大纲
            volume_index: 要修改的卷号（从1开始）
            feedback: 修改意见
        """
        volume = existing_outline["volumes"][volume_index - 1]

        system_prompt = """你是一个小说大纲修改专家。根据用户的修改意见，调整指定卷的大纲。
保持与前后卷的连贯性，只修改需要调整的部分。
输出修改后的完整卷大纲（JSON格式）。"""

        user_prompt = f"""当前卷大纲：
{json.dumps(volume, ensure_ascii=False, indent=2)}

前后卷概要：
- 前: {json.dumps(existing_outline['volumes'][volume_index-2], ensure_ascii=False) if volume_index > 1 else '无（第一卷）'}
- 后: {json.dumps(existing_outline['volumes'][volume_index], ensure_ascii=False) if volume_index < len(existing_outline['volumes']) else '无（最后一卷）'}

修改意见：{feedback}

请输出修改后的卷大纲。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            refined = json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
            existing_outline["volumes"][volume_index - 1] = refined
            return existing_outline
        except Exception as e:
            logger.error(f"大纲修改失败: {e}")
            return existing_outline

    def _build_outline_prompt(
        self, total_volumes: int, chapters_per_volume: int
    ) -> str:
        return f"""你是一个玄幻小说大纲设计大师。请为小说设计 {total_volumes} 卷的完整大纲。

## 设计原则
1. 每卷有明确的主题和核心冲突
2. 剧情层层递进，从小冲突走向大冲突
3. 角色成长线清晰，每卷有实质性进展
4. 每卷结尾留有悬念，引导读者继续阅读
5. 伏笔和回收要精心设计
6. 避免套路化，追求新颖的设定和转折

## 输出格式
严格按以下 JSON 格式输出：
{{
  "title": "小说标题",
  "genre": "题材类型",
  "world_setting": "世界观概述（200字）",
  "volumes": [
    {{
      "volume": 1,
      "title": "卷名",
      "theme": "本卷主题",
      "outline": "本卷大纲（300-500字，详细描述主要剧情走向）",
      "key_events": ["关键事件1", "关键事件2", ...],
      "character_arcs": "角色在本卷的成长变化",
      "cliffhanger": "本卷结尾的悬念或转折"
    }},
    ...
  ]
}}

## 节奏建议
- 第1卷：世界观建立 + 主角觉醒 + 初次冒险（起）
- 第2卷：势力扩展 + 中等冲突 + 身份确认（承）
- 第3-{total_volumes-1}卷：大冲突 + 联盟/背叛 + 力量跃升（转）
- 最后一卷：终极对决 + 真相揭晓 + 新世界开启（合）"""

    def _generate_fallback_outline(
        self, title: str, genre: str, total_volumes: int
    ) -> dict:
        """降级：生成基础大纲骨架"""
        volumes = []
        themes = ["起·觉醒", "承·历练", "转·风云", "合·归元", "终·天地"]
        for i in range(total_volumes):
            volumes.append({
                "volume": i + 1,
                "title": themes[i % len(themes)],
                "theme": f"第{i+1}卷",
                "outline": f"待规划",
                "key_events": [],
                "character_arcs": "待规划",
                "cliffhanger": "待设计",
            })
        return {
            "title": title,
            "genre": genre,
            "world_setting": "待完善",
            "volumes": volumes,
        }
