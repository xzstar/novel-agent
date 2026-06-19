"""
实体关系提取器

用 LLM 从小说文本中提取实体和带时间戳的关系三元组。
这是构建时序知识图谱的核心预处理模块。
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


# 实体类型定义
ENTITY_TYPES = {
    "character": "角色（人物）",
    "location": "地点（城市、山脉、秘境等）",
    "item": "物品（法宝、丹药、灵器等）",
    "faction": "势力（宗门、家族、联盟等）",
    "technique": "功法/技能（修炼功法、法术、神通等）",
    "event": "事件（大战、突破、拜师等）",
    "concept": "概念（修炼体系、境界划分等）",
}

# 关系类型定义
RELATION_TYPES = {
    "师徒": "师徒关系",
    "同门": "同门关系",
    "敌对": "敌对关系",
    "盟友": "盟友关系",
    "恋慕": "恋慕关系",
    "亲属": "亲属关系",
    "所属": "从属关系（角色属于某势力）",
    "持有": "持有关系（角色持有某物品）",
    "修炼": "修炼关系（角色修炼某功法）",
    "位于": "位置关系（某物/人位于某地）",
    "创造": "创造关系（某角色创造了某物）",
    "事件参与": "参与关系（某角色参与了某事件）",
    "因果": "因果关系（某事导致了某事）",
}


class EntityExtractor:
    """用 LLM 从文本中提取实体和关系"""

    def __init__(self, llm_client=None):
        self.llm_client = llm_client

    def extract_from_chapter(
        self,
        volume: int,
        chapter: int,
        title: str,
        content: str,
    ) -> dict:
        """
        从一章内容中提取实体和关系

        Returns:
            {
                "entities": [{"name": "...", "type": "...", "attributes": {...}}],
                "relations": [{"subject": "...", "relation": "...", "object": "...", "description": "..."}]
            }
        """
        if not self.llm_client:
            logger.warning("LLM 客户端未设置，无法提取实体关系")
            return {"entities": [], "relations": []}

        system_prompt = self._build_extraction_prompt()

        user_prompt = f"""请从以下小说章节中提取实体和关系。

卷 {volume} · 第 {chapter} 章「{title}」

正文内容：
{content[:4000]}

请严格按 JSON 格式输出提取结果。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            result = json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
            return result
        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"实体关系提取失败: {e}")
            return {"entities": [], "relations": []}

    def extract_characters(self, content: str) -> list[dict]:
        """只提取角色信息（轻量版，用于快速更新）"""
        if not self.llm_client:
            return []

        system_prompt = """从小说文本中提取所有出场角色。
对每个角色给出：姓名、身份/地位、当前境界/实力、与其他角色的关系。

输出 JSON 数组：
[
  {"name": "...", "identity": "...", "power_level": "...", "relationships": ["与XX是师徒", "与XX敌对"]}
]"""

        try:
            response = self.llm_client.chat(system_prompt, content[:3000])
            return json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
        except Exception as e:
            logger.error(f"角色提取失败: {e}")
            return []

    def _build_extraction_prompt(self) -> str:
        """构建实体关系提取的完整提示词"""
        entity_types_str = "\n".join(
            f"  - {k}: {v}" for k, v in ENTITY_TYPES.items()
        )
        relation_types_str = "\n".join(
            f"  - {k}: {v}" for k, v in RELATION_TYPES.items()
        )

        return f"""你是一个小说内容结构化分析专家。请从给定的小说章节中提取实体和关系。

## 实体类型
{entity_types_str}

## 关系类型
{relation_types_str}
（也可以提取不在上述列表中的关系，用简洁的中文动词/名词描述）

## 输出格式
严格按以下 JSON 格式输出：
{{
  "entities": [
    {{
      "name": "实体名称",
      "type": "实体类型（从上方选择）",
      "attributes": {{
        "identity": "身份描述",
        "power_level": "境界/实力",
        "personality": "性格特征",
        "other": "其他重要属性"
      }}
    }}
  ],
  "relations": [
    {{
      "subject": "主体实体名称",
      "relation": "关系类型",
      "object": "客体实体名称",
      "description": "关系描述（一句话）"
    }}
  ]
}}

## 注意事项
1. 每个实体只需提取一次，属性尽可能完整
2. 关系要带具体描述，不要只写类型
3. 对于变化的关系（如从敌人变为朋友），用一条关系记录当前状态，description 中说明变化
4. 不要遗漏重要的配角和道具"""
