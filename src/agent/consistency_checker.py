"""
一致性检查器

检查新生成的章节内容与已有设定/剧情是否矛盾。
利用长期记忆和时序知识图谱做交叉验证。
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ConsistencyChecker:
    """一致性检查器"""

    def __init__(
        self,
        llm_client=None,
        memory_manager=None,
        temporal_graph=None,
    ):
        self.llm_client = llm_client
        self.memory_manager = memory_manager
        self.temporal_graph = temporal_graph

    def check_chapter(
        self,
        content: str,
        volume: int,
        chapter: int,
        chapter_plan: dict,
    ) -> dict:
        """
        检查章节一致性

        Returns:
            {
                "is_consistent": bool,
                "issues": [{"type": "...", "description": "...", "severity": "high/medium/low"}],
                "suggestions": ["修改建议1", ...],
            }
        """
        if not self.llm_client:
            logger.warning("LLM 客户端未设置，跳过一致性检查")
            return {"is_consistent": True, "issues": [], "suggestions": []}

        # 1. 收集上下文
        context = self._collect_context(volume, chapter, content)

        # 2. LLM 检查
        result = self._llm_check(content, chapter_plan, context)

        return result

    def _collect_context(
        self, volume: int, chapter: int, content: str
    ) -> str:
        """收集用于一致性检查的上下文"""
        context_parts = []

        # 长期记忆中的角色设定
        if self.memory_manager:
            # 检索与当前内容相关的设定
            related_docs = self.memory_manager.long_term.search(
                content[:200], top_k=10
            )
            if related_docs:
                context_parts.append("【已有角色/设定】")
                for doc in related_docs:
                    context_parts.append(
                        f"  [{doc.metadata.get('type', '?')}] {doc.page_content}"
                    )

        # 时序图谱中的角色状态
        if self.temporal_graph:
            context_parts.append("\n【角色关系现状】")
            # 从内容中识别已知的角色名
            for entity_name, info in self.temporal_graph._entities.items():
                if info.get("type") == "character" and entity_name in content:
                    timeline = self.temporal_graph.get_entity_timeline(entity_name)
                    if timeline:
                        latest = timeline[-1]
                        context_parts.append(
                            f"  {entity_name}: 最近状态 - {latest.relation} {latest.object} "
                            f"({latest.chapter_info})"
                        )

        # 近期剧情摘要
        if self.memory_manager:
            summaries = self.memory_manager.mid_term.get_recent_summaries(5)
            if summaries:
                context_parts.append("\n【近期剧情】")
                for s in summaries:
                    context_parts.append(
                        f"  卷{s.volume}第{s.chapter}章: {s.summary}"
                    )

        return "\n".join(context_parts) if context_parts else "无额外上下文"

    def _llm_check(
        self,
        content: str,
        chapter_plan: dict,
        context: str,
    ) -> dict:
        """用 LLM 做一致性检查"""
        system_prompt = """你是一个小说内容一致性审核专家。请检查新章节是否存在以下问题：

1. **设定矛盾**：与已有的角色设定、世界观、修炼体系等冲突
2. **剧情矛盾**：与已发生的剧情事件冲突（如角色不应该出现在某地、能力不一致等）
3. **时间线错误**：事件顺序与已有时间线冲突
4. **角色行为不一致**：角色的行为与已建立的性格/动机冲突
5. **伏笔断裂**：之前埋下的伏笔被遗忘或矛盾处理

输出 JSON 格式：
{
  "is_consistent": true/false,
  "issues": [
    {
      "type": "设定矛盾/剧情矛盾/时间线错误/角色行为不一致/伏笔断裂",
      "description": "具体问题描述",
      "severity": "high/medium/low",
      "location": "问题出现的大致位置"
    }
  ],
  "suggestions": ["修改建议1", "修改建议2"]
}

如果没有问题，输出 is_consistent: true，issues 为空数组。"""

        user_prompt = f"""## 新章节内容
{content[:3000]}

## 章节细纲
{json.dumps(chapter_plan, ensure_ascii=False)[:500]}

## 已有设定和剧情上下文
{context[:2000]}

请检查一致性。"""

        try:
            response = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            result = json.loads(
                response.strip().strip("```json").strip("```").strip()
            )
            issue_count = len(result.get("issues", []))
            if issue_count > 0:
                logger.warning(f"一致性检查发现 {issue_count} 个问题")
            else:
                logger.info("一致性检查通过")
            return result
        except Exception as e:
            logger.error(f"一致性检查失败: {e}")
            return {"is_consistent": True, "issues": [], "suggestions": []}

    def auto_fix(
        self,
        content: str,
        issues: list[dict],
    ) -> str:
        """
        自动修复一致性问题

        对 high severity 的问题尝试用 LLM 修改
        """
        if not issues or not self.llm_client:
            return content

        high_issues = [i for i in issues if i.get("severity") == "high"]
        if not high_issues:
            return content

        system_prompt = """你是一个小说修改专家。请根据指出的一致性问题，修改正文中的矛盾之处。
保持原文的风格和节奏，只修改有问题的部分，不要大幅重写。"""

        issues_text = "\n".join(
            f"- [{i.get('type', '?')}] {i.get('description', '')} (位置: {i.get('location', '未知')})"
            for i in high_issues
        )

        user_prompt = f"""原文：
{content}

需要修复的问题：
{issues_text}

请输出修改后的完整正文。"""

        try:
            fixed = self.llm_client.chat_with_retry(
                system_prompt, user_prompt, max_retries=2
            )
            logger.info(f"自动修复了 {len(high_issues)} 个高严重性问题")
            return fixed
        except Exception as e:
            logger.error(f"自动修复失败: {e}")
            return content
