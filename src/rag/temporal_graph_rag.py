"""
Temporal Graph RAG - 时序图谱检索

基于时序知识图谱的检索，追踪角色关系变化和剧情发展。
负责"时序关联"——向量检索无法回答的"谁什么时候做了什么"问题。

参考论文: TG-RAG, STAR-RAG
核心思路：
1. 时序子图检索：按时间范围提取子图
2. 实体检索：找到与查询相关的实体
3. 知识检索：从相关实体提取有效知识
4. 源文本提取：回溯到原始文本
5. LLM 增强生成：基于检索结果生成回答
"""

import json
import logging
from typing import Optional

from ..graph.temporal_graph import TemporalKnowledgeGraph, TemporalRelation

logger = logging.getLogger(__name__)


class TemporalGraphRAG:
    """
    时序图谱 RAG

    三层交互检索器（Three-layer Interactive Retriever）：
    1. 时序子图检索：定位时间范围
    2. 节点检索：在子图中找到相关实体
    3. 知识检索：从实体节点提取有效知识
    """

    def __init__(
        self,
        temporal_graph: TemporalKnowledgeGraph,
        llm_client=None,
    ):
        self.temporal_graph = temporal_graph
        self.llm_client = llm_client

    def retrieve(
        self,
        query: str,
        current_timestamp: str = "",
        time_window: int = 0,
    ) -> dict:
        """
        时序检索主入口

        Args:
            query: 查询文本（如"主角和反派的关系变化"）
            current_timestamp: 当前时间点（如"v1_c010"）
            time_window: 时间窗口

        Returns:
            {
                "subgraph_summary": str,     # 子图摘要
                "entity_timelines": dict,    # 相关实体的时间线
                "relation_histories": dict,  # 关系演变历史
            }
        """
        # Step 1: 识别查询中涉及的实体
        entities = self._identify_entities(query)

        # Step 2: 获取时序子图
        if current_timestamp:
            subgraph = self.temporal_graph.get_subgraph_at_time(
                current_timestamp, window=time_window
            )
        else:
            subgraph = self.temporal_graph._graph

        # Step 3: 实体时间线检索
        entity_timelines = {}
        for entity_name in entities:
            timeline = self.temporal_graph.get_entity_timeline(entity_name)
            if timeline:
                entity_timelines[entity_name] = [
                    rel.to_dict() for rel in timeline
                ]

        # Step 4: 关系演变历史
        relation_histories = {}
        for i, e1 in enumerate(entities):
            for e2 in entities[i + 1:]:
                history = self.temporal_graph.get_relation_history(e1, e2)
                if history:
                    key = f"{e1} ↔ {e2}"
                    relation_histories[key] = [rel.to_dict() for rel in history]

        # Step 5: 生成子图摘要
        subgraph_summary = self._summarize_subgraph(
            query, entity_timelines, relation_histories
        )

        return {
            "subgraph_summary": subgraph_summary,
            "entity_timelines": entity_timelines,
            "relation_histories": relation_histories,
        }

    def retrieve_for_writing(
        self,
        chapter_outline: str,
        volume: int,
        chapter: int,
        key_characters: Optional[list[str]] = None,
    ) -> str:
        """
        为写作场景构建时序检索上下文

        Args:
            chapter_outline: 章节大纲
            volume: 卷号
            chapter: 章号
            key_characters: 本章关键角色列表

        Returns:
            格式化的时序上下文文本
        """
        timestamp = f"v{volume}_c{chapter:03d}"
        context_parts = []

        # 1. 关键角色的历史时间线
        if key_characters:
            context_parts.append("【角色时间线】")
            for char_name in key_characters:
                timeline = self.temporal_graph.get_entity_timeline(char_name)
                if timeline:
                    context_parts.append(f"  {char_name}:")
                    for rel in timeline[-5:]:  # 只取最近5条
                        context_parts.append(
                            f"    [{rel.chapter_info}] "
                            f"{rel.relation} → {rel.object}"
                            f"{f' ({rel.description})' if rel.description else ''}"
                        )

        # 2. 关键角色间的关系演变
        if key_characters and len(key_characters) >= 2:
            context_parts.append("\n【角色关系演变】")
            for i, c1 in enumerate(key_characters):
                for c2 in key_characters[i + 1:]:
                    history = self.temporal_graph.get_relation_history(c1, c2)
                    if history:
                        context_parts.append(f"  {c1} ↔ {c2}:")
                        for rel in history:
                            context_parts.append(
                                f"    [{rel.chapter_info}] "
                                f"{rel.relation} - {rel.description}"
                            )

        # 3. 当前时间点之前的重要事件
        recent_relations = []
        for ts, rels in sorted(self.temporal_graph._relations_by_time.items()):
            if ts <= timestamp:
                recent_relations.extend(rels)

        if recent_relations:
            # 只取最近10条重要关系
            context_parts.append("\n【近期重要动态】")
            for rel in recent_relations[-10:]:
                context_parts.append(
                    f"  [{rel.chapter_info}] "
                    f"{rel.subject} → {rel.relation} → {rel.object}"
                )

        # 4. 如果有 LLM，做一步综合摘要
        if self.llm_client and context_parts:
            context_text = "\n".join(context_parts)
            summary = self._llm_summarize_context(chapter_outline, context_text)
            if summary:
                context_parts.insert(0, f"【时序图谱综合分析】\n{summary}\n")

        return "\n".join(context_parts) if context_parts else ""

    def _identify_entities(self, query: str) -> list[str]:
        """
        从查询中识别实体

        优先用 LLM，降级用图谱中的实体名称匹配
        """
        # 简单方案：用图谱中已有的实体名做字符串匹配
        known_entities = self.temporal_graph._entities.keys()
        found = []
        for entity_name in known_entities:
            if entity_name in query:
                found.append(entity_name)

        # 如果没匹配到，尝试用 LLM
        if not found and self.llm_client:
            try:
                entity_list = ", ".join(list(known_entities)[:50])
                response = self.llm_client.chat(
                    "你是一个实体识别助手。从查询中找出与已知实体列表匹配的实体名称，只返回匹配到的名称，用逗号分隔。",
                    f"已知实体: {entity_list}\n\n查询: {query}\n\n请返回匹配到的实体名称。",
                )
                found = [name.strip() for name in response.split(",") if name.strip()]
            except Exception as e:
                logger.error(f"LLM 实体识别失败: {e}")

        return found

    def _summarize_subgraph(
        self,
        query: str,
        entity_timelines: dict,
        relation_histories: dict,
    ) -> str:
        """生成子图摘要"""
        parts = []

        for entity, timeline in entity_timelines.items():
            if timeline:
                recent = timeline[-3:]  # 最近3条
                parts.append(
                    f"{entity} 最近动态: "
                    + "; ".join(
                        f"{r['relation']}{r['object']}({r['chapter_info']})"
                        for r in recent
                    )
                )

        for pair, history in relation_histories.items():
            if history:
                parts.append(
                    f"{pair} 关系演变: "
                    + " → ".join(
                        f"{r['relation']}({r['chapter_info']})" for r in history
                    )
                )

        return "\n".join(parts)

    def _llm_summarize_context(
        self, chapter_outline: str, context_text: str
    ) -> Optional[str]:
        """用 LLM 对时序上下文做综合摘要"""
        system_prompt = """你是一个小说写作助手。根据时序知识图谱的检索结果，
为当前章节的写作提供关键背景提示。重点关注：
1. 角色关系的最新状态和演变趋势
2. 尚未解决的伏笔和悬念
3. 可能影响当前剧情的因果链条
请用简洁的要点列出，不超过200字。"""

        try:
            return self.llm_client.chat(
                system_prompt,
                f"章节大纲: {chapter_outline}\n\n时序上下文:\n{context_text}",
            )
        except Exception as e:
            logger.error(f"LLM 摘要失败: {e}")
            return None
