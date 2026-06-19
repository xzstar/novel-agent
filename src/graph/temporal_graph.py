"""
时序知识图谱

核心数据结构，将小说内容建模为带时间戳的知识图谱。
节点是实体（角色、地点、物品、势力），边是带时间戳的关系。

结构：
- 下层：时序知识图谱（实体 + 带时间戳的关系三元组）
- 上层：层次化时间图（卷 → 章 → 节）
- 跨层连接：时间节点指向该时间段活跃的关系边

参考论文: TG-RAG (Temporal GraphRAG)
"""

import json
import logging
import os
from collections import defaultdict
from datetime import datetime
from typing import Optional

import networkx as nx

logger = logging.getLogger(__name__)


class TemporalRelation:
    """带时间戳的关系"""

    def __init__(
        self,
        subject: str,
        relation: str,
        object: str,
        timestamp: str,
        chapter_info: str = "",
        description: str = "",
    ):
        self.subject = subject
        self.relation = relation
        self.object = object
        self.timestamp = timestamp
        self.chapter_info = chapter_info
        self.description = description

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "timestamp": self.timestamp,
            "chapter_info": self.chapter_info,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TemporalRelation":
        return cls(**data)

    def __repr__(self) -> str:
        return (
            f"({self.subject})-[{self.relation}@{self.timestamp}]->({self.object})"
        )


class TimeNode:
    """时间层次节点"""

    def __init__(
        self,
        level: str,      # "卷" / "章" / "节"
        index: int,       # 序号
        label: str = "",  # 标签（如"第一卷·云起"）
        summary: str = "", # 该时间段的摘要
    ):
        self.level = level
        self.index = index
        self.label = label
        self.summary = summary

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "index": self.index,
            "label": self.label,
            "summary": self.summary,
        }


class TemporalKnowledgeGraph:
    """
    时序知识图谱

    双层结构：
    1. 时序知识图谱：实体 + 带时间戳的关系
    2. 层次化时间图：卷/章/节 的树状结构

    支持增量更新和时序检索。
    """

    def __init__(self, config: dict):
        self.config = config
        self.store_path = config.get("graph_store_path", "./data/temporal_graph")

        # 时序知识图谱
        self._graph = nx.DiGraph()
        # 实体 -> 属性映射
        self._entities: dict[str, dict] = {}
        # 时间戳 -> 关系列表
        self._relations_by_time: dict[str, list[TemporalRelation]] = defaultdict(list)

        # 层次化时间图
        self._time_tree = nx.DiGraph()
        self._time_nodes: dict[str, TimeNode] = {}

        # 实体 -> 最新知识（避免旧知识覆盖新知识）
        self._entity_latest: dict[str, dict[str, str]] = defaultdict(dict)

    # ========== 实体操作 ==========

    def add_entity(
        self,
        name: str,
        entity_type: str,
        attributes: Optional[dict] = None,
        timestamp: str = "",
    ) -> None:
        """
        添加实体

        Args:
            name: 实体名称（如"叶辰"）
            entity_type: 类型 (character/location/item/faction/technique)
            attributes: 属性字典
            timestamp: 首次出现时间
        """
        if name not in self._entities:
            self._entities[name] = {
                "type": entity_type,
                "first_seen": timestamp,
                "attributes": attributes or {},
            }
            self._graph.add_node(name, **self._entities[name])
            logger.debug(f"实体添加: {name} ({entity_type})")
        else:
            # 更新属性
            if attributes:
                self._entities[name]["attributes"].update(attributes)
                self._graph.nodes[name].update(attributes)

        # 更新最新知识
        if timestamp and entity_type in ("character", "faction"):
            self._entity_latest[name][timestamp] = json.dumps(
                attributes or {}, ensure_ascii=False
            )

    def get_entity(self, name: str) -> Optional[dict]:
        """获取实体信息"""
        return self._entities.get(name)

    def search_entities(
        self,
        entity_type: Optional[str] = None,
        keyword: Optional[str] = None,
    ) -> list[str]:
        """搜索实体"""
        results = []
        for name, info in self._entities.items():
            if entity_type and info.get("type") != entity_type:
                continue
            if keyword and keyword not in name:
                continue
            results.append(name)
        return results

    # ========== 关系操作 ==========

    def add_relation(self, relation: TemporalRelation) -> None:
        """
        添加带时间戳的关系

        同一实体对在不同时间的关系会被保存为不同的边，
        保留历史演变。
        """
        # 确保实体存在
        if relation.subject not in self._entities:
            self.add_entity(relation.subject, "unknown", timestamp=relation.timestamp)
        if relation.object not in self._entities:
            self.add_entity(relation.object, "unknown", timestamp=relation.timestamp)

        # 边的 key 由关系类型 + 时间戳唯一确定
        edge_key = f"{relation.relation}@{relation.timestamp}"

        self._graph.add_edge(
            relation.subject,
            relation.object,
            key=edge_key,
            relation=relation.relation,
            timestamp=relation.timestamp,
            chapter_info=relation.chapter_info,
            description=relation.description,
        )

        self._relations_by_time[relation.timestamp].append(relation)

        logger.debug(
            f"关系添加: {relation}"
        )

    def add_relation_simple(
        self,
        subject: str,
        relation: str,
        object: str,
        volume: int,
        chapter: int,
        description: str = "",
    ) -> None:
        """简化版：用卷号+章号作为时间戳"""
        timestamp = f"v{volume}_c{chapter:03d}"
        chapter_info = f"第{volume}卷 第{chapter}章"
        rel = TemporalRelation(
            subject=subject,
            relation=relation,
            object=object,
            timestamp=timestamp,
            chapter_info=chapter_info,
            description=description,
        )
        self.add_relation(rel)

    # ========== 时间层次操作 ==========

    def add_time_node(
        self,
        level: str,
        index: int,
        label: str = "",
        summary: str = "",
        parent_key: Optional[str] = None,
    ) -> str:
        """
        添加时间层次节点

        Args:
            level: "卷" / "章" / "节"
            index: 序号
            label: 标签
            summary: 摘要
            parent_key: 父节点 key

        Returns:
            节点 key
        """
        key = f"{level}_{index:03d}"
        node = TimeNode(
            level=level,
            index=index,
            label=label,
            summary=summary,
        )
        self._time_nodes[key] = node
        self._time_tree.add_node(key, **node.to_dict())

        if parent_key and parent_key in self._time_tree:
            self._time_tree.add_edge(parent_key, key)

        return key

    def update_time_summary(self, key: str, summary: str) -> None:
        """更新时间节点的摘要"""
        if key in self._time_nodes:
            self._time_nodes[key].summary = summary
            self._time_tree.nodes[key]["summary"] = summary

    # ========== 时序检索 ==========

    def get_subgraph_at_time(
        self,
        timestamp: str,
        window: int = 0,
    ) -> nx.DiGraph:
        """
        获取某时间点的子图

        Args:
            timestamp: 时间戳（如 "v1_c003"）
            window: 时间窗口大小（向前看 window 个时间步）

        Returns:
            子图
        """
        # 找到所有 <= timestamp 的关系
        all_timestamps = sorted(self._relations_by_time.keys())

        try:
            idx = all_timestamps.index(timestamp)
        except ValueError:
            # 找到最近的时间点
            idx = len(all_timestamps) - 1
            for i, ts in enumerate(all_timestamps):
                if ts > timestamp:
                    idx = i - 1
                    break

        # 收集时间窗口内的关系
        start_idx = max(0, idx - window)
        relevant_timestamps = all_timestamps[start_idx : idx + 1]

        subgraph = nx.DiGraph()
        for ts in relevant_timestamps:
            for rel in self._relations_by_time[ts]:
                subgraph.add_node(rel.subject, **self._entities.get(rel.subject, {}))
                subgraph.add_node(rel.object, **self._entities.get(rel.object, {}))
                subgraph.add_edge(
                    rel.subject,
                    rel.object,
                    relation=rel.relation,
                    timestamp=rel.timestamp,
                    description=rel.description,
                )

        return subgraph

    def get_entity_timeline(self, entity_name: str) -> list[TemporalRelation]:
        """
        获取实体的时间线（所有相关关系，按时间排序）

        Returns:
            该实体参与的所有关系，按时间排序
        """
        timeline = []

        # 作为主体的关系
        for _, obj, data in self._graph.out_edges(entity_name, data=True):
            rel = TemporalRelation(
                subject=entity_name,
                relation=data.get("relation", ""),
                object=obj,
                timestamp=data.get("timestamp", ""),
                chapter_info=data.get("chapter_info", ""),
                description=data.get("description", ""),
            )
            timeline.append(rel)

        # 作为客体的关系
        for subj, _, data in self._graph.in_edges(entity_name, data=True):
            rel = TemporalRelation(
                subject=subj,
                relation=data.get("relation", ""),
                object=entity_name,
                timestamp=data.get("timestamp", ""),
                chapter_info=data.get("chapter_info", ""),
                description=data.get("description", ""),
            )
            timeline.append(rel)

        timeline.sort(key=lambda r: r.timestamp)
        return timeline

    def get_relation_history(
        self,
        subject: str,
        object: str,
    ) -> list[TemporalRelation]:
        """
        获取两个实体之间关系的演变历史

        这就是 Temporal Graph RAG 的核心价值：
        普通向量检索无法区分"第3章是敌人"和"第20章成为盟友"，
        时序图谱可以按时间追踪关系变化。
        """
        history = []

        if self._graph.has_edge(subject, object):
            # NetworkX MultiDiGraph 会有多条边
            edge_data = self._graph.get_edge_data(subject, object)
            if edge_data:
                for key, data in edge_data.items():
                    if isinstance(data, dict) and "relation" in data:
                        history.append(
                            TemporalRelation(
                                subject=subject,
                                relation=data["relation"],
                                object=object,
                                timestamp=data.get("timestamp", ""),
                                chapter_info=data.get("chapter_info", ""),
                                description=data.get("description", ""),
                            )
                        )

        history.sort(key=lambda r: r.timestamp)
        return history

    def query_temporal(
        self,
        entity_name: str,
        timestamp: str,
        relation_type: Optional[str] = None,
    ) -> list[TemporalRelation]:
        """
        时序查询：某实体在某时间点的关系

        Args:
            entity_name: 实体名称
            timestamp: 查询时间点
            relation_type: 过滤关系类型
        """
        timeline = self.get_entity_timeline(entity_name)
        results = []
        for rel in timeline:
            if rel.timestamp > timestamp:
                continue
            if relation_type and rel.relation != relation_type:
                continue
            results.append(rel)
        return results

    # ========== 增量更新 ==========

    def update_from_chapter(
        self,
        volume: int,
        chapter: int,
        entities: list[dict],
        relations: list[dict],
        chapter_summary: str = "",
    ) -> None:
        """
        从新章节增量更新图谱

        Args:
            volume: 卷号
            chapter: 章号
            entities: [{"name": "...", "type": "...", "attributes": {...}}]
            relations: [{"subject": "...", "relation": "...", "object": "...", "description": "..."}]
            chapter_summary: 章节摘要
        """
        timestamp = f"v{volume}_c{chapter:03d}"

        # 更新实体
        for ent in entities:
            self.add_entity(
                name=ent["name"],
                entity_type=ent.get("type", "unknown"),
                attributes=ent.get("attributes", {}),
                timestamp=timestamp,
            )

        # 更新关系
        for rel in relations:
            self.add_relation_simple(
                subject=rel["subject"],
                relation=rel["relation"],
                object=rel["object"],
                volume=volume,
                chapter=chapter,
                description=rel.get("description", ""),
            )

        # 更新时间节点
        time_key = self.add_time_node(
            level="章",
            index=chapter,
            label=f"第{volume}卷第{chapter}章",
            summary=chapter_summary,
            parent_key=f"卷_{volume:03d}",
        )

        logger.info(
            f"图谱增量更新: 卷{volume}第{chapter}章，"
            f"新增 {len(entities)} 实体，{len(relations)} 关系"
        )

    # ========== 统计与导出 ==========

    def get_stats(self) -> dict:
        """获取图谱统计"""
        return {
            "total_entities": len(self._entities),
            "total_relations": self._graph.number_of_edges(),
            "entity_types": dict(
                defaultdict(
                    int,
                    {
                        info.get("type", "unknown"): 1
                        for info in self._entities.values()
                    },
                )
            ),
            "timestamps": len(self._relations_by_time),
        }

    def export_graph_data(self) -> dict:
        """导出图谱数据（用于持久化）"""
        return {
            "entities": self._entities,
            "relations": [
                rel.to_dict()
                for rels in self._relations_by_time.values()
                for rel in rels
            ],
            "time_nodes": {k: v.to_dict() for k, v in self._time_nodes.items()},
        }

    def save(self) -> None:
        """持久化"""
        os.makedirs(self.store_path, exist_ok=True)

        data = self.export_graph_data()
        with open(os.path.join(self.store_path, "graph_data.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"时序图谱已保存至 {self.store_path}")

    def load(self) -> None:
        """加载持久化数据"""
        filepath = os.path.join(self.store_path, "graph_data.json")
        if not os.path.exists(filepath):
            logger.info("无已有图谱数据，从空图谱开始")
            return

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 恢复实体
        for name, info in data.get("entities", {}).items():
            self._entities[name] = info
            self._graph.add_node(name, **info)

        # 恢复关系
        for rel_data in data.get("relations", []):
            rel = TemporalRelation.from_dict(rel_data)
            self.add_relation(rel)

        # 恢复时间节点
        for key, node_data in data.get("time_nodes", {}).items():
            node = TimeNode(**node_data)
            self._time_nodes[key] = node
            self._time_tree.add_node(key, **node_data)

        logger.info(
            f"时序图谱已加载: {len(self._entities)} 实体, "
            f"{self._graph.number_of_edges()} 关系"
        )

    def __repr__(self) -> str:
        stats = self.get_stats()
        return (
            f"TemporalKnowledgeGraph("
            f"entities={stats['total_entities']}, "
            f"relations={stats['total_relations']})"
        )
