"""
Vector RAG - FAISS 向量检索

基于语义相似度的检索，从剧情库和外部知识库中召回相关内容。
负责"语义关联"——找到和当前写作场景相关的历史段落和设定。
"""

import logging
from typing import Optional

from langchain_core.documents import Document

from ..knowledge.plot_knowledge import PlotKnowledgeBase
from ..knowledge.external_knowledge import ExternalKnowledgeBase

logger = logging.getLogger(__name__)


class VectorRAG:
    """
    Vector RAG：双库并行语义检索

    同时从剧情内容库和外部知识库检索，合并结果后返回。
    """

    def __init__(
        self,
        plot_kb: PlotKnowledgeBase,
        external_kb: ExternalKnowledgeBase,
        plot_top_k: int = 5,
        external_top_k: int = 3,
    ):
        self.plot_kb = plot_kb
        self.external_kb = external_kb
        self.plot_top_k = plot_top_k
        self.external_top_k = external_top_k

    def retrieve(
        self,
        query: str,
        plot_top_k: Optional[int] = None,
        external_top_k: Optional[int] = None,
        volume: Optional[int] = None,
    ) -> dict[str, list[Document]]:
        """
        双库并行检索

        Args:
            query: 查询文本
            plot_top_k: 剧情库返回数量
            external_top_k: 外部知识库返回数量
            volume: 限定卷号

        Returns:
            {
                "plot": [Document, ...],      # 相关剧情段落
                "external": [Document, ...],   # 相关外部知识
            }
        """
        p_k = plot_top_k or self.plot_top_k
        e_k = external_top_k or self.external_top_k

        # 剧情库检索
        try:
            plot_results = self.plot_kb.search(query, top_k=p_k, volume=volume)
        except Exception as e:
            logger.error(f"剧情库检索失败: {e}")
            plot_results = []

        # 外部知识库检索
        try:
            external_results = self.external_kb.search(query, top_k=e_k)
        except Exception as e:
            logger.error(f"外部知识库检索失败: {e}")
            external_results = []

        return {
            "plot": plot_results,
            "external": external_results,
        }

    def retrieve_for_writing(
        self,
        chapter_outline: str,
        recent_summary: str = "",
        volume: Optional[int] = None,
    ) -> str:
        """
        为写作场景构建检索上下文

        Args:
            chapter_outline: 当前章节的大纲/要点
            recent_summary: 最近几章的摘要
            volume: 当前卷号

        Returns:
            格式化的检索上下文文本，可直接拼入 prompt
        """
        # 构建查询：结合章节大纲和近期摘要
        query_parts = [chapter_outline]
        if recent_summary:
            query_parts.append(recent_summary)
        query = " ".join(query_parts)

        results = self.retrieve(query, volume=volume)

        context_parts = []

        # 剧情库结果
        if results["plot"]:
            context_parts.append("【相关历史剧情】")
            for i, doc in enumerate(results["plot"], 1):
                meta = doc.metadata
                source = (
                    f"卷{meta.get('volume', '?')}第{meta.get('chapter', '?')}章"
                    if "volume" in meta
                    else meta.get("source", "未知")
                )
                context_parts.append(f"  [{i}] ({source}) {doc.page_content}")

        # 外部知识库结果
        if results["external"]:
            context_parts.append("\n【相关设定参考】")
            for i, doc in enumerate(results["external"], 1):
                source = doc.metadata.get("source", "未知")
                context_parts.append(f"  [{i}] ({source}) {doc.page_content}")

        return "\n".join(context_parts)

    def initialize(self) -> None:
        """初始化所有知识库"""
        self.plot_kb.initialize()
        self.external_kb.initialize()
        logger.info("Vector RAG 初始化完成")
