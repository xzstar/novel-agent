"""
长期记忆 - FAISS 向量库

存储角色设定、世界观规则、重要伏笔等长期稳定信息。
支持语义检索召回。
"""

import json
import logging
import os
from typing import Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class LongTermMemory:
    """长期记忆：基于 FAISS 的向量存储与检索"""

    def __init__(self, config: dict, embeddings: Embeddings = None):
        self.config = config
        self.embedding_model_name = config.get(
            "embedding_model", "BAAI/bge-small-zh-v1.1"
        )
        self.store_path = config.get("vector_store_path", "./data/vector_stores/long_term")
        self.top_k = config.get("top_k", 5)

        self._embeddings = embeddings
        self._vectorstore: Optional[FAISS] = None
        self._metadata: dict[str, dict] = {}  # 额外元数据索引

    def _get_embeddings(self) -> Embeddings:
        """获取 embedding 实例（由外部注入或懒加载）"""
        if self._embeddings is None:
            # 兼容旧逻辑：如果没有注入，使用 HuggingFace
            from ..utils.embedding_factory import create_embeddings
            embedding_config = {"type": "huggingface", "huggingface": {"model_name": self.embedding_model_name}}
            self._embeddings = create_embeddings(embedding_config)
        return self._embeddings

    def initialize(self) -> None:
        """初始化或加载向量库"""
        embeddings = self._get_embeddings()

        if os.path.exists(self.store_path) and os.listdir(self.store_path):
            logger.info(f"加载已有向量库: {self.store_path}")
            self._vectorstore = FAISS.load_local(
                self.store_path, embeddings, allow_dangerous_deserialization=True
            )
        else:
            logger.info("创建新的向量库")
            # 用 dummy 文档初始化 FAISS（需要确定 embedding 维度），然后删除它
            dummy_doc = Document(page_content="初始化占位", metadata={"type": "init"})
            self._vectorstore = FAISS.from_documents([dummy_doc], embeddings)
            # 删除 dummy 文档 - FAISS 自动生成 ID，从 index_to_docstore_id 获取
            dummy_ids = list(self._vectorstore.index_to_docstore_id.values())
            self._vectorstore.delete(dummy_ids)

        # 加载元数据
        meta_path = os.path.join(self.store_path, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

    def add(
        self,
        content: str,
        doc_type: str,
        doc_id: str,
        extra_metadata: Optional[dict] = None,
    ) -> None:
        """
        添加一条长期记忆

        Args:
            content: 记忆内容
            doc_type: 类型 (character/worldbuilding/foreshadowing/rule)
            doc_id: 唯一标识
            extra_metadata: 额外元数据
        """
        if self._vectorstore is None:
            self.initialize()

        metadata = {
            "type": doc_type,
            "id": doc_id,
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        doc = Document(page_content=content, metadata=metadata)
        self._vectorstore.add_documents([doc])

        self._metadata[doc_id] = metadata
        logger.debug(f"长期记忆添加: type={doc_type}, id={doc_id}")

    def add_batch(
        self,
        items: list[dict],
    ) -> None:
        """
        批量添加长期记忆

        Args:
            items: [{"content": "...", "type": "...", "id": "...", "metadata": {}}]
        """
        if self._vectorstore is None:
            self.initialize()

        docs = []
        for item in items:
            metadata = {"type": item["type"], "id": item["id"]}
            metadata.update(item.get("metadata", {}))
            docs.append(
                Document(page_content=item["content"], metadata=metadata)
            )
            self._metadata[item["id"]] = metadata

        self._vectorstore.add_documents(docs)
        logger.info(f"批量添加长期记忆: {len(docs)} 条")

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        doc_type: Optional[str] = None,
    ) -> list[Document]:
        """
        语义检索

        Args:
            query: 查询文本
            top_k: 返回数量（默认使用配置值）
            doc_type: 过滤类型

        Returns:
            相关文档列表
        """
        if self._vectorstore is None:
            self.initialize()

        k = top_k or self.top_k

        if doc_type:
            # 使用 FAISS 的元数据过滤
            results = self._vectorstore.similarity_search(
                query,
                k=k,
                filter={"type": doc_type},
            )
        else:
            results = self._vectorstore.similarity_search(query, k=k)

        return results

    def search_with_scores(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[tuple[Document, float]]:
        """带相似度分数的检索"""
        if self._vectorstore is None:
            self.initialize()

        k = top_k or self.top_k
        return self._vectorstore.similarity_search_with_score(query, k=k)

    def save(self) -> None:
        """持久化向量库"""
        if self._vectorstore is None:
            return

        os.makedirs(self.store_path, exist_ok=True)
        self._vectorstore.save_local(self.store_path)

        meta_path = os.path.join(self.store_path, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"长期记忆已保存至 {self.store_path}")

    def __repr__(self) -> str:
        return f"LongTermMemory(store={self.store_path})"
