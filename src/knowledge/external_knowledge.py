"""
外部知识库

存储玄幻修仙的世界观设定、修仙体系、门派规矩等外部参考。
写作时提供"该怎么写"的依据。
"""

import json
import logging
import os
from typing import Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class ExternalKnowledgeBase:
    """外部知识库：修仙设定、文化背景等"""

    def __init__(self, config: dict, embeddings: Embeddings = None):
        self.config = config
        self.chunk_size = config.get("chunk_size", 800)
        self.chunk_overlap = config.get("chunk_overlap", 100)
        self.store_path = config.get("vector_store_path", "./data/vector_stores/external")
        self.data_path = config.get("data_path", "./data/external_kb")
        self.top_k = config.get("top_k", 3)

        self._embeddings = embeddings
        self._vectorstore: Optional[FAISS] = None

        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "],
            length_function=len,
        )

    def _get_embeddings(self) -> Embeddings:
        if self._embeddings is None:
            from ..utils.embedding_factory import create_embeddings
            embedding_config = {"type": "huggingface", "huggingface": {"model_name": "BAAI/bge-small-zh-v1.1"}}
            self._embeddings = create_embeddings(embedding_config)
        return self._embeddings

    def initialize(self) -> None:
        """初始化或加载向量库"""
        embeddings = self._get_embeddings()

        if os.path.exists(self.store_path) and os.listdir(self.store_path):
            self._vectorstore = FAISS.load_local(
                self.store_path, embeddings, allow_dangerous_deserialization=True
            )
            logger.info(f"加载外部知识库: {self.store_path}")
        else:
            # 从源文件构建
            self._build_from_source()

    def _build_from_source(self) -> None:
        """从 data/external_kb/ 目录下的文本文件构建向量库"""
        embeddings = self._get_embeddings()

        if not os.path.exists(self.data_path):
            logger.warning(f"外部知识源目录不存在: {self.data_path}，创建空库")
            # 用 dummy 文档初始化 FAISS（需要确定 embedding 维度），然后删除它
            dummy_doc = Document(page_content="初始化", metadata={"type": "init"})
            self._vectorstore = FAISS.from_documents([dummy_doc], embeddings)
            # 删除 dummy 文档 - FAISS 自动生成 ID，从 index_to_docstore_id 获取
            dummy_ids = list(self._vectorstore.index_to_docstore_id.values())
            self._vectorstore.delete(dummy_ids)
            return

        all_docs = []
        for filename in os.listdir(self.data_path):
            if not filename.endswith((".md", ".txt")):
                continue

            filepath = os.path.join(self.data_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            chunks = self._text_splitter.split_text(content)
            for i, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "type": "external",
                        "source": filename,
                        "chunk_index": i,
                    },
                )
                all_docs.append(doc)

        if all_docs:
            self._vectorstore = FAISS.from_documents(all_docs, embeddings)
            logger.info(
                f"从 {len(os.listdir(self.data_path))} 个文件构建外部知识库，"
                f"共 {len(all_docs)} 个分块"
            )
            self.save()
        else:
            dummy = Document(page_content="初始化", metadata={"type": "init"})
            self._vectorstore = FAISS.from_documents([dummy], embeddings)
            self._vectorstore.delete(["init"])

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> list[Document]:
        """检索外部知识"""
        if self._vectorstore is None:
            self.initialize()

        k = top_k or self.top_k
        return self._vectorstore.similarity_search(query, k=k)

    def add_document(
        self,
        content: str,
        source: str,
        doc_type: str = "external",
    ) -> None:
        """手动添加外部知识文档"""
        if self._vectorstore is None:
            self.initialize()

        chunks = self._text_splitter.split_text(content)
        docs = [
            Document(
                page_content=chunk,
                metadata={
                    "type": doc_type,
                    "source": source,
                    "chunk_index": i,
                },
            )
            for i, chunk in enumerate(chunks)
        ]
        self._vectorstore.add_documents(docs)
        logger.info(f"外部知识库添加: {source}, {len(docs)} 个分块")

    def save(self) -> None:
        if self._vectorstore is None:
            return
        os.makedirs(self.store_path, exist_ok=True)
        self._vectorstore.save_local(self.store_path)
        logger.info(f"外部知识库已保存至 {self.store_path}")
