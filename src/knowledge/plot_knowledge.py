"""
剧情内容库

存储已生成的小说文本，按章节分块后做 embedding。
写作时检索相关历史段落，保持剧情连贯。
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


class PlotKnowledgeBase:
    """剧情内容库：存储和检索已写小说内容"""

    def __init__(self, config: dict, embeddings: Embeddings = None):
        self.config = config
        self.chunk_size = config.get("chunk_size", 500)
        self.chunk_overlap = config.get("chunk_overlap", 50)
        self.store_path = config.get("vector_store_path", "./data/vector_stores/plot")
        self.top_k = config.get("top_k", 5)

        self._embeddings = embeddings
        self._vectorstore: Optional[FAISS] = None
        self._chapters: dict[str, str] = {}  # chapter_key -> full_text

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
            logger.info(f"加载剧情向量库: {self.store_path}")
        else:
            # 用 dummy 文档初始化 FAISS（需要确定 embedding 维度），然后删除它
            dummy_doc = Document(page_content="初始化", metadata={"type": "init"})
            self._vectorstore = FAISS.from_documents([dummy_doc], embeddings)
            # 删除 dummy 文档 - FAISS 自动生成 ID，从 index_to_docstore_id 获取
            dummy_ids = list(self._vectorstore.index_to_docstore_id.values())
            self._vectorstore.delete(dummy_ids)
            logger.info("创建新的剧情向量库")

        # 加载章节全文索引
        index_path = os.path.join(self.store_path, "chapter_index.json")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                self._chapters = json.load(f)

    def add_chapter(
        self,
        volume: int,
        chapter: int,
        title: str,
        content: str,
    ) -> None:
        """
        添加一章内容到剧情库

        将整章文本分块后做 embedding 存入 FAISS。
        """
        if self._vectorstore is None:
            self.initialize()

        chapter_key = f"v{volume}_c{chapter:03d}"
        self._chapters[chapter_key] = content

        # 分块
        chunks = self._text_splitter.split_text(content)
        docs = []
        for i, chunk in enumerate(chunks):
            doc = Document(
                page_content=chunk,
                metadata={
                    "type": "plot",
                    "volume": volume,
                    "chapter": chapter,
                    "title": title,
                    "chunk_index": i,
                    "chapter_key": chapter_key,
                },
            )
            docs.append(doc)

        self._vectorstore.add_documents(docs)
        logger.info(
            f"剧情库添加: 卷{volume}第{chapter}章「{title}」，"
            f"分块 {len(chunks)} 段"
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        volume: Optional[int] = None,
    ) -> list[Document]:
        """
        语义检索相关剧情

        Args:
            query: 查询文本（如"主角第一次遇到师父"）
            top_k: 返回数量
            volume: 限定卷号（可选）
        """
        if self._vectorstore is None:
            self.initialize()

        k = top_k or self.top_k

        if volume is not None:
            results = self._vectorstore.similarity_search(
                query, k=k, filter={"volume": volume}
            )
        else:
            results = self._vectorstore.similarity_search(query, k=k)

        return results

    def get_chapter_text(self, volume: int, chapter: int) -> Optional[str]:
        """获取某章的完整文本"""
        key = f"v{volume}_c{chapter:03d}"
        return self._chapters.get(key)

    def save(self) -> None:
        """持久化"""
        if self._vectorstore is None:
            return

        os.makedirs(self.store_path, exist_ok=True)
        self._vectorstore.save_local(self.store_path)

        index_path = os.path.join(self.store_path, "chapter_index.json")
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(self._chapters, f, ensure_ascii=False, indent=2)

        logger.info(f"剧情库已保存至 {self.store_path}")
