"""
ChromaDB implementation of VectorStoreClient.

This is the only file that imports ``chromadb`` or ``langchain_chroma``.
To switch to a different vector DB, create a new provider file
implementing VectorStoreClient — no existing code changes needed.
"""

from __future__ import annotations

from typing import Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from core.interfaces import VectorStoreClient


class ChromaVectorStore(VectorStoreClient):
    """
    Concrete VectorStoreClient backed by ChromaDB + LangChain.

    All LangChain Chroma access uses public methods only.
    The ``http_client`` is used for operations LangChain does not
    expose publicly (count, heartbeat).
    """

    def __init__(
        self,
        host: str,
        port: int,
        collection_name: str,
        embeddings: Embeddings,
    ) -> None:
        self._http_client = chromadb.HttpClient(host=host, port=port)
        self._collection_name = collection_name
        self._embeddings = embeddings
        self._vectorstore = Chroma(
            client=self._http_client,
            collection_name=collection_name,
            embedding_function=embeddings,
        )

    # -- Health -----------------------------------------------------------

    def heartbeat(self) -> bool:
        try:
            self._http_client.heartbeat()
            return True
        except Exception:
            return False

    # -- Count ------------------------------------------------------------

    def count(self) -> int:
        collection = self._http_client.get_collection(self._collection_name)
        return collection.count()

    # -- Insert -----------------------------------------------------------

    def insert(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        return self._vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    # -- Retrieve ---------------------------------------------------------

    def get_all(self, include: Optional[list[str]] = None) -> dict:
        if include is None:
            include = ["metadatas", "documents"]
        return self._vectorstore.get(include=include)

    def get_by_ids(self, ids: list[str], include: Optional[list[str]] = None) -> dict:
        if include is None:
            include = ["metadatas", "documents"]
        return self._vectorstore.get(ids=ids, include=include)

    def get_by_filter(self, where: dict, include: Optional[list[str]] = None) -> dict:
        if include is None:
            include = ["metadatas", "documents"]
        return self._vectorstore.get(where=where, include=include)

    # -- Delete -----------------------------------------------------------

    def delete_by_ids(self, ids: list[str]) -> None:
        self._vectorstore.delete(ids=ids)

    def delete_by_filter(self, where: dict) -> None:
        self._vectorstore.delete(where=where)

    # -- Reset ------------------------------------------------------------

    def reset_collection(self) -> None:
        self._http_client.delete_collection(self._collection_name)
        self._http_client.get_or_create_collection(self._collection_name)
        # Recreate the LangChain wrapper so it points to the fresh collection
        self._vectorstore = Chroma(
            client=self._http_client,
            collection_name=self._collection_name,
            embedding_function=self._embeddings,
        )

    # -- Search -----------------------------------------------------------

    def search(self, query: str, k: int = 4, filter: Optional[dict] = None) -> list:
        return self._vectorstore.similarity_search(query=query, k=k, filter=filter)

    def search_with_scores(self, query: str, k: int = 4, filter: Optional[dict] = None) -> list[tuple]:
        return self._vectorstore.similarity_search_with_score(query=query, k=k, filter=filter)

    # -- Update -----------------------------------------------------------

    def update(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        self._vectorstore.delete(ids=ids)
        self._vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)

