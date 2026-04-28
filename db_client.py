"""
DBClient — Clean wrapper around LangChain Chroma vector store.

Provides simple, readable methods for all vector DB operations.
No protected/private members of the vector store are accessed.

Usage:
    # Option 1: Build from config
    client = DBClient.from_config(
        host="127.0.0.1",
        port=5000,
        collection_name="mfe_code",
        embeddings=HuggingFaceEmbeddings(model_name="..."),
    )

    # Option 2: Pass pre-built objects
    client = DBClient(
        vectorstore=my_chroma_instance,
        http_client=my_http_client,
        collection_name="mfe_code",
    )
"""

from __future__ import annotations

from typing import Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings


class DBClient:
    """
    A simple database client that wraps a LangChain Chroma vector store.

    All vector store access goes through public LangChain methods.
    The ``http_client`` is used only for operations that LangChain does
    not expose publicly (e.g. collection count, heartbeat).
    """

    def __init__(
        self,
        vectorstore: Chroma,
        http_client: chromadb.ClientAPI,
        collection_name: str,
    ) -> None:
        self.vectorstore = vectorstore
        self.http_client = http_client
        self.collection_name = collection_name

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        host: str,
        port: int,
        collection_name: str,
        embeddings: Embeddings,
    ) -> DBClient:
        """
        Create a DBClient from connection parameters.

        Args:
            host: ChromaDB server host (e.g. "127.0.0.1").
            port: ChromaDB server port (e.g. 5000).
            collection_name: Name of the ChromaDB collection.
            embeddings: A LangChain Embeddings instance.

        Returns:
            A fully initialised DBClient.
        """
        http_client = chromadb.HttpClient(host=host, port=port)
        vectorstore = Chroma(
            client=http_client,
            collection_name=collection_name,
            embedding_function=embeddings,
        )
        return cls(
            vectorstore=vectorstore,
            http_client=http_client,
            collection_name=collection_name,
        )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def heartbeat(self) -> int:
        """Ping the ChromaDB server. Returns a nanosecond timestamp."""
        return self.http_client.heartbeat()

    # ------------------------------------------------------------------
    # Count
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the total number of documents in the collection."""
        collection = self.http_client.get_collection(self.collection_name)
        return collection.count()

    # ------------------------------------------------------------------
    # Insert
    # ------------------------------------------------------------------

    def insert(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """
        Insert texts (with optional metadata and IDs) into the vector store.
        LangChain embeds the texts automatically.

        Args:
            texts: The text chunks to store.
            metadatas: One metadata dict per text (same length as texts).
            ids: Optional explicit IDs (auto-generated if omitted).

        Returns:
            The list of IDs that were inserted.
        """
        return self.vectorstore.add_texts(
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def get_all(
        self,
        include: Optional[list[str]] = None,
    ) -> dict:
        """
        Retrieve every document in the collection.

        Args:
            include: Which fields to return.
                     Options: "metadatas", "documents", "embeddings".
                     Defaults to ["metadatas", "documents"] when None.

        Returns:
            Dict with keys: "ids", "metadatas", "documents", "embeddings".
        """
        if include is None:
            include = ["metadatas", "documents"]
        return self.vectorstore.get(include=include)

    def get_by_ids(
        self,
        ids: list[str],
        include: Optional[list[str]] = None,
    ) -> dict:
        """
        Retrieve specific documents by their IDs.

        Args:
            ids: List of document IDs to fetch.
            include: Which fields to return (see ``get_all``).

        Returns:
            Dict with keys: "ids", "metadatas", "documents", "embeddings".
        """
        if include is None:
            include = ["metadatas", "documents"]
        return self.vectorstore.get(ids=ids, include=include)

    def get_by_filter(
        self,
        where: dict,
        include: Optional[list[str]] = None,
    ) -> dict:
        """
        Retrieve documents matching a metadata filter.

        Example:
            results = client.get_by_filter(
                where={"file_path": "App.js"},
                include=["metadatas", "documents"],
            )

        Args:
            where: A ChromaDB ``where`` filter dict.
            include: Which fields to return (see ``get_all``).

        Returns:
            Dict with keys: "ids", "metadatas", "documents", "embeddings".
        """
        if include is None:
            include = ["metadatas", "documents"]
        return self.vectorstore.get(where=where, include=include)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_by_ids(self, ids: list[str]) -> None:
        """Delete documents by their IDs."""
        self.vectorstore.delete(ids=ids)

    def delete_by_filter(self, where: dict) -> None:
        """
        Delete all documents matching a metadata filter.

        Example:
            client.delete_by_filter(where={"file_path": "old_file.js"})
        """
        self.vectorstore.delete(where=where)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> list:
        """
        Semantic similarity search.

        Args:
            query: Natural-language search query.
            k: Number of results to return.
            filter: Optional metadata filter.

        Returns:
            List of LangChain Document objects.
        """
        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter,
        )

    def search_with_scores(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> list[tuple]:
        """
        Semantic similarity search that also returns distance scores.

        Args:
            query: Natural-language search query.
            k: Number of results to return.
            filter: Optional metadata filter.

        Returns:
            List of (Document, distance) tuples.  Lower distance = closer match.
        """
        return self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter,
        )

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        """
        Update existing documents by deleting and re-inserting them.

        This is the safe approach — it works regardless of LangChain version
        and ensures embeddings are regenerated from the new text.

        Args:
            ids: IDs of the documents to update.
            texts: New text content (same length as ids).
            metadatas: New metadata dicts (same length as ids, optional).
        """
        self.vectorstore.delete(ids=ids)
        self.vectorstore.add_texts(texts=texts, metadatas=metadatas, ids=ids)

