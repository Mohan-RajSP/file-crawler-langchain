"""
Abstract interfaces for the SME agent system.

These define the contracts that providers must implement.
High-level modules (agents, feeder) depend on these abstractions —
never on concrete implementations.  (SOLID: Dependency Inversion)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


# ======================================================================
# Vector Store Interface  (Interface Segregation — focused contract)
# ======================================================================

class VectorStoreClient(ABC):
    """
    Abstract interface for any vector database.

    Implement this to swap between ChromaDB, Pinecone, Weaviate,
    Qdrant, Milvus, FAISS, or any other store.
    """

    # -- Health -----------------------------------------------------------

    @abstractmethod
    def heartbeat(self) -> bool:
        """Return True if the vector store is reachable."""

    # -- Count ------------------------------------------------------------

    @abstractmethod
    def count(self) -> int:
        """Return the total number of documents in the collection."""

    # -- Insert -----------------------------------------------------------

    @abstractmethod
    def insert(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        ids: Optional[list[str]] = None,
    ) -> list[str]:
        """Insert texts and return the list of stored IDs."""

    # -- Retrieve ---------------------------------------------------------

    @abstractmethod
    def get_all(self, include: Optional[list[str]] = None) -> dict:
        """Retrieve every document.  Returns dict with 'ids', 'metadatas', 'documents'."""

    @abstractmethod
    def get_by_ids(self, ids: list[str], include: Optional[list[str]] = None) -> dict:
        """Retrieve documents by ID list."""

    @abstractmethod
    def get_by_filter(self, where: dict, include: Optional[list[str]] = None) -> dict:
        """Retrieve documents matching a metadata filter."""

    # -- Delete -----------------------------------------------------------

    @abstractmethod
    def delete_by_ids(self, ids: list[str]) -> None:
        """Delete documents by their IDs."""

    @abstractmethod
    def delete_by_filter(self, where: dict) -> None:
        """Delete all documents matching a metadata filter."""

    # -- Reset ------------------------------------------------------------

    @abstractmethod
    def reset_collection(self) -> None:
        """Delete the entire collection and recreate it empty."""

    # -- Search -----------------------------------------------------------

    @abstractmethod
    def search(self, query: str, k: int = 4, filter: Optional[dict] = None) -> list:
        """Semantic similarity search.  Returns list of Document-like objects."""

    @abstractmethod
    def search_with_scores(self, query: str, k: int = 4, filter: Optional[dict] = None) -> list[tuple]:
        """Similarity search returning (document, score) tuples."""

    # -- Update -----------------------------------------------------------

    @abstractmethod
    def update(
        self,
        ids: list[str],
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        """Update existing documents (re-embed new text)."""


# ======================================================================
# Embedding Provider Interface
# ======================================================================

class EmbeddingProvider(ABC):
    """
    Abstract interface for an embedding model.

    Implement this to swap between HuggingFace, OpenAI, Cohere,
    Ollama, or any other embedding provider.
    """

    @abstractmethod
    def get_embeddings(self):
        """
        Return a LangChain-compatible Embeddings instance.

        The returned object must implement ``embed_documents()``
        and ``embed_query()``.
        """


# ======================================================================
# LLM Provider Interface
# ======================================================================

class LLMProvider(ABC):
    """
    Abstract interface for a chat / language model.

    Implement this to swap between Ollama, OpenAI, Anthropic,
    or any other LLM provider.
    """

    @abstractmethod
    def get_llm(self):
        """
        Return a LangChain-compatible BaseChatModel instance.

        The returned object must implement ``invoke()``
        accepting a list of messages.
        """


# ======================================================================
# Text Processor Interface
# ======================================================================

class TextProcessor(ABC):
    """
    Abstract interface for splitting text into chunks.

    Implement this to swap between different chunking strategies
    (recursive, token-based, code-aware, semantic, etc.).
    """

    @abstractmethod
    def split(self, text: str) -> list[str]:
        """Split a single text string into chunks."""

