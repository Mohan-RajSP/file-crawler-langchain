"""
Embedding provider implementations.

Each class wraps a different embedding backend behind the
EmbeddingProvider interface.  To add a new backend, create a new
class here — no existing code changes needed.
"""

from core.interfaces import EmbeddingProvider
from core.settings import EmbeddingSettings, OllamaSettings
from typing import Optional


# ======================================================================
# Provider registry — maps .env names to classes
# ======================================================================

PROVIDER_REGISTRY: dict[str, type["EmbeddingProvider"]] = {}


def _register(name: str):
    """Decorator that registers a provider class under a short name."""
    def wrapper(cls):
        PROVIDER_REGISTRY[name] = cls
        return cls
    return wrapper


# ======================================================================
# Factory function — the only thing prompt-chain.py needs to call
# ======================================================================

def create_embedding_provider(
    settings: EmbeddingSettings,
    ollama_settings: Optional[OllamaSettings] = None,
) -> EmbeddingProvider:
    """
    Create the correct embedding provider based on settings.

    Reads ``settings.provider`` (e.g. "huggingface", "ollama", "openai")
    and returns the matching provider instance.

    For Ollama, the base URL is constructed from ``ollama_settings.base_url``
    (derived from OLLAMA_HOST + OLLAMA_PORT) — no hardcoded URL needed.
    """
    name = settings.provider.lower()
    if name not in PROVIDER_REGISTRY:
        available = ", ".join(sorted(PROVIDER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown embedding provider '{name}'. "
            f"Available: {available}"
        )
    cls = PROVIDER_REGISTRY[name]

    if name == "ollama":
        base_url = ollama_settings.base_url if ollama_settings else "http://localhost:11434"
        return cls(model_name=settings.model_name, base_url=base_url)
    return cls(model_name=settings.model_name)


# ======================================================================
# Concrete providers
# ======================================================================

@_register("huggingface")
class HuggingFaceEmbeddingProvider(EmbeddingProvider):
    """
    Local embedding via sentence-transformers / HuggingFace.

    The model runs entirely on the local machine — no API key needed.
    Model is downloaded on first run and cached locally.

    Good models for code:
        - jinaai/jina-embeddings-v2-base-code   (768d, 8192 tokens, best for code)
        - all-MiniLM-L6-v2                      (384d, 256 tokens, fast & light)
        - nomic-ai/nomic-embed-text-v1.5         (768d, 8192 tokens, good hybrid)
        - BAAI/bge-base-en-v1.5                  (768d, 512 tokens, strong general)
    """

    def __init__(self, model_name: str = "jinaai/jina-embeddings-v2-base-code") -> None:
        self.model_name = model_name

    def get_embeddings(self):
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=self.model_name)


@_register("ollama")
class OllamaEmbeddingProvider(EmbeddingProvider):
    """
    Local embedding via Ollama server.

    Requires Ollama installed and running.
    Install:  https://ollama.com/download
    Pull a model:  ollama pull nomic-embed-text

    Good models:
        - nomic-embed-text        (768d, best general embedding model in Ollama)
        - mxbai-embed-large       (1024d, high quality, larger)
        - all-minilm              (384d, fast & light)
        - snowflake-arctic-embed  (1024d, strong retrieval)
    """

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url

    def get_embeddings(self):
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(model=self.model_name, base_url=self.base_url)


@_register("openai")
class OpenAIEmbeddingProvider(EmbeddingProvider):
    """
    Cloud embedding via OpenAI API.

    Requires OPENAI_API_KEY in environment.
    Install: pip install langchain-openai
    """

    def __init__(self, model_name: str = "text-embedding-3-small") -> None:
        self.model_name = model_name

    def get_embeddings(self):
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=self.model_name)


