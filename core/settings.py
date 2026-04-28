"""
Centralised configuration loader.

Reads all settings from .env (or environment variables).
Every module imports from here — there is a single source of truth.
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load .env relative to this file's parent (setup-mfe-sme/)
_PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_PACKAGE_DIR, ".env"))


def _env(key: str, default: str) -> str:
    """Read an env var with a fallback default."""
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _env_bool(key: str, default: bool) -> bool:
    return os.getenv(key, str(default)).lower() in ("true", "1", "yes")


# ======================================================================
# Data classes — one per concern
# ======================================================================

@dataclass(frozen=True)
class VectorStoreSettings:
    """Connection settings for the vector database."""
    host: str = field(default_factory=lambda: _env("CHROMA_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("CHROMA_PORT", 5000))
    persist_path: str = field(default_factory=lambda: _env("CHROMA_PERSIST_PATH", "./my_chroma_data"))
    allow_reset: bool = field(default_factory=lambda: _env_bool("CHROMA_ALLOW_RESET", False))

    @property
    def base_url(self) -> str:
        """Construct the full ChromaDB API URL from host and port."""
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class OllamaSettings:
    """Connection settings for the Ollama server."""
    host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("OLLAMA_PORT", 11434))
    models_path: str = field(default_factory=lambda: _env("OLLAMA_MODELS", ""))
    num_parallel: int = field(default_factory=lambda: _env_int("OLLAMA_NUM_PARALLEL", 1))
    max_loaded_models: int = field(default_factory=lambda: _env_int("OLLAMA_MAX_LOADED_MODELS", 1))
    origins: str = field(default_factory=lambda: _env("OLLAMA_ORIGINS", "*"))

    @property
    def base_url(self) -> str:
        """Construct the full Ollama API URL from host and port."""
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class EmbeddingSettings:
    """Settings for the embedding model."""
    provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "huggingface"))
    model_name: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "jinaai/jina-embeddings-v2-base-code"))


@dataclass(frozen=True)
class FeederSettings:
    """Settings for the feeder agent."""
    collection: str = field(default_factory=lambda: _env("FEEDER_COLLECTION", "mfe_code"))
    chunk_size: int = field(default_factory=lambda: _env_int("FEEDER_CHUNK_SIZE", 1000))
    chunk_overlap: int = field(default_factory=lambda: _env_int("FEEDER_CHUNK_OVERLAP", 200))
    batch_size: int = field(default_factory=lambda: _env_int("FEEDER_BATCH_SIZE", 50))


@dataclass(frozen=True)
class LLMSettings:
    """Settings for the chat / language model."""
    provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    model_name: str = field(default_factory=lambda: _env("LLM_MODEL", "llama3.2"))


@dataclass(frozen=True)
class Settings:
    """Top-level settings container. Compose sub-settings here."""
    vectorstore: VectorStoreSettings = field(default_factory=VectorStoreSettings)
    ollama: OllamaSettings = field(default_factory=OllamaSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    feeder: FeederSettings = field(default_factory=FeederSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)

