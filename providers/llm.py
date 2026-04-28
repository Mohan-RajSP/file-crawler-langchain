"""
LLM provider implementations.

Each class wraps a different chat model backend behind the
LLMProvider interface.  To add a new backend, create a new
class here — no existing code changes needed.

Same registry + factory pattern as embeddings.py.
"""

from typing import Optional

from core.interfaces import LLMProvider
from core.settings import LLMSettings, OllamaSettings


# ======================================================================
# Provider registry — maps .env names to classes
# ======================================================================

PROVIDER_REGISTRY: dict[str, type["LLMProvider"]] = {}


def _register(name: str):
    """Decorator that registers a provider class under a short name."""
    def wrapper(cls):
        PROVIDER_REGISTRY[name] = cls
        return cls
    return wrapper


# ======================================================================
# Factory function — the only thing prompt-chain.py needs to call
# ======================================================================

def create_llm_provider(
    settings: LLMSettings,
    ollama_settings: Optional[OllamaSettings] = None,
) -> LLMProvider:
    """
    Create the correct LLM provider based on settings.

    Reads ``settings.provider`` (e.g. "ollama", "openai")
    and returns the matching provider instance.
    """
    name = settings.provider.lower()
    if name not in PROVIDER_REGISTRY:
        available = ", ".join(sorted(PROVIDER_REGISTRY.keys()))
        raise ValueError(
            f"Unknown LLM provider '{name}'. "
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

@_register("ollama")
class OllamaLLMProvider(LLMProvider):
    """
    Local chat model via Ollama server.

    Requires Ollama installed and running with the model pulled.
    Example:  ollama pull llama3.2

    Good models:
        - llama3.2        (3B, fast, good general)
        - mistral         (7B, strong reasoning)
        - codellama       (7B, code-specific)
        - deepseek-coder  (6.7B, code generation)
    """

    def __init__(
        self,
        model_name: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url

    def get_llm(self):
        from langchain_ollama import ChatOllama
        return ChatOllama(model=self.model_name, base_url=self.base_url)


@_register("openai")
class OpenAILLMProvider(LLMProvider):
    """
    Cloud chat model via OpenAI API.

    Requires OPENAI_API_KEY in environment.
    """

    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        self.model_name = model_name

    def get_llm(self):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=self.model_name)

