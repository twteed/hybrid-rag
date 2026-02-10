"""LLM factory — builds the right chat model based on configuration."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from hybrid_rag.config import LLMProvider, Settings, get_settings


def build_llm(settings: Settings | None = None) -> BaseChatModel:
    """Construct a LangChain chat model from settings.

    Supports:
    - Anthropic Claude (cloud, requires ANTHROPIC_API_KEY)
    - Ollama (local, requires running Ollama server)
    """
    settings = settings or get_settings()

    if settings.llm_provider == LLMProvider.OLLAMA:
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise ImportError(
                "langchain-ollama is required for Ollama support. "
                "Install with: pip install 'hybrid-rag[ollama]'"
            )
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
        )

    # Default: Anthropic
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=settings.anthropic_model,
        max_tokens=1024,
    )
