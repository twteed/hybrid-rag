"""Configuration for the hybrid RAG system.

Settings are loaded from environment variables with the RAG_ prefix.
Supports Anthropic (cloud) and Ollama (local) LLM backends.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class LLMProvider(str, Enum):
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"


DATA_DIR = Path(__file__).parent.parent / "data"


@dataclass
class Settings:
    """Central configuration — reads from env vars with RAG_ prefix."""

    # LLM
    llm_provider: LLMProvider = field(
        default_factory=lambda: LLMProvider(os.getenv("RAG_LLM_PROVIDER", "anthropic"))
    )
    anthropic_model: str = field(
        default_factory=lambda: os.getenv("RAG_ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("RAG_OLLAMA_MODEL", "llama3.2")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("RAG_OLLAMA_BASE_URL", "http://localhost:11434")
    )

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )

    # Chunking
    chunk_size: int = field(
        default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "512"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("RAG_CHUNK_OVERLAP", "50"))
    )

    # Database
    db_url: str = field(
        default_factory=lambda: os.getenv(
            "RAG_DB_URL", f"sqlite:///{DATA_DIR / 'company.db'}"
        )
    )

    # Retrieval
    top_k: int = field(
        default_factory=lambda: int(os.getenv("RAG_TOP_K", "3"))
    )
    sql_max_rows: int = field(
        default_factory=lambda: int(os.getenv("RAG_SQL_MAX_ROWS", "100"))
    )

    # Tracing
    enable_tracing: bool = field(
        default_factory=lambda: os.getenv("RAG_ENABLE_TRACING", "true").lower() == "true"
    )
    trace_file: str = field(
        default_factory=lambda: os.getenv(
            "RAG_TRACE_FILE", str(DATA_DIR / "traces.jsonl")
        )
    )


def get_settings() -> Settings:
    return Settings()
