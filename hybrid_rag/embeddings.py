"""Local embedding models using sentence-transformers via ONNX runtime.

Runs entirely locally — no API keys, GPU, or PyTorch required.
Uses ChromaDB's ONNX-based default embedding function (all-MiniLM-L6-v2)
wrapped in a LangChain-compatible Embeddings interface.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings


class LocalEmbeddings(Embeddings):
    """LangChain-compatible embeddings backed by a local sentence-transformer model.

    Uses ONNX runtime (via ChromaDB's ONNXMiniLM) for fast CPU inference.
    Default model: all-MiniLM-L6-v2 (384 dimensions).

    Falls back to sentence_transformers if available (for GPU acceleration
    or alternative models), otherwise uses the lightweight ONNX runtime path.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._ef = self._load_embedding_function(model_name)

    @staticmethod
    def _load_embedding_function(model_name: str):
        """Load the best available embedding function.

        Priority:
        1. sentence_transformers (if installed) — supports any model, GPU
        2. ChromaDB DefaultEmbeddingFunction — ONNX runtime, CPU only, all-MiniLM-L6-v2
        """
        try:
            from chromadb.utils.embedding_functions import (
                SentenceTransformerEmbeddingFunction,
            )
            return SentenceTransformerEmbeddingFunction(model_name=model_name)
        except (ImportError, ValueError):
            # sentence_transformers not installed — use ONNX default
            from chromadb.utils.embedding_functions import (
                DefaultEmbeddingFunction,
            )
            return DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(v) for v in e] for e in self._ef(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return [float(v) for v in self._ef([text])[0]]
