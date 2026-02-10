"""Custom vector retriever with relevance scoring and re-ranking.

Subclasses LangChain's BaseRetriever to add re-ranking based on
embedding similarity and metadata-based filtering.
"""

from __future__ import annotations

import math
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from hybrid_rag.vector_store import VectorStore


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorRetriever(BaseRetriever):
    """Custom retriever with re-ranking via embedding similarity.

    Fetches more candidates than needed (top_k * oversample_factor),
    re-ranks by cosine similarity to the query embedding, and returns
    only the top_k results. This improves retrieval quality over a
    single-pass nearest-neighbor search.
    """

    model_config = {"arbitrary_types_allowed": True}

    vector_store: Any  # VectorStore instance
    top_k: int = 3
    oversample_factor: int = 2

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        # Oversample: fetch more candidates than we need
        n_candidates = self.top_k * self.oversample_factor
        candidates = self.vector_store.search(query, n_results=n_candidates)

        if not candidates:
            return []

        # Re-rank by cosine similarity using our embedding model
        query_embedding = self.vector_store.embeddings.embed_query(query)
        doc_embeddings = self.vector_store.embeddings.embed_documents(
            [doc.page_content for doc in candidates]
        )

        scored: list[tuple[float, Document]] = []
        for doc, doc_emb in zip(candidates, doc_embeddings):
            sim = _cosine_similarity(query_embedding, doc_emb)
            doc.metadata["rerank_score"] = round(sim, 4)
            doc.metadata["source"] = "vector"
            scored.append((sim, doc))

        # Sort by re-rank score descending and take top_k
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[: self.top_k]]
