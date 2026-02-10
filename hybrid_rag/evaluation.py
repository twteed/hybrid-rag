"""Custom RAG evaluation metrics.

Implements retrieval quality and answer quality metrics without
requiring external evaluation frameworks like RAGAS.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from langchain_core.documents import Document

from hybrid_rag.embeddings import LocalEmbeddings
from hybrid_rag.retrievers.sql_retriever import validate_sql


@dataclass
class EvaluationResult:
    """Results from evaluating a single RAG query."""

    question: str
    answer: str
    metrics: dict[str, float] = field(default_factory=dict)
    details: dict[str, str] = field(default_factory=dict)

    @property
    def overall_score(self) -> float:
        if not self.metrics:
            return 0.0
        return sum(self.metrics.values()) / len(self.metrics)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class RAGEvaluator:
    """Evaluates RAG pipeline quality using custom metrics.

    Metrics:
    - context_relevance: Avg cosine similarity between query and retrieved docs
    - answer_groundedness: Fraction of answer sentences with supporting context
    - sql_validity: Whether generated SQL passes validation (for SQL routes)
    - retrieval_coverage: Whether retrieved docs cover the question's key terms
    """

    def __init__(self, embeddings: LocalEmbeddings | None = None):
        self._embeddings = embeddings or LocalEmbeddings()

    def evaluate(
        self,
        question: str,
        answer: str,
        retrieved_docs: list[Document],
        sql_query: str | None = None,
    ) -> EvaluationResult:
        result = EvaluationResult(question=question, answer=answer)

        # 1. Context relevance
        result.metrics["context_relevance"] = self._context_relevance(
            question, retrieved_docs
        )

        # 2. Answer groundedness
        groundedness = self._answer_groundedness(answer, retrieved_docs)
        result.metrics["answer_groundedness"] = groundedness

        # 3. SQL validity (if applicable)
        if sql_query is not None:
            is_valid, error = validate_sql(sql_query)
            result.metrics["sql_validity"] = 1.0 if is_valid else 0.0
            if error:
                result.details["sql_error"] = error

        # 4. Retrieval coverage
        result.metrics["retrieval_coverage"] = self._retrieval_coverage(
            question, retrieved_docs
        )

        return result

    def _context_relevance(
        self, question: str, docs: list[Document]
    ) -> float:
        """Average cosine similarity between question and each retrieved doc."""
        if not docs:
            return 0.0

        q_emb = self._embeddings.embed_query(question)
        doc_texts = [d.page_content for d in docs]
        doc_embs = self._embeddings.embed_documents(doc_texts)

        similarities = [_cosine_similarity(q_emb, d_emb) for d_emb in doc_embs]
        return sum(similarities) / len(similarities)

    def _answer_groundedness(
        self, answer: str, docs: list[Document]
    ) -> float:
        """Estimate what fraction of answer sentences are grounded in context.

        Uses embedding similarity: a sentence is "grounded" if its max
        similarity to any retrieved doc exceeds 0.3.
        """
        sentences = [s.strip() for s in re.split(r"[.!?\n]", answer) if len(s.strip()) > 10]
        if not sentences:
            return 1.0  # trivially grounded

        if not docs:
            return 0.0

        doc_texts = [d.page_content for d in docs]
        doc_embs = self._embeddings.embed_documents(doc_texts)

        grounded_count = 0
        for sentence in sentences:
            s_emb = self._embeddings.embed_query(sentence)
            max_sim = max(_cosine_similarity(s_emb, d_emb) for d_emb in doc_embs)
            if max_sim > 0.3:
                grounded_count += 1

        return grounded_count / len(sentences)

    def _retrieval_coverage(
        self, question: str, docs: list[Document]
    ) -> float:
        """Check if retrieved docs cover the question's key terms.

        Extracts content words from the question and checks what fraction
        appear in the retrieved documents.
        """
        stop_words = {
            "a", "an", "the", "is", "are", "was", "were", "what", "which",
            "who", "how", "many", "much", "do", "does", "did", "can", "could",
            "in", "on", "at", "to", "for", "of", "and", "or", "not", "with",
            "by", "from", "as", "it", "its", "this", "that", "be", "have",
            "has", "had", "our", "we", "they", "their", "my", "me", "i",
        }
        words = set(re.findall(r"\b[a-z]+\b", question.lower())) - stop_words
        if not words:
            return 1.0

        combined_text = " ".join(d.page_content.lower() for d in docs)
        found = sum(1 for w in words if w in combined_text)
        return found / len(words)
