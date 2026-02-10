"""Tests for the vector store module."""

import pytest
from langchain_core.documents import Document

from hybrid_rag.config import Settings
from hybrid_rag.vector_store import VectorStore


@pytest.fixture
def vs():
    return VectorStore()


def test_documents_chunked_and_stored(vs):
    assert vs.chunk_count > 12


def test_search_returns_langchain_documents(vs):
    results = vs.search("remote work policy")
    assert len(results) > 0
    assert isinstance(results[0], Document)


def test_search_returns_relevant_results(vs):
    results = vs.search("remote work policy")
    source_ids = [r.metadata.get("source_id") for r in results]
    assert "policy-remote-work" in source_ids


def test_search_product(vs):
    results = vs.search("firewall security features")
    source_ids = [r.metadata.get("source_id") for r in results]
    assert "product-securenet" in source_ids


def test_search_respects_n_results(vs):
    results = vs.search("company", n_results=2)
    assert len(results) == 2


def test_search_metadata_preserved(vs):
    results = vs.search("PTO vacation days")
    doc = results[0]
    assert "source_id" in doc.metadata
    assert "chunk_index" in doc.metadata
    assert "total_chunks" in doc.metadata
    assert "category" in doc.metadata


def test_search_includes_relevance_score(vs):
    results = vs.search("benefits health insurance")
    doc = results[0]
    assert "relevance_score" in doc.metadata
    assert 0 <= doc.metadata["relevance_score"] <= 1


def test_embeddings_property(vs):
    from hybrid_rag.embeddings import LocalEmbeddings
    assert isinstance(vs.embeddings, LocalEmbeddings)
