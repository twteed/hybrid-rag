"""Tests for the vector store module."""

import pytest

from hybrid_rag.vector_store import VectorStore


@pytest.fixture
def vs():
    return VectorStore()


def test_documents_seeded(vs):
    ids = vs.list_documents()
    assert len(ids) == 12


def test_search_returns_results(vs):
    results = vs.search("remote work policy")
    assert len(results) > 0
    assert results[0]["id"] == "policy-remote-work"


def test_search_product(vs):
    results = vs.search("firewall security features")
    ids = [r["id"] for r in results]
    assert "product-securenet" in ids


def test_search_respects_n_results(vs):
    results = vs.search("company", n_results=2)
    assert len(results) == 2


def test_search_result_has_expected_fields(vs):
    results = vs.search("PTO vacation days")
    doc = results[0]
    assert "id" in doc
    assert "text" in doc
    assert "metadata" in doc
    assert "distance" in doc
