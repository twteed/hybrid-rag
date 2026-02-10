"""Tests for the LangGraph pipeline with mocked LLM calls."""

import pytest
from langchain_core.language_models import FakeListChatModel

from hybrid_rag.config import Settings
from hybrid_rag.database import init_db
from hybrid_rag.graph import build_graph
from hybrid_rag.retrievers.sql_retriever import SQLRetriever, validate_sql
from hybrid_rag.retrievers.vector_retriever import VectorRetriever
from hybrid_rag.vector_store import VectorStore


@pytest.fixture
def settings(tmp_path):
    return Settings(db_url=f"sqlite:///{tmp_path}/test.db", enable_tracing=False)


@pytest.fixture
def session_factory(settings):
    return init_db(settings)


@pytest.fixture
def vs(settings):
    return VectorStore(settings)


# ---------------------------------------------------------------------------
# SQL validation tests
# ---------------------------------------------------------------------------

def test_validate_sql_allows_select():
    ok, err = validate_sql("SELECT * FROM employees")
    assert ok
    assert err == ""


def test_validate_sql_allows_with():
    ok, err = validate_sql("WITH cte AS (SELECT 1) SELECT * FROM cte")
    assert ok


def test_validate_sql_rejects_delete():
    ok, err = validate_sql("DELETE FROM employees")
    assert not ok


def test_validate_sql_rejects_drop():
    ok, err = validate_sql("DROP TABLE employees")
    assert not ok


def test_validate_sql_rejects_multi_statement():
    ok, err = validate_sql("SELECT 1; DROP TABLE employees")
    assert not ok


# ---------------------------------------------------------------------------
# Graph routing tests (FakeListChatModel)
# ---------------------------------------------------------------------------

def test_graph_sql_route(session_factory, vs):
    fake_llm = FakeListChatModel(responses=[
        "sql",
        "SELECT COUNT(*) as cnt FROM employees",
        "There are 12 employees in the company.",
    ])

    sql_retriever = SQLRetriever(llm=fake_llm, session_factory=session_factory)
    vector_retriever = VectorRetriever(vector_store=vs, top_k=3)
    graph = build_graph(fake_llm, sql_retriever, vector_retriever)

    result = graph.invoke({"question": "How many employees are there?"})

    assert result["route"] == "sql"
    assert len(result.get("sql_documents", [])) > 0
    assert len(result.get("vector_documents", [])) == 0
    assert result["answer"] == "There are 12 employees in the company."


def test_graph_vector_route(session_factory, vs):
    fake_llm = FakeListChatModel(responses=[
        "vector",
        "The remote work policy allows 3 days per week.",
    ])

    sql_retriever = SQLRetriever(llm=fake_llm, session_factory=session_factory)
    vector_retriever = VectorRetriever(vector_store=vs, top_k=3)
    graph = build_graph(fake_llm, sql_retriever, vector_retriever)

    result = graph.invoke({"question": "What is the remote work policy?"})

    assert result["route"] == "vector"
    assert len(result.get("sql_documents", [])) == 0
    assert len(result.get("vector_documents", [])) > 0


def test_graph_both_route(session_factory, vs):
    fake_llm = FakeListChatModel(responses=[
        "both",
        "SELECT name, title FROM employees WHERE department_id = 1",
        "Engineering team and practices info.",
    ])

    sql_retriever = SQLRetriever(llm=fake_llm, session_factory=session_factory)
    vector_retriever = VectorRetriever(vector_store=vs, top_k=3)
    graph = build_graph(fake_llm, sql_retriever, vector_retriever)

    result = graph.invoke({"question": "List engineers and describe engineering practices"})

    assert result["route"] == "both"
    assert len(result.get("sql_documents", [])) > 0
    assert len(result.get("vector_documents", [])) > 0
