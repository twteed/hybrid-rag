"""Tests for the pipeline with mocked LLM calls."""

from unittest.mock import MagicMock, patch

import pytest

from hybrid_rag.database import Database
from hybrid_rag.pipeline import HybridRAGPipeline
from hybrid_rag.vector_store import VectorStore


@pytest.fixture
def db(tmp_path):
    return Database(db_path=tmp_path / "test.db")


@pytest.fixture
def vs():
    return VectorStore()


def _mock_client_response(text):
    """Create a mock Anthropic client that returns `text`."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.content = [MagicMock(text=text)]
    mock_client.messages.create.return_value = mock_response
    return mock_client


def test_pipeline_sql_route(db, vs):
    mock_client = MagicMock()

    # Route call returns "sql", SQL generation returns a query, synthesis returns answer
    route_resp = MagicMock()
    route_resp.content = [MagicMock(text="sql")]

    sql_resp = MagicMock()
    sql_resp.content = [MagicMock(text="SELECT COUNT(*) as cnt FROM employees")]

    synth_resp = MagicMock()
    synth_resp.content = [MagicMock(text="There are 12 employees.")]

    mock_client.messages.create.side_effect = [route_resp, sql_resp, synth_resp]

    pipeline = HybridRAGPipeline(db=db, vector_store=vs, client=mock_client)
    result = pipeline.query("How many employees are there?")

    assert result["route"] == "sql"
    assert result["sql_result"] is not None
    assert result["vector_results"] is None
    assert result["answer"] == "There are 12 employees."


def test_pipeline_vector_route(db, vs):
    mock_client = MagicMock()

    route_resp = MagicMock()
    route_resp.content = [MagicMock(text="vector")]

    synth_resp = MagicMock()
    synth_resp.content = [MagicMock(text="The remote work policy allows 3 days per week.")]

    mock_client.messages.create.side_effect = [route_resp, synth_resp]

    pipeline = HybridRAGPipeline(db=db, vector_store=vs, client=mock_client)
    result = pipeline.query("What is the remote work policy?")

    assert result["route"] == "vector"
    assert result["sql_result"] is None
    assert result["vector_results"] is not None
    assert len(result["vector_results"]) > 0


def test_pipeline_both_route(db, vs):
    mock_client = MagicMock()

    route_resp = MagicMock()
    route_resp.content = [MagicMock(text="both")]

    sql_resp = MagicMock()
    sql_resp.content = [MagicMock(text="SELECT name, title FROM employees WHERE department = 'Engineering'")]

    synth_resp = MagicMock()
    synth_resp.content = [MagicMock(text="Engineering team and practices info.")]

    mock_client.messages.create.side_effect = [route_resp, sql_resp, synth_resp]

    pipeline = HybridRAGPipeline(db=db, vector_store=vs, client=mock_client)
    result = pipeline.query("List engineers and describe engineering practices")

    assert result["route"] == "both"
    assert result["sql_result"] is not None
    assert result["vector_results"] is not None
