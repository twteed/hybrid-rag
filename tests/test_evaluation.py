"""Tests for the custom evaluation metrics."""

import pytest
from langchain_core.documents import Document

from hybrid_rag.evaluation import RAGEvaluator


@pytest.fixture
def evaluator():
    return RAGEvaluator()


def test_context_relevance_high_for_matching_docs(evaluator):
    docs = [
        Document(page_content="The remote work policy allows 3 days per week."),
    ]
    score = evaluator._context_relevance("What is the remote work policy?", docs)
    assert score > 0.3


def test_context_relevance_zero_for_no_docs(evaluator):
    score = evaluator._context_relevance("What is the policy?", [])
    assert score == 0.0


def test_answer_groundedness_high_for_grounded_answer(evaluator):
    docs = [
        Document(page_content="Employees get 20 days of PTO per year plus 10 holidays."),
    ]
    answer = "Employees receive 20 days of PTO and 10 company holidays."
    score = evaluator._answer_groundedness(answer, docs)
    assert score > 0.5


def test_answer_groundedness_zero_for_no_docs(evaluator):
    score = evaluator._answer_groundedness("Some answer here that is long enough.", [])
    assert score == 0.0


def test_retrieval_coverage(evaluator):
    docs = [
        Document(page_content="The engineering department uses Python and TypeScript."),
    ]
    score = evaluator._retrieval_coverage("engineering department tech stack", docs)
    assert score >= 0.5


def test_full_evaluation(evaluator):
    docs = [
        Document(page_content="Average salary in Engineering is $144,600."),
    ]
    result = evaluator.evaluate(
        question="What is the average salary in Engineering?",
        answer="The average salary in Engineering is approximately $144,600.",
        retrieved_docs=docs,
        sql_query="SELECT AVG(salary) FROM employees WHERE department_id = 1",
    )
    assert "context_relevance" in result.metrics
    assert "answer_groundedness" in result.metrics
    assert "sql_validity" in result.metrics
    assert "retrieval_coverage" in result.metrics
    assert result.metrics["sql_validity"] == 1.0
    assert result.overall_score > 0


def test_evaluation_catches_invalid_sql(evaluator):
    result = evaluator.evaluate(
        question="test",
        answer="test answer that is long enough for sentence splitting.",
        retrieved_docs=[],
        sql_query="DROP TABLE employees",
    )
    assert result.metrics["sql_validity"] == 0.0
