"""Engine-level read-only enforcement and row capping for the SQL retriever.

These tests call ``execute_readonly`` directly, i.e. *without* the text
validator in front, to show that the SQLite authorizer stops writes on its
own if a query ever gets past ``validate_sql``.
"""

import sqlite3

import pytest
from langchain_core.language_models import FakeListChatModel
from sqlalchemy import text

from hybrid_rag.config import Settings
from hybrid_rag.database import init_db
from hybrid_rag.retrievers.sql_retriever import SQLRetriever


@pytest.fixture
def session_factory(tmp_path):
    return init_db(Settings(db_url=f"sqlite:///{tmp_path}/test.db", enable_tracing=False))


@pytest.fixture
def retriever(session_factory):
    return SQLRetriever(llm=FakeListChatModel(responses=["unused"]), session_factory=session_factory)


def _employee_count(session_factory) -> int:
    with session_factory() as session:
        return session.execute(text("SELECT COUNT(*) FROM employees")).scalar_one()


def test_select_returns_rows_and_columns(retriever):
    columns, rows, truncated = retriever.execute_readonly(
        "SELECT name, salary FROM employees WHERE name = 'Liam O''Brien'"
    )
    assert columns == ["name", "salary"]
    assert rows == [{"name": "Liam O'Brien", "salary": 105000.0}]
    assert truncated is False


def test_joins_aggregates_and_recursive_cte_are_allowed(retriever):
    _, rows, _ = retriever.execute_readonly(
        "SELECT d.name, ROUND(AVG(e.salary)) AS avg_salary FROM employees e "
        "JOIN departments d ON d.id = e.department_id GROUP BY d.name ORDER BY d.name"
    )
    assert [r["name"] for r in rows] == ["Engineering", "HR", "Marketing", "Sales"]

    _, rows, _ = retriever.execute_readonly(
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 3) SELECT x FROM n"
    )
    assert [r["x"] for r in rows] == [1, 2, 3]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM employees",
        "WITH x AS (SELECT 1) DELETE FROM employees",
        "UPDATE employees SET salary = 0",
        "INSERT INTO departments (id, name, budget, head) VALUES (99, 'X', 0, 'X')",
        "DROP TABLE sales",
        "CREATE TABLE leak AS SELECT * FROM employees",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA writable_schema = 1",
    ],
)
def test_writes_and_admin_statements_are_denied_by_the_engine(retriever, session_factory, sql):
    before = _employee_count(session_factory)
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        retriever.execute_readonly(sql)
    assert _employee_count(session_factory) == before


def test_reads_outside_the_app_schema_are_denied(retriever):
    with pytest.raises(sqlite3.DatabaseError, match="sqlite_master.* is prohibited"):
        retriever.execute_readonly("SELECT name, sql FROM sqlite_master")


def test_blocked_functions_are_denied(retriever):
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        retriever.execute_readonly("SELECT load_extension('nope')")


def test_authorizer_is_removed_after_each_query(retriever, session_factory):
    retriever.execute_readonly("SELECT COUNT(*) FROM employees")
    # The pooled connection must be writable again for the application itself.
    with session_factory() as session:
        session.execute(
            text("INSERT INTO departments (id, name, budget, head) VALUES (99, 'Ops', 1, 'Pat')")
        )
        session.commit()
        assert session.execute(text("SELECT COUNT(*) FROM departments")).scalar_one() == 5


def test_row_cap_truncates_and_flags_result(session_factory):
    retriever = SQLRetriever(
        llm=FakeListChatModel(responses=["SELECT id FROM sales ORDER BY id"]),
        session_factory=session_factory,
        max_rows=5,
    )
    docs = retriever.invoke("list every sale")
    assert len(docs) == 1
    meta = docs[0].metadata
    assert meta["row_count"] == 5
    assert meta["truncated"] is True
    assert "truncated at 5" in docs[0].page_content


def test_result_under_cap_is_not_flagged(session_factory):
    retriever = SQLRetriever(
        llm=FakeListChatModel(responses=["SELECT id FROM departments"]),
        session_factory=session_factory,
        max_rows=5,
    )
    meta = retriever.invoke("list departments")[0].metadata
    assert meta["row_count"] == 4
    assert meta["truncated"] is False


def test_denied_query_surfaces_as_error_document(session_factory):
    # A query the validator accepts but the schema allowlist refuses.
    retriever = SQLRetriever(
        llm=FakeListChatModel(responses=["SELECT name FROM sqlite_master"]),
        session_factory=session_factory,
    )
    doc = retriever.invoke("what tables exist?")[0]
    assert "error" in doc.metadata
    assert "prohibited" in doc.metadata["error"]
