"""Tests for the SQL database module."""

import tempfile
from pathlib import Path

import pytest

from hybrid_rag.database import Database


@pytest.fixture
def db(tmp_path):
    return Database(db_path=tmp_path / "test.db")


def test_schema_created(db):
    schema = db.get_schema()
    assert "employees" in schema
    assert "departments" in schema
    assert "products" in schema
    assert "sales" in schema


def test_select_employees(db):
    rows = db.execute("SELECT * FROM employees ORDER BY id")
    assert len(rows) == 12
    assert rows[0]["name"] == "Alice Chen"


def test_select_with_where(db):
    rows = db.execute("SELECT name FROM employees WHERE department = 'Engineering'")
    names = {r["name"] for r in rows}
    assert "Alice Chen" in names
    assert "Eva Johansson" in names
    assert "Bob Martinez" not in names


def test_aggregate_query(db):
    rows = db.execute("SELECT COUNT(*) as cnt FROM products")
    assert rows[0]["cnt"] == 7


def test_join_query(db):
    rows = db.execute(
        "SELECT e.name, SUM(s.total) as revenue "
        "FROM sales s JOIN employees e ON s.employee_id = e.id "
        "GROUP BY e.name ORDER BY revenue DESC"
    )
    assert len(rows) > 0
    assert "revenue" in rows[0]


def test_rejects_non_select(db):
    with pytest.raises(ValueError, match="Only SELECT/WITH"):
        db.execute("DELETE FROM employees")


def test_rejects_insert(db):
    with pytest.raises(ValueError, match="Only SELECT/WITH"):
        db.execute("INSERT INTO employees VALUES (99, 'X', 'Y', 'Z', 0, '2024-01-01')")
