"""Edge cases for the text-to-SQL validator.

The validator must judge SQL syntax, not data: keywords and comment markers
inside string literals are allowed, while the same tokens in the query itself
are rejected.
"""

import pytest

from hybrid_rag.retrievers.sql_retriever import validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name FROM products WHERE name LIKE '%update%'",
        "SELECT name FROM products WHERE category = 'Drop Ship'",
        "SELECT title FROM employees WHERE title = 'A -- B'",
        "SELECT title FROM employees WHERE title = 'a; b'",
        "SELECT * FROM employees WHERE name = 'Liam O''Brien'",
        "SELECT REPLACE(name, ' ', '_') AS slug FROM products",
        "SELECT replace (name, 'a', 'b') FROM products",
        'SELECT "update" FROM products',
        "SELECT created_at, updated_by FROM products",
        "SELECT COUNT(*) FROM employees;",
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5) SELECT x FROM n",
    ],
)
def test_allows_read_only_queries(sql):
    ok, err = validate_sql(sql)
    assert ok, err
    assert err == ""


@pytest.mark.parametrize(
    ("sql", "reason"),
    [
        ("WITH x AS (SELECT 1) DELETE FROM employees", "DELETE"),
        ("WITH t AS (SELECT 1) REPLACE INTO products SELECT * FROM t", "REPLACE"),
        ("WITH t AS (SELECT 1) UPDATE employees SET salary = 0", "UPDATE"),
        ("SELECT 1 FROM employees WHERE 1 = 1 -- trailing comment", "comments"),
        ("SELECT 1 /* hidden */ FROM employees", "comments"),
        ("SELECT * FROM employees WHERE name = 'x'; DROP TABLE employees", "Multiple statements"),
        ("SELECT 1; SELECT 2", "Multiple statements"),
        ("SELECT * FROM employees WHERE name = 'x", "Unterminated"),
        ("SELECT load_extension('/tmp/evil.so')", "load_extension"),
        ("SELECT 1 FROM employees WHERE 1 = 1 AND pragma = 1", "PRAGMA"),
        ("PRAGMA table_info(employees)", "Only SELECT/WITH"),
        ("ATTACH DATABASE '/tmp/x.db' AS x", "Only SELECT/WITH"),
        ("   ", "Empty"),
    ],
)
def test_rejects_unsafe_queries(sql, reason):
    ok, err = validate_sql(sql)
    assert not ok
    assert reason.lower() in err.lower()


def test_literal_cannot_hide_a_second_statement():
    # The quote closes before the semicolon, so the DROP is real SQL.
    ok, err = validate_sql("SELECT 'a'''; DROP TABLE employees")
    assert not ok
    assert "Multiple statements" in err
