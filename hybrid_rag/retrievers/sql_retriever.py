"""Custom SQL retriever — text-to-SQL with validation and read-only execution.

Subclasses LangChain's BaseRetriever to integrate SQL query generation
and execution into the standard retriever interface.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from pydantic import PrivateAttr
from sqlalchemy import inspect as sa_inspect
from sqlalchemy import text

from hybrid_rag.database import get_schema_description

TEXT_TO_SQL_SYSTEM = """\
You are a SQL query generator. Given a database schema and a natural language question,
generate a valid SQLite SELECT query that answers the question.

Rules:
- Output ONLY the raw SQL query. No markdown fences, no explanation.
- Use only tables and columns that exist in the provided schema.
- Use proper JOIN syntax when combining tables.
- For date comparisons use ISO format (YYYY-MM-DD).
- Limit results to 20 rows unless the question implies otherwise.
- NEVER use DELETE, UPDATE, INSERT, DROP, ALTER, or any DDL/DML."""

# Statement keywords that must never appear outside a string literal.
# REPLACE is only rejected when it is not a function call, so SELECT REPLACE(x, ...)
# stays legal while "REPLACE INTO ..." does not.
_WRITE_KEYWORDS = re.compile(
    r"\b(DELETE|DROP|ALTER|TRUNCATE|UPDATE|INSERT|CREATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b"
    r"|\bREPLACE\b(?!\s*\()",
    re.I,
)
_BLOCKED_FUNCTIONS = re.compile(r"\b(load_extension|readfile|writefile|fts3_tokenizer)\s*\(", re.I)


def _mask_literals(sql: str) -> str | None:
    """Blank out the contents of quoted strings and identifiers.

    Keyword and comment checks must only look at SQL syntax, not at data:
    ``WHERE name LIKE '%update%'`` or ``title = 'A -- B'`` are harmless.
    Handles doubled-quote escapes (``'O''Brien'``). Returns None when a
    quote is left unterminated, since that cannot be parsed reliably.
    """
    out: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch in ("'", '"', "`"):
            j = i + 1
            while True:
                j = sql.find(ch, j)
                if j == -1:
                    return None
                if j + 1 < n and sql[j + 1] == ch:  # escaped quote
                    j += 2
                    continue
                break
            out.append(ch + ch)
            i = j + 1
        elif ch == "[":  # SQLite/SQL Server bracketed identifier
            j = sql.find("]", i + 1)
            if j == -1:
                return None
            out.append("[]")
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def validate_sql(sql: str) -> tuple[bool, str]:
    """Validate that generated SQL is a single read-only query.

    Returns (is_valid, error_message). Only SELECT/WITH queries pass.
    Checks run against the query with string literals masked, so data
    values cannot trigger (or hide) a match.
    """
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return False, "Empty query"

    masked = _mask_literals(stripped)
    if masked is None:
        return False, "Unterminated quoted string"

    first_word = masked.split()[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return False, f"Only SELECT/WITH queries allowed, got: {first_word}"

    if "--" in masked or "/*" in masked:
        return False, "SQL comments are not allowed"
    if ";" in masked:
        return False, "Multiple statements are not allowed"

    match = _WRITE_KEYWORDS.search(masked)
    if match:
        return False, f"Write or admin keyword not allowed: {match.group(0).upper()}"

    match = _BLOCKED_FUNCTIONS.search(masked)
    if match:
        return False, f"Function not allowed: {match.group(1).lower()}"

    return True, ""


# Authorizer actions a read-only query needs: the SELECT itself, column
# reads, function calls, and recursive CTEs. Everything else is denied.
_SQLITE_READ_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)
_SQLITE_BLOCKED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "fts3_tokenizer"})


def make_sqlite_authorizer(allowed_tables: frozenset[str]):
    """Build a sqlite3 authorizer that only permits reads of ``allowed_tables``.

    SQLite calls this while compiling each statement, so enforcement does
    not depend on how the SQL text is written: writes, DDL, ATTACH, PRAGMA,
    and reads of ``sqlite_master`` or attached databases are refused
    (``sqlite3.DatabaseError``) before anything executes.
    """

    def authorizer(action, arg1, arg2, db_name, _trigger_or_view):
        if action not in _SQLITE_READ_ACTIONS:
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_READ and (
            db_name not in (None, "main") or arg1 not in allowed_tables
        ):
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _SQLITE_BLOCKED_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    return authorizer


class SQLRetriever(BaseRetriever):
    """Custom retriever that converts NL questions to SQL, validates, and executes.

    Returns results as LangChain Documents with SQL metadata for traceability.
    """

    model_config = {"arbitrary_types_allowed": True}

    llm: BaseChatModel
    session_factory: Any  # sessionmaker — Any to avoid pydantic issues
    schema_description: str = ""
    max_rows: int = 100

    _engine: Any = PrivateAttr(default=None)
    _allowed_tables: frozenset[str] = PrivateAttr(default=frozenset())

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        session = self.session_factory()
        try:
            self._engine = session.get_bind()
        finally:
            session.close()
        self._allowed_tables = frozenset(sa_inspect(self._engine).get_table_names())
        if not self.schema_description:
            self.schema_description = get_schema_description(self._engine)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        # Step 1: Generate SQL from natural language
        sql = self._generate_sql(query)

        # Step 2: Validate the SQL
        is_valid, error = validate_sql(sql)
        if not is_valid:
            return [
                Document(
                    page_content=f"SQL generation error: {error}",
                    metadata={"source": "sql", "sql": sql, "error": error},
                )
            ]

        # Step 3: Execute read-only and return results
        try:
            columns, rows, truncated = self.execute_readonly(sql)

            if not rows:
                return [
                    Document(
                        page_content="Query returned no results.",
                        metadata={"source": "sql", "sql": sql, "row_count": 0},
                    )
                ]

            rows_json = json.dumps(rows, indent=2, default=str)
            header = f"SQL Results ({len(rows)} rows"
            header += f", truncated at {self.max_rows})" if truncated else ")"
            return [
                Document(
                    page_content=f"{header}:\n{rows_json}",
                    metadata={
                        "source": "sql",
                        "sql": sql,
                        "row_count": len(rows),
                        "columns": columns,
                        "truncated": truncated,
                    },
                )
            ]

        except Exception as e:
            return [
                Document(
                    page_content=f"SQL execution error: {e}",
                    metadata={"source": "sql", "sql": sql, "error": str(e)},
                )
            ]

    def execute_readonly(self, sql: str) -> tuple[list[str], list[dict[str, Any]], bool]:
        """Execute a query with read-only enforcement and a row cap.

        On SQLite the statement runs under an engine-level authorizer
        (see ``make_sqlite_authorizer``), so a write, ATTACH or read of a
        table outside the app schema fails even if it slips past
        ``validate_sql``. Other dialects run inside a session that is always
        rolled back.

        Returns (columns, rows, truncated); at most ``max_rows`` rows are
        fetched, so a broad query cannot flood the synthesis prompt.
        """
        limit = self.max_rows + 1
        if self._engine.dialect.name == "sqlite":
            raw = self._engine.raw_connection()
            try:
                conn = raw.driver_connection
                conn.set_authorizer(make_sqlite_authorizer(self._allowed_tables))
                try:
                    cursor = conn.execute(sql)
                    try:
                        columns = [col[0] for col in cursor.description or []]
                        fetched = cursor.fetchmany(limit)
                    finally:
                        cursor.close()
                finally:
                    conn.set_authorizer(None)
            finally:
                raw.close()
        else:
            session = self.session_factory()
            try:
                result = session.execute(text(sql))
                columns = list(result.keys())
                fetched = result.fetchmany(limit)
            finally:
                session.rollback()
                session.close()

        truncated = len(fetched) > self.max_rows
        rows = [dict(zip(columns, row)) for row in fetched[: self.max_rows]]
        return columns, rows, truncated

    def _generate_sql(self, question: str) -> str:
        """Use the LLM to convert a natural language question to SQL."""
        messages = [
            SystemMessage(content=TEXT_TO_SQL_SYSTEM),
            HumanMessage(
                content=f"Database schema:\n{self.schema_description}\n\nQuestion: {question}"
            ),
        ]
        response = self.llm.invoke(messages)
        sql = response.content.strip()

        # Strip markdown fences if present
        if sql.startswith("```"):
            lines = sql.split("\n")
            sql = "\n".join(
                lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            )
        return sql.strip()
