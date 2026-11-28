"""Custom SQL retriever — text-to-SQL with query validation.

Subclasses LangChain's BaseRetriever to integrate SQL query generation
and execution into the standard retriever interface.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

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


class SQLRetriever(BaseRetriever):
    """Custom retriever that converts NL questions to SQL, validates, and executes.

    Returns results as LangChain Documents with SQL metadata for traceability.
    """

    model_config = {"arbitrary_types_allowed": True}

    llm: BaseChatModel
    session_factory: Any  # sessionmaker — Any to avoid pydantic issues
    schema_description: str = ""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.schema_description:
            session = self.session_factory()
            try:
                engine = session.get_bind()
                self.schema_description = get_schema_description(engine)
            finally:
                session.close()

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

        # Step 3: Execute and return results
        try:
            session = self.session_factory()
            try:
                result = session.execute(text(sql))
                columns = list(result.keys())
                rows = [dict(zip(columns, row)) for row in result.fetchall()]
            finally:
                session.close()

            if not rows:
                return [
                    Document(
                        page_content="Query returned no results.",
                        metadata={"source": "sql", "sql": sql, "row_count": 0},
                    )
                ]

            rows_json = json.dumps(rows, indent=2, default=str)
            return [
                Document(
                    page_content=f"SQL Results ({len(rows)} rows):\n{rows_json}",
                    metadata={
                        "source": "sql",
                        "sql": sql,
                        "row_count": len(rows),
                        "columns": columns,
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
