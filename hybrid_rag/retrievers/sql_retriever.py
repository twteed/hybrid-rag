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

# Patterns that indicate dangerous SQL
_DANGEROUS_PATTERNS = [
    re.compile(r"\b(DELETE|DROP|ALTER|TRUNCATE|UPDATE|INSERT|CREATE|REPLACE)\b", re.I),
    re.compile(r";\s*\w", re.I),  # multiple statements
    re.compile(r"--"),  # SQL comments (potential injection)
]


def validate_sql(sql: str) -> tuple[bool, str]:
    """Validate that generated SQL is safe to execute.

    Returns (is_valid, error_message). Only SELECT/WITH queries pass.
    """
    stripped = sql.strip().rstrip(";").strip()
    if not stripped:
        return False, "Empty query"

    first_word = stripped.split()[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return False, f"Only SELECT/WITH queries allowed, got: {first_word}"

    for pattern in _DANGEROUS_PATTERNS:
        if pattern.search(stripped):
            return False, f"Dangerous pattern detected: {pattern.pattern}"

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
