"""Text-to-SQL engine — converts natural language to SQL and executes it."""

import anthropic

from hybrid_rag.database import Database

TEXT_TO_SQL_SYSTEM = """\
You are a SQL query generator. Given a database schema and a natural language question,
generate a valid SQLite SELECT query that answers the question.

Rules:
- Output ONLY the SQL query, nothing else (no markdown, no explanation).
- Use only tables and columns that exist in the provided schema.
- Always use proper JOIN syntax when combining tables.
- Never use DELETE, UPDATE, INSERT, DROP, ALTER, or any DDL/DML statement.
- For date comparisons use ISO format (YYYY-MM-DD).
- Limit results to 20 rows unless the question implies otherwise."""


def generate_sql(query: str, schema: str, client: anthropic.Anthropic) -> str:
    """Generate a SQL query from a natural language question."""
    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=500,
        system=TEXT_TO_SQL_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": f"Database schema:\n{schema}\n\nQuestion: {query}",
            }
        ],
    )
    sql = response.content[0].text.strip()
    # Strip markdown code fences if the model wraps the SQL
    if sql.startswith("```"):
        lines = sql.split("\n")
        sql = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return sql


def run_sql_query(query: str, db: Database, client: anthropic.Anthropic) -> dict:
    """End-to-end: NL question → SQL → results."""
    schema = db.get_schema()
    sql = generate_sql(query, schema, client)
    try:
        rows = db.execute(sql)
        return {"sql": sql, "results": rows, "error": None}
    except Exception as e:
        return {"sql": sql, "results": [], "error": str(e)}
