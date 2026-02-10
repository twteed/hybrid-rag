"""Query router — classifies user queries and routes to SQL, vector, or both."""

import anthropic

ROUTER_SYSTEM = """\
You are a query router for a hybrid RAG system. Given a user question, classify it into
one of three routing targets:

- "sql" — the question asks about structured/quantitative data that lives in a SQL database
  (employee records, salaries, departments, products, sales figures, counts, averages, etc.)
- "vector" — the question asks about unstructured knowledge like company policies, product
  descriptions, best practices, culture, processes, or qualitative information.
- "both" — the question spans both structured data AND unstructured knowledge (e.g.,
  "Who earns the most in Engineering, and what are the engineering best practices?").

Respond with ONLY one word: sql, vector, or both. Nothing else."""


def route_query(query: str, client: anthropic.Anthropic) -> str:
    """Classify a query as 'sql', 'vector', or 'both'."""
    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=10,
        system=ROUTER_SYSTEM,
        messages=[{"role": "user", "content": query}],
    )
    route = response.content[0].text.strip().lower()
    if route not in ("sql", "vector", "both"):
        # Default to both for ambiguous classifications
        route = "both"
    return route
