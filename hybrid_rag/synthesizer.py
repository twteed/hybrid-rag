"""Answer synthesizer — merges SQL results and vector search results into a unified answer."""

import json

import anthropic

SYNTHESIZER_SYSTEM = """\
You are a helpful assistant that synthesizes information from multiple data sources to
answer user questions accurately and concisely.

You will receive context from one or both of these sources:
1. SQL query results — structured data from a relational database (employee records,
   sales figures, product data, etc.)
2. Document search results — relevant passages from company documents (policies,
   product descriptions, processes, etc.)

Guidelines:
- Combine information from all provided sources into a coherent answer.
- When citing numbers or facts from SQL results, be precise.
- When referencing policies or documents, summarize the key points.
- If sources conflict, note the discrepancy.
- Be concise but thorough. Use bullet points for lists.
- If the available data cannot fully answer the question, say so clearly."""


def synthesize(
    query: str,
    sql_result: dict | None,
    vector_results: list[dict] | None,
    client: anthropic.Anthropic,
) -> str:
    """Produce a unified answer from SQL and/or vector search results."""
    context_parts: list[str] = []

    if sql_result is not None:
        if sql_result.get("error"):
            context_parts.append(
                f"SQL Query attempted: {sql_result['sql']}\n"
                f"Error: {sql_result['error']}"
            )
        elif sql_result.get("results"):
            rows_str = json.dumps(sql_result["results"], indent=2, default=str)
            context_parts.append(
                f"SQL Query: {sql_result['sql']}\n"
                f"Results ({len(sql_result['results'])} rows):\n{rows_str}"
            )
        else:
            context_parts.append(
                f"SQL Query: {sql_result['sql']}\nResults: No rows returned."
            )

    if vector_results:
        doc_parts: list[str] = []
        for doc in vector_results:
            doc_parts.append(
                f"[{doc['id']}] (relevance: {1 - doc['distance']:.2f})\n{doc['text']}"
            )
        context_parts.append("Document Search Results:\n" + "\n\n".join(doc_parts))

    if not context_parts:
        return "I couldn't find relevant information to answer your question."

    context = "\n\n---\n\n".join(context_parts)

    response = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1024,
        system=SYNTHESIZER_SYSTEM,
        messages=[
            {
                "role": "user",
                "content": f"Question: {query}\n\nAvailable context:\n{context}",
            }
        ],
    )
    return response.content[0].text
