"""LangGraph routing agent — agentic query routing with conditional edges.

Implements a StateGraph that:
1. Classifies the query (sql / vector / both)
2. Conditionally routes to the appropriate retriever(s)
3. Synthesizes a unified answer from all retrieved context
"""

from __future__ import annotations

import json
from typing import Any, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from hybrid_rag.retrievers.sql_retriever import SQLRetriever
from hybrid_rag.retrievers.vector_retriever import VectorRetriever

# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class RAGState(TypedDict, total=False):
    question: str
    route: str
    sql_documents: list[Document]
    vector_documents: list[Document]
    answer: str


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

ROUTER_SYSTEM = """\
You are a query router for a hybrid RAG system. Classify the user question into
one of three routing targets:

- "sql" — asks about structured/quantitative data (employee records, salaries,
  departments, products, sales figures, counts, averages, rankings, etc.)
- "vector" — asks about unstructured knowledge (company policies, product
  descriptions, best practices, culture, processes, qualitative information)
- "both" — spans structured data AND unstructured knowledge

Respond with ONLY one word: sql, vector, or both."""

SYNTHESIS_SYSTEM = """\
You are a helpful assistant that synthesizes information from multiple data
sources to answer user questions accurately and concisely.

You may receive context from:
1. SQL query results — structured data (employees, sales, products, etc.)
2. Document search results — company documents (policies, product docs, etc.)

Guidelines:
- Combine information from all provided sources into a coherent answer.
- When citing numbers or facts from SQL results, be precise.
- When referencing policies or documents, summarize the key points.
- If sources conflict, note the discrepancy.
- Be concise but thorough. Use bullet points for lists.
- If the data cannot fully answer the question, say so."""


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------

def _make_route_node(llm: BaseChatModel):
    """Create the routing node."""

    def route_query(state: RAGState) -> RAGState:
        messages = [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=state["question"]),
        ]
        response = llm.invoke(messages)
        route = response.content.strip().lower()
        if route not in ("sql", "vector", "both"):
            route = "both"
        return {"route": route}

    return route_query


def _make_sql_node(sql_retriever: SQLRetriever):
    """Create the SQL retrieval node."""

    def retrieve_sql(state: RAGState) -> RAGState:
        docs = sql_retriever.invoke(state["question"])
        return {"sql_documents": docs}

    return retrieve_sql


def _make_vector_node(vector_retriever: VectorRetriever):
    """Create the vector retrieval node."""

    def retrieve_vector(state: RAGState) -> RAGState:
        docs = vector_retriever.invoke(state["question"])
        return {"vector_documents": docs}

    return retrieve_vector


def _make_synthesis_node(llm: BaseChatModel):
    """Create the answer synthesis node."""

    def synthesize(state: RAGState) -> RAGState:
        context_parts: list[str] = []

        sql_docs = state.get("sql_documents", [])
        if sql_docs:
            for doc in sql_docs:
                meta = doc.metadata
                if meta.get("error"):
                    context_parts.append(
                        f"SQL Query: {meta.get('sql', 'N/A')}\nError: {meta['error']}"
                    )
                else:
                    context_parts.append(
                        f"SQL Query: {meta.get('sql', 'N/A')}\n{doc.page_content}"
                    )

        vector_docs = state.get("vector_documents", [])
        if vector_docs:
            doc_parts = []
            for doc in vector_docs:
                score = doc.metadata.get("rerank_score", doc.metadata.get("relevance_score", "N/A"))
                source = doc.metadata.get("source_id", "unknown")
                doc_parts.append(f"[{source}] (relevance: {score})\n{doc.page_content}")
            context_parts.append("Document Search Results:\n" + "\n\n".join(doc_parts))

        if not context_parts:
            return {"answer": "I couldn't find relevant information to answer your question."}

        context = "\n\n---\n\n".join(context_parts)
        messages = [
            SystemMessage(content=SYNTHESIS_SYSTEM),
            HumanMessage(content=f"Question: {state['question']}\n\nAvailable context:\n{context}"),
        ]
        response = llm.invoke(messages)
        return {"answer": response.content}

    return synthesize


# ---------------------------------------------------------------------------
# Edge routing
# ---------------------------------------------------------------------------

def _decide_after_route(state: RAGState) -> str:
    """Conditional edge: decide which retriever(s) to invoke after routing."""
    route = state.get("route", "both")
    if route == "sql":
        return "retrieve_sql"
    elif route == "vector":
        return "retrieve_vector"
    return "retrieve_sql_for_both"


def _after_sql_for_both(state: RAGState) -> str:
    """After SQL retrieval in 'both' mode, go to vector retrieval."""
    return "retrieve_vector_for_both"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(
    llm: BaseChatModel,
    sql_retriever: SQLRetriever,
    vector_retriever: VectorRetriever,
) -> Any:
    """Construct and compile the LangGraph routing graph.

    Graph topology:
        START → route_query → (conditional)
            sql    → retrieve_sql → synthesize → END
            vector → retrieve_vector → synthesize → END
            both   → retrieve_sql_for_both → retrieve_vector_for_both → synthesize → END
    """
    graph = StateGraph(RAGState)

    # Add nodes
    graph.add_node("route_query", _make_route_node(llm))
    graph.add_node("retrieve_sql", _make_sql_node(sql_retriever))
    graph.add_node("retrieve_vector", _make_vector_node(vector_retriever))
    graph.add_node("retrieve_sql_for_both", _make_sql_node(sql_retriever))
    graph.add_node("retrieve_vector_for_both", _make_vector_node(vector_retriever))
    graph.add_node("synthesize", _make_synthesis_node(llm))

    # Edges
    graph.add_edge(START, "route_query")

    graph.add_conditional_edges(
        "route_query",
        _decide_after_route,
        {
            "retrieve_sql": "retrieve_sql",
            "retrieve_vector": "retrieve_vector",
            "retrieve_sql_for_both": "retrieve_sql_for_both",
        },
    )

    # SQL-only path
    graph.add_edge("retrieve_sql", "synthesize")

    # Vector-only path
    graph.add_edge("retrieve_vector", "synthesize")

    # Both path: SQL → Vector → Synthesize
    graph.add_edge("retrieve_sql_for_both", "retrieve_vector_for_both")
    graph.add_edge("retrieve_vector_for_both", "synthesize")

    graph.add_edge("synthesize", END)

    return graph.compile()
