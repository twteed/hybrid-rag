"""Core pipeline — orchestrates routing, retrieval, and synthesis."""

import anthropic

from hybrid_rag.database import Database
from hybrid_rag.router import route_query
from hybrid_rag.synthesizer import synthesize
from hybrid_rag.text_to_sql import run_sql_query
from hybrid_rag.vector_store import VectorStore


class HybridRAGPipeline:
    """End-to-end hybrid RAG pipeline."""

    def __init__(
        self,
        db: Database | None = None,
        vector_store: VectorStore | None = None,
        client: anthropic.Anthropic | None = None,
    ):
        self.db = db or Database()
        self.vs = vector_store or VectorStore()
        self.client = client or anthropic.Anthropic()

    def query(self, question: str) -> dict:
        """Run the full pipeline: route → retrieve → synthesize.

        Returns a dict with keys: route, sql_result, vector_results, answer.
        """
        route = route_query(question, self.client)

        sql_result = None
        vector_results = None

        if route in ("sql", "both"):
            sql_result = run_sql_query(question, self.db, self.client)

        if route in ("vector", "both"):
            vector_results = self.vs.search(question, n_results=3)

        answer = synthesize(question, sql_result, vector_results, self.client)

        return {
            "route": route,
            "sql_result": sql_result,
            "vector_results": vector_results,
            "answer": answer,
        }
