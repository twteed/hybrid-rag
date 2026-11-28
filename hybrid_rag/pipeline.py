"""Core pipeline — assembles all components and exposes a simple query API."""

from __future__ import annotations

from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import sessionmaker

from hybrid_rag.config import Settings, get_settings
from hybrid_rag.database import init_db
from hybrid_rag.graph import build_graph
from hybrid_rag.llm import build_llm
from hybrid_rag.retrievers.sql_retriever import SQLRetriever
from hybrid_rag.retrievers.vector_retriever import VectorRetriever
from hybrid_rag.tracing import RAGTracer
from hybrid_rag.vector_store import VectorStore


class HybridRAGPipeline:
    """End-to-end hybrid RAG pipeline powered by LangGraph.

    Wires together: LLM, SQLAlchemy DB, ChromaDB vector store,
    custom retrievers, LangGraph routing agent, and tracing.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        session_factory: sessionmaker | None = None,
        vector_store: VectorStore | None = None,
    ):
        self.settings = settings or get_settings()
        self.llm = llm or build_llm(self.settings)
        self.session_factory = session_factory or init_db(self.settings)
        self.vector_store = vector_store or VectorStore(self.settings)

        self.tracer = RAGTracer(self.settings) if self.settings.enable_tracing else None

        self.sql_retriever = SQLRetriever(
            llm=self.llm,
            session_factory=self.session_factory,
            max_rows=self.settings.sql_max_rows,
        )
        self.vector_retriever = VectorRetriever(
            vector_store=self.vector_store,
            top_k=self.settings.top_k,
        )

        self.graph = build_graph(self.llm, self.sql_retriever, self.vector_retriever)

    def query(self, question: str) -> dict[str, Any]:
        """Run the full pipeline and return structured results.

        Returns dict with keys: route, sql_documents, vector_documents, answer.
        """
        config = {}
        if self.tracer:
            config["callbacks"] = [self.tracer]

        result = self.graph.invoke(
            {"question": question},
            config=config,
        )

        return {
            "route": result.get("route", "unknown"),
            "sql_documents": result.get("sql_documents", []),
            "vector_documents": result.get("vector_documents", []),
            "answer": result.get("answer", ""),
        }
