"""Streamlit web UI for the hybrid RAG system."""

from __future__ import annotations

import streamlit as st

from hybrid_rag.pipeline import HybridRAGPipeline

st.set_page_config(page_title="Hybrid RAG", layout="wide")

st.title("Hybrid RAG: Text-to-SQL + Vector Search")
st.markdown(
    "Ask questions about company data. The system uses **LangGraph** to route queries "
    "to a **SQL database** (structured data), a **vector store** (unstructured docs), "
    "or **both**, then synthesizes a unified answer."
)


@st.cache_resource
def get_pipeline() -> HybridRAGPipeline:
    return HybridRAGPipeline()


pipeline = get_pipeline()

# Sidebar
with st.sidebar:
    st.header("Example Questions")
    examples = [
        "What is the average salary in the Engineering department?",
        "What is our remote work policy?",
        "Who are the top 3 salespeople by total revenue, and what's our sales playbook?",
        "How many products do we have in each category?",
        "What benefits does the company offer?",
        "What were total sales by product in Q1 2024?",
        "Describe our incident response process and list all engineers.",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["question"] = ex

    st.divider()
    st.header("Architecture")
    st.markdown(
        "- **LLM**: Anthropic Claude / Ollama (configurable)\n"
        "- **Embeddings**: sentence-transformers (local, ONNX)\n"
        "- **Routing**: LangGraph StateGraph\n"
        "- **SQL**: SQLAlchemy ORM + text-to-SQL\n"
        "- **Vector**: ChromaDB + RecursiveCharacterTextSplitter\n"
        "- **Retrievers**: Custom BaseRetriever subclasses\n"
        "- **Evaluation**: Custom metrics (no RAGAS dependency)"
    )

    st.divider()
    st.header("Data Sources")
    st.markdown(
        "**SQL Database**\n"
        "- employees (12 records)\n"
        "- departments (4 records)\n"
        "- products (7 records)\n"
        "- sales (15 records)"
    )
    st.markdown(
        f"**Vector Store**\n"
        f"- {pipeline.vector_store.chunk_count} chunks from 12 source documents\n"
        f"- Embedding model: {pipeline.vector_store.embeddings.model_name}"
    )

# Main input
question = st.text_input(
    "Ask a question:",
    value=st.session_state.get("question", ""),
    placeholder="e.g., What is the average salary in Engineering?",
)

if question:
    with st.spinner("Thinking..."):
        result = pipeline.query(question)

    # Route badge
    route_colors = {"sql": "blue", "vector": "green", "both": "orange"}
    color = route_colors.get(result["route"], "gray")
    st.markdown(f"**Route:** :{color}[{result['route'].upper()}]")

    # Answer
    st.markdown("### Answer")
    st.markdown(result["answer"])

    # Details
    col1, col2 = st.columns(2)

    with col1:
        sql_docs = result.get("sql_documents", [])
        if sql_docs:
            with st.expander("SQL Details", expanded=False):
                for doc in sql_docs:
                    meta = doc.metadata
                    if meta.get("sql"):
                        st.code(meta["sql"], language="sql")
                    if meta.get("error"):
                        st.error(meta["error"])
                    elif meta.get("row_count", 0) > 0:
                        st.markdown(doc.page_content)

    with col2:
        vector_docs = result.get("vector_documents", [])
        if vector_docs:
            with st.expander("Retrieved Documents", expanded=False):
                for doc in vector_docs:
                    source = doc.metadata.get("source_id", "unknown")
                    score = doc.metadata.get("rerank_score", doc.metadata.get("relevance_score", "N/A"))
                    st.markdown(f"**{source}** (score: {score})")
                    st.markdown(doc.page_content)
                    st.divider()

    # Evaluation
    with st.expander("Evaluation Metrics", expanded=False):
        from hybrid_rag.evaluation import RAGEvaluator

        evaluator = RAGEvaluator(embeddings=pipeline.vector_store.embeddings)
        all_docs = list(result.get("sql_documents", [])) + list(result.get("vector_documents", []))
        sql_query = None
        for doc in result.get("sql_documents", []):
            if doc.metadata.get("sql"):
                sql_query = doc.metadata["sql"]
                break

        eval_result = evaluator.evaluate(
            question=question,
            answer=result["answer"],
            retrieved_docs=all_docs,
            sql_query=sql_query,
        )

        for metric, value in eval_result.metrics.items():
            st.metric(metric.replace("_", " ").title(), f"{value:.2f}")
        st.metric("Overall Score", f"{eval_result.overall_score:.2f}")
