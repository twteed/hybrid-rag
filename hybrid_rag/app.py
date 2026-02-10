"""Streamlit web UI for the hybrid RAG system."""

import json

import streamlit as st

from hybrid_rag.pipeline import HybridRAGPipeline

st.set_page_config(page_title="Hybrid RAG", page_icon="🔍", layout="wide")

st.title("Hybrid RAG: Text-to-SQL + Vector Search")
st.markdown(
    "Ask questions about company data — the system automatically routes to "
    "a **SQL database** (structured data), a **vector store** (unstructured docs), "
    "or **both**, then synthesizes a unified answer."
)


@st.cache_resource
def get_pipeline() -> HybridRAGPipeline:
    return HybridRAGPipeline()


pipeline = get_pipeline()

# Sidebar with example questions and data info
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
    st.header("Data Sources")
    st.markdown(
        "**SQL Database (structured)**\n"
        "- employees (12 records)\n"
        "- departments (4 records)\n"
        "- products (7 records)\n"
        "- sales (15 records)"
    )
    st.markdown(
        "**Vector Store (unstructured)**\n"
        "- Company policies\n"
        "- Product descriptions\n"
        "- Process documents\n"
        "- Culture & values"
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
    st.markdown(f"**Route:** :{route_colors.get(result['route'], 'gray')}[{result['route'].upper()}]")

    # Answer
    st.markdown("### Answer")
    st.markdown(result["answer"])

    # Details in expanders
    col1, col2 = st.columns(2)

    with col1:
        if result["sql_result"]:
            with st.expander("SQL Details", expanded=False):
                st.code(result["sql_result"]["sql"], language="sql")
                if result["sql_result"]["error"]:
                    st.error(result["sql_result"]["error"])
                elif result["sql_result"]["results"]:
                    st.dataframe(result["sql_result"]["results"])
                else:
                    st.info("No rows returned.")

    with col2:
        if result["vector_results"]:
            with st.expander("Retrieved Documents", expanded=False):
                for doc in result["vector_results"]:
                    relevance = 1 - doc["distance"]
                    st.markdown(f"**{doc['id']}** (relevance: {relevance:.2f})")
                    st.markdown(doc["text"])
                    st.divider()
