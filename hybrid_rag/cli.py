"""CLI entry point for the hybrid RAG system."""

from __future__ import annotations

import sys

from hybrid_rag.pipeline import HybridRAGPipeline


def main() -> None:
    pipeline = HybridRAGPipeline()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        _ask(pipeline, question)
        return

    print("Hybrid RAG System (LangChain + LangGraph)")
    print("Routes: SQL database | Vector store | Both")
    print("Type 'quit' to exit.\n")

    while True:
        try:
            question = input("Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            break

        _ask(pipeline, question)
        print()


def _ask(pipeline: HybridRAGPipeline, question: str) -> None:
    result = pipeline.query(question)
    print(f"\n[Route: {result['route']}]")

    for doc in result.get("sql_documents", []):
        meta = doc.metadata
        if meta.get("sql"):
            print(f"[SQL] {meta['sql']}")
        if meta.get("error"):
            print(f"[SQL Error] {meta['error']}")
        elif meta.get("row_count") is not None:
            print(f"[SQL] {meta['row_count']} row(s) returned")

    vector_docs = result.get("vector_documents", [])
    if vector_docs:
        ids = [d.metadata.get("source_id", "?") for d in vector_docs]
        print(f"[Vector] Retrieved docs: {', '.join(ids)}")

    print(f"\nAnswer:\n{result['answer']}")


if __name__ == "__main__":
    main()
