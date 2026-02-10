"""CLI entry point for the hybrid RAG system."""

import json
import sys

from hybrid_rag.pipeline import HybridRAGPipeline


def main() -> None:
    pipeline = HybridRAGPipeline()

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        _ask(pipeline, question)
        return

    print("Hybrid RAG System (Text-to-SQL + Vector Search)")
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

    if result["sql_result"]:
        sql_info = result["sql_result"]
        print(f"[SQL] {sql_info['sql']}")
        if sql_info["error"]:
            print(f"[SQL Error] {sql_info['error']}")
        else:
            print(f"[SQL] {len(sql_info['results'])} row(s) returned")

    if result["vector_results"]:
        ids = [d["id"] for d in result["vector_results"]]
        print(f"[Vector] Retrieved docs: {', '.join(ids)}")

    print(f"\nAnswer:\n{result['answer']}")


if __name__ == "__main__":
    main()
