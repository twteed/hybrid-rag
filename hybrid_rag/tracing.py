"""Tracing and observability for the hybrid RAG pipeline.

Custom LangChain callback handler that logs LLM calls, retriever
operations, and timing data to a JSONL file for debugging and analysis.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from hybrid_rag.config import Settings, get_settings


class RAGTracer(BaseCallbackHandler):
    """Logs RAG pipeline events to a JSONL file.

    Captures:
    - LLM calls (model, prompt length, response length, latency, token usage)
    - Retriever calls (query, result count, latency)
    - Chain/graph events (start, end, errors)

    Output format: one JSON object per line in the trace file.
    """

    def __init__(self, settings: Settings | None = None):
        self._settings = settings or get_settings()
        self._trace_path = Path(self._settings.trace_file)
        self._trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._timers: dict[str, float] = {}

    def _log(self, event_type: str, data: dict) -> None:
        entry = {
            "timestamp": time.time(),
            "event": event_type,
            **data,
        }
        with open(self._trace_path, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")

    # -- LLM events ---------------------------------------------------------

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._timers[str(run_id)] = time.time()
        self._log("llm_start", {
            "run_id": str(run_id),
            "model": serialized.get("kwargs", {}).get("model", "unknown"),
            "prompt_chars": sum(len(p) for p in prompts),
        })

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._timers[str(run_id)] = time.time()
        total_chars = sum(
            len(str(m.content)) for batch in messages for m in batch
        )
        self._log("llm_start", {
            "run_id": str(run_id),
            "model": serialized.get("kwargs", {}).get("model", "unknown"),
            "message_count": sum(len(batch) for batch in messages),
            "prompt_chars": total_chars,
        })

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = time.time() - self._timers.pop(str(run_id), time.time())
        gen = response.generations[0][0] if response.generations else None
        self._log("llm_end", {
            "run_id": str(run_id),
            "latency_ms": round(elapsed * 1000, 1),
            "response_chars": len(gen.text) if gen else 0,
            "token_usage": (
                response.llm_output.get("usage", {})
                if response.llm_output
                else {}
            ),
        })

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = time.time() - self._timers.pop(str(run_id), time.time())
        self._log("llm_error", {
            "run_id": str(run_id),
            "latency_ms": round(elapsed * 1000, 1),
            "error": str(error),
        })

    # -- Retriever events ----------------------------------------------------

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._timers[str(run_id)] = time.time()
        self._log("retriever_start", {
            "run_id": str(run_id),
            "retriever": serialized.get("id", ["unknown"])[-1],
            "query": query[:200],
        })

    def on_retriever_end(
        self,
        documents: list[Document],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = time.time() - self._timers.pop(str(run_id), time.time())
        self._log("retriever_end", {
            "run_id": str(run_id),
            "latency_ms": round(elapsed * 1000, 1),
            "doc_count": len(documents),
        })

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        elapsed = time.time() - self._timers.pop(str(run_id), time.time())
        self._log("retriever_error", {
            "run_id": str(run_id),
            "latency_ms": round(elapsed * 1000, 1),
            "error": str(error),
        })

    # -- Utility -------------------------------------------------------------

    def get_traces(self, last_n: int = 50) -> list[dict]:
        """Read the last N trace entries."""
        if not self._trace_path.exists():
            return []
        lines = self._trace_path.read_text().strip().split("\n")
        entries = [json.loads(line) for line in lines if line.strip()]
        return entries[-last_n:]
