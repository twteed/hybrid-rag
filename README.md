# Hybrid RAG: Text-to-SQL + Vector Search

A hybrid RAG system using **LangChain/LangGraph** that intelligently routes queries to a SQL database (via text-to-SQL) or a vector store, with support for **local models via Ollama**. Includes **retrieval evaluation** and **query tracing**.

## Architecture

```
User Question
      │
      ▼
┌──────────────────┐
│ LangGraph Router │  ← LLM classifies: sql / vector / both
│  (StateGraph)    │
└──────┬───────────┘
       │
  ┌────┴────┐
  ▼         ▼
┌──────────────┐  ┌─────────────────────┐
│ SQLRetriever │  │  VectorRetriever    │
│ (text→SQL    │  │  (semantic search + │
│  + validate) │  │   re-ranking)       │
└──────┬───────┘  └─────────┬───────────┘
       │                    │
  SQLAlchemy ORM       ChromaDB + local
  + query validation   sentence-transformer
       │                    │
       └────────┬───────────┘
                ▼
       ┌────────────────┐
       │  Synthesizer   │  ← LLM merges results
       └────────┬───────┘
                ▼
             Answer
        + Eval Metrics
        + Trace Log
```

## Key Technical Decisions

| Component | Choice | Why |
|-----------|--------|-----|
| **Orchestration** | LangGraph StateGraph | Agentic routing with conditional edges — shows graph-based ML pipeline design |
| **Database** | SQLAlchemy ORM | Proper relational modeling with foreign keys, relationships, and schema introspection |
| **Text-to-SQL** | Custom retriever + layered guardrails | `BaseRetriever` subclass; literal-aware validator, then an SQLite authorizer that makes execution read-only at the engine level, plus a row cap |
| **Embeddings** | Local sentence-transformers (ONNX) | Runs on CPU without PyTorch — wraps ChromaDB's ONNX runtime in a LangChain `Embeddings` interface |
| **Vector Store** | ChromaDB + `RecursiveCharacterTextSplitter` | Intelligent chunking that respects paragraph/sentence boundaries with metadata preservation |
| **Retrieval** | Custom `BaseRetriever` with re-ranking | Oversamples candidates then re-ranks by cosine similarity for better precision |
| **LLM** | Anthropic Claude / Ollama (configurable) | Cloud or local — switch via `RAG_LLM_PROVIDER=ollama` env var |
| **Evaluation** | Custom metrics (no RAGAS dependency) | Context relevance, answer groundedness, SQL validity, retrieval coverage |
| **Tracing** | Custom `BaseCallbackHandler` → JSONL | Logs LLM calls, retriever operations, and latency to a local trace file |

## Project Structure

```
hybrid_rag/
├── config.py              # Settings via env vars (LLM provider, model, chunking, etc.)
├── database.py            # SQLAlchemy ORM models + seed data
├── embeddings.py          # LangChain Embeddings wrapper around ONNX sentence-transformers
├── vector_store.py        # ChromaDB + chunking pipeline + local embeddings
├── retrievers/
│   ├── sql_retriever.py   # Custom BaseRetriever: NL → SQL → validate → execute
│   └── vector_retriever.py# Custom BaseRetriever: semantic search + re-ranking
├── graph.py               # LangGraph StateGraph with conditional routing
├── llm.py                 # LLM factory (Anthropic / Ollama)
├── evaluation.py          # Custom RAG evaluation metrics
├── tracing.py             # Observability callback handler (JSONL traces)
├── pipeline.py            # Wires everything together
├── cli.py                 # CLI interface
└── app.py                 # Streamlit web UI with eval metrics display
```

## Data Sources

### Structured (SQLite via SQLAlchemy)
- **departments** — 4 records (name, budget, head)
- **employees** — 12 records (name, department_id FK, title, salary, hire_date)
- **products** — 7 records (name, category, price, stock)
- **sales** — 15 records (product_id FK, employee_id FK, quantity, total, sale_date)

### Unstructured (ChromaDB with local embeddings)
- 12 source documents → chunked into ~20+ chunks via `RecursiveCharacterTextSplitter`
- Company policies, product docs, engineering practices, sales playbook, etc.
- Embedded locally with all-MiniLM-L6-v2 (384 dimensions, ONNX runtime)

## Setup

```bash
# Install
pip install -e .

# Set your API key (for Anthropic)
export ANTHROPIC_API_KEY="your-key-here"

# Or use Ollama (no API key needed)
export RAG_LLM_PROVIDER=ollama
export RAG_OLLAMA_MODEL=llama3.2
```

### Optional: Ollama support
```bash
pip install -e ".[ollama]"
ollama pull llama3.2
```

## Usage

### CLI
```bash
hybrid-rag                                              # interactive
hybrid-rag "What is the average salary in Engineering?"  # single query
```

### Streamlit Web UI
```bash
streamlit run hybrid_rag/app.py
```

### Python API
```python
from hybrid_rag.pipeline import HybridRAGPipeline

pipeline = HybridRAGPipeline()
result = pipeline.query("What is our remote work policy?")
print(result["route"])   # "vector"
print(result["answer"])  # synthesized answer
```

## Configuration

All settings are configurable via environment variables with the `RAG_` prefix:

| Variable | Default | Description |
|----------|---------|-------------|
| `RAG_LLM_PROVIDER` | `anthropic` | `anthropic` or `ollama` |
| `RAG_ANTHROPIC_MODEL` | `claude-sonnet-4-5-20250929` | Anthropic model ID |
| `RAG_OLLAMA_MODEL` | `llama3.2` | Ollama model name |
| `RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `RAG_CHUNK_SIZE` | `512` | Document chunk size (chars) |
| `RAG_CHUNK_OVERLAP` | `50` | Chunk overlap (chars) |
| `RAG_TOP_K` | `3` | Number of results to retrieve |
| `RAG_SQL_MAX_ROWS` | `100` | Max rows returned from a generated SQL query (extra rows are dropped and flagged as truncated) |
| `RAG_ENABLE_TRACING` | `true` | Enable JSONL trace logging |

## Text-to-SQL Guardrails

LLM-generated SQL is treated as untrusted input and goes through two independent layers:

1. **`validate_sql`** (text check, all dialects) rejects anything that is not a single `SELECT`/`WITH` query: write and admin keywords, comments, stacked statements, unterminated quotes, and file/extension functions. Quoted strings are masked first, so data values like `LIKE '%update%'` or `'O''Brien'` don't cause false rejections and can't hide a second statement.
2. **`SQLRetriever.execute_readonly`** (SQLite) installs a `sqlite3` authorizer for the duration of the query. SQLite consults it while compiling the statement, so only `SELECT`, column reads of the app's own tables, function calls, and recursive CTEs are allowed. Writes, DDL, `ATTACH`, `PRAGMA`, and reads of `sqlite_master` fail even if a query gets past layer 1. The authorizer is removed before the pooled connection is returned.

Results are capped at `RAG_SQL_MAX_ROWS`; when the cap is hit, the document is marked `truncated` so the synthesizer and UI can say the answer is partial.

For non-SQLite backends, layer 2 is a session that is always rolled back. A database role with only `SELECT` grants is the right production control there.

## Example Questions

| Question | Route | What it demonstrates |
|----------|-------|---------------------|
| "What is the average salary in Engineering?" | SQL | Text-to-SQL with aggregation |
| "What is our remote work policy?" | Vector | Semantic search over policy docs |
| "Who are the top salespeople and what's our sales playbook?" | Both | Hybrid retrieval + synthesis |
| "How many products are in each category?" | SQL | GROUP BY query generation |
| "What benefits does the company offer?" | Vector | Policy document retrieval |
| "Describe our incident response and list all engineers" | Both | Cross-source synthesis |

## Running Tests

```bash
pytest              # 75 tests
pytest -v           # verbose output
pytest tests/test_evaluation.py  # just evaluation tests
```
