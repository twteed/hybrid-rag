# Hybrid RAG: Text-to-SQL + Vector Search

A hybrid Retrieval-Augmented Generation system that routes queries to either a **SQL database** (structured data), a **vector store** (unstructured documents), or **both**, then synthesizes a unified answer using Claude.

## Architecture

```
User Question
      │
      ▼
┌─────────────┐
│ Query Router │  ← Claude classifies: sql / vector / both
└──────┬──────┘
       │
  ┌────┴────┐
  ▼         ▼
┌─────┐  ┌────────┐
│ SQL │  │ Vector │
│ DB  │  │ Store  │
└──┬──┘  └───┬────┘
   │         │
   ▼         ▼
┌─────────────────┐
│   Synthesizer   │  ← Claude merges results into a unified answer
└────────┬────────┘
         ▼
      Answer
```

## Data Sources

### Structured (SQLite)
- **employees** — 12 records (name, department, title, salary, hire date)
- **departments** — 4 records (name, budget, head)
- **products** — 7 records (name, category, price, stock)
- **sales** — 15 records (product, employee, quantity, total, date)

### Unstructured (ChromaDB)
- Company policies (remote work, PTO, benefits)
- Product descriptions (CloudSync Pro, DataVault, SecureNet, etc.)
- Process documents (engineering practices, sales playbook, marketing strategy)
- Culture documents (mission, values, onboarding)

## Setup

```bash
# Install dependencies
pip install -e .

# Set your Anthropic API key
export ANTHROPIC_API_KEY="your-key-here"
```

## Usage

### CLI
```bash
# Interactive mode
hybrid-rag

# Single question
hybrid-rag "What is the average salary in Engineering?"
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
print(result["answer"])
```

## Example Questions

| Question | Route |
|----------|-------|
| "What is the average salary in Engineering?" | SQL |
| "What is our remote work policy?" | Vector |
| "List all engineers and describe engineering best practices" | Both |
| "How many products are in each category?" | SQL |
| "What benefits does the company offer?" | Vector |
| "Who are the top salespeople, and what's our sales playbook?" | Both |

## Running Tests

```bash
pytest
```
