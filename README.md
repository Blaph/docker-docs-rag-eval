# Reference-Free RAG Evaluation & Retrieval Benchmark on Docker Docs

Work in progress. Stato: **Milestone 2 — Dataset benchmark** (dopo Setup & Ingestion).

## Quickstart

```bash
uv sync                 # crea .venv e installa le dipendenze
uv run docrag fetch     # sparse clone di docker/docs -> data/raw/ (solo content/manuals)
uv run docrag build     # Markdown -> data/processed/chunks.jsonl + manifest.json
uv run docrag gen-questions --dry-run   # mostra il piano di campionamento (nessuna API)
uv run docrag gen-questions             # genera data/benchmark/questions.jsonl (richiede .env)
uv run pytest           # test deterministici (nessuna rete richiesta)
```

## Layout

- `src/docrag/schemas.py` — modelli Pydantic v2 (`DocPage`, `Chunk`, `IngestManifest`)
- `src/docrag/ingest.py` — fetch del repo docs e parsing Markdown + front matter
- `src/docrag/chunking.py` — chunking heading-aware, code-fence-aware
- `src/docrag/llm.py` — layer LLM minimale (`complete(prompt)`), OpenAI/Anthropic via HTTPS, budget e cache
- `src/docrag/embeddings.py` — wrapper di `bge-small-en-v1.5` (CPU) dietro un'interfaccia sostituibile nei test
- `src/docrag/dataset.py` — sampling stratificato, generazione, filtri, verifica, log
- `src/docrag/cli.py` — comandi `docrag fetch` / `build` / `gen-questions`
- `data/benchmark/` — `questions.jsonl`, `generation_log.json`, `rejected.jsonl` (committabili)
- `data/raw`, `data/processed` — artefatti locali, ignorati da git
