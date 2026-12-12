# Reference-Free RAG Evaluation & Retrieval Benchmark on Docker Docs

Work in progress. Stato: **Milestone 1 — Setup & Ingestion**.

## Quickstart

```bash
uv sync                 # crea .venv e installa le dipendenze
uv run docrag fetch     # sparse clone di docker/docs -> data/raw/ (solo content/manuals)
uv run docrag build     # Markdown -> data/processed/chunks.jsonl + manifest.json
uv run pytest           # test deterministici (nessuna rete richiesta)
```

## Layout

- `src/docrag/schemas.py` — modelli Pydantic v2 (`DocPage`, `Chunk`, `IngestManifest`)
- `src/docrag/ingest.py` — fetch del repo docs e parsing Markdown + front matter
- `src/docrag/chunking.py` — chunking heading-aware, code-fence-aware
- `src/docrag/cli.py` — comandi `docrag fetch` / `docrag build`
- `data/raw`, `data/processed` — artefatti locali, ignorati da git
