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

## Limiti di Milestone 2

Il benchmark è dimostrativo: serve a misurare retrieval e groundedness in modo confrontabile, non a produrre un punteggio assoluto.

- **Gold a un solo chunk.** Ogni answerable punta a un chunk. Altri chunk potrebbero rispondere: le metriche per chunk sono quindi più severe del reale. Salviamo anche `doc_id`, per misurare il retrieval a livello di pagina.
- **Unanswerable verificate solo sul chunk di origine.** Una domanda "senza risposta" potrebbe essere risposta in un'altra pagina. Lo controlliamo a campione con il retriever in Milestone 3.
- **Verificatore imperfetto.** `gpt-4o-mini` scarta più domande di quanto sarebbe ideale e, in alcuni casi, approva domande la cui risposta non è nel chunk. Il controllo manuale ha trovato entrambi i tipi di errore; non li abbiamo eliminati tutti.
- **Soglie scelte a mano.** La soglia di specificity (0,30 con `all-MiniLM-L6-v2`) e la soglia di duplicato (0,90) non sono state ottimizzate su dati esterni.
- **Filtro di specificity separato dal retrieval.** Il filtro usa un embedder diverso da `bge-small-en-v1.5`, che sarà il dense retriever, per evitare circolarità.
- **Fuori tema.** Le domande off-topic (Kubernetes, Podman e simili) testano l'abstention in un caso facile. Vanno riportate separate dalle altre unanswerable.
- **Rumore nel corpus.** Le pagine di release storiche (`previous-versions`, `release-notes`, `retired`) e i chunk senza prosa (solo codice, indici, tabelle) non sono usati come fonti.
