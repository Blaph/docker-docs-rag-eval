# CLAUDE.md — regole operative del progetto

Progetto: **Reference-Free RAG Evaluation & Retrieval Benchmark on Docker Docs**
(repo portfolio pubblico per la candidatura Research Engineer, Applied AI @ Kapa.ai).

## Pilastri tecnici
1. Valutazione *reference-free* di un sistema RAG (nessuna risposta ground-truth umana).
2. Benchmark di dominio costruito da zero sulle Docker Docs ufficiali.
3. Confronto controllato: BM25 vs Dense vs Hybrid (RRF) + Cross-Encoder rerank.
4. Groundedness stretta, citazioni inline, abstention (rifiutare se il contesto non basta).

## Vincoli hardware / stack
- 16 GB RAM totali: modelli leggeri. Embeddings `BAAI/bge-small-en-v1.5`; reranker
  `cross-encoder/ms-marco-MiniLM-L-6-v2` (o `BAAI/bge-reranker-base`); indice FAISS CPU o NumPy.
- Scheda grafica dedicata `nVidia GeForce RTX 3050 Laptop` con circa 8 GB dedicati 
- Generator e Judge: API cloud (`gpt-4o-mini` / `claude-haiku-4-5`) via `.env`; Ollama opzionale.
- **NO LangChain, NO LlamaIndex**: Python idiomatico e trasparente.
- Tooling: `uv` + `pyproject.toml`, Pydantic v2, artefatti JSON/CSV, `pytest` deterministici.

## Workflow (OBBLIGATORIO)
- Milestone piccole: Setup/Ingestion -> Dataset -> Dense -> Hybrid+Rerank -> Eval+Pytest -> Error analysis/Docs.
- Non passare alla milestone successiva senza via libera esplicito.
- Scrivi in inglese i commenti all'interno del codice ogni volta che li aggiungi
- A fine milestone: fermarsi e dare i comandi `git status`, `git add`, `git commit` con messaggi realistici e in inglese.
- **MAI** eseguire `git commit` / `git push`. **MAI** aggiungere trailer `Co-Authored-By` o `Claude-Session`.
- Mai committare `.env`, chiavi API, cache modelli, dati raw pesanti (`.gitignore` rigoroso).
- Utilizza il modello `Opus` ogniqualvolta devi confrontare fonti (per esempio la documentazione dentro `docker.docs`); `Sonnet` quando devi spiegarmi i "Cosa", i "Come" e i "Perché" o riassumere le informazioni per farmele avere

## Stile didattico (OBBLIGATORIO)
- Rispondere sempre in **italiano**, termini tecnici in inglese.
- L'utente costruisce una pipeline RAG per la prima volta. Prima e dopo ogni step spiegare:
  **COSA** usiamo (includi anche una spiegazione in ELI5), **COME** lo usiamo (comandi, file, output atteso), **PERCHÉ** (trade-off + come spiegarlo in un colloquio tecnico con Kapa.ai). Includi una spiegazione ELI5 di tutto e solo dopo, fanne una più tecnica
- *Zero-Assumptions Depth*: per ogni tool/libreria/concetto introdotto, un bullet in italiano semplice:
  cos'è, come funziona nel nostro codice, perché batte le alternative.
- Non over-engineerare: chiarezza, riproducibilità, error analysis solida.
