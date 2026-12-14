"""CLI: `docrag fetch`, `build`, `gen-questions`, `eval-retrieval`."""

from __future__ import annotations

import argparse
import os
import statistics
from collections import Counter
from pathlib import Path

from docrag.chunking import chunk_page
from docrag.ingest import CONTENT_SUBDIR, REPO_URL, fetch_repo, load_pages
from docrag.retrieval import DEFAULT_DENSE_MODEL
from docrag.retrieval_eval import DEFAULT_KS
from docrag.schemas import ChunkingParams, GenConfig, IngestManifest

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "docker-docs"
OUT_DIR = ROOT / "data" / "processed"
BENCH_DIR = ROOT / "data" / "benchmark"


def cmd_fetch(_: argparse.Namespace) -> None:
    sha = fetch_repo(RAW_DIR)
    print(f"OK: docker/docs @ {sha[:10]} in {RAW_DIR}")


def cmd_build(args: argparse.Namespace) -> None:
    params = ChunkingParams(max_words=args.max_words, min_words=args.min_words)
    pages = load_pages(RAW_DIR)
    chunks = [c for p in pages for c in chunk_page(p, params)]

    import subprocess

    sha = subprocess.run(
        ["git", "-C", str(RAW_DIR), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "chunks.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")
    manifest = IngestManifest(
        source_repo=REPO_URL, commit_sha=sha, content_subdir=CONTENT_SUBDIR,
        n_documents=len(pages), n_chunks=len(chunks), chunking=params,
    )
    (OUT_DIR / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    sizes = [c.n_words for c in chunks]
    print(f"Pagine: {len(pages)} | Chunk: {len(chunks)} | commit {sha[:10]}")
    print(f"Parole/chunk: min={min(sizes)} mediana={int(statistics.median(sizes))} max={max(sizes)}")


def cmd_gen_questions(args: argparse.Namespace) -> None:
    """Build data/benchmark/questions.jsonl (+ generation_log.json, rejected.jsonl)."""
    from docrag.dataset import (
        PROMPT_VERSION,
        build_benchmark,
        load_chunks,
        sample_chunks,
        section_of,
        usable_sources,
        write_jsonl,
    )
    from docrag.llm import CallBudget, LLMError, ResponseCache, load_env, make_llm

    env = {**load_env(ROOT / ".env"), **os.environ}  # real environment variables win over .env
    cfg = GenConfig(
        n_answerable=args.n_answerable,
        n_unanswerable=args.n_unanswerable,
        seed=args.seed,
        oversample=args.oversample,
        max_calls=args.max_calls,
        min_specificity=args.min_specificity,
        dup_threshold=args.dup_threshold,
        gen_model=args.gen_model or env.get("QUESTION_GEN_MODEL", GenConfig().gen_model),
        verify_model=args.verify_model or env.get("QUESTION_VERIFY_MODEL", GenConfig().verify_model),
        embed_model=env.get("FILTER_EMBED_MODEL", GenConfig().embed_model),
    )
    chunks_path = OUT_DIR / "chunks.jsonl"
    if not chunks_path.exists():
        raise SystemExit(f"{chunks_path} not found: run `uv run docrag build` first")
    chunks = load_chunks(chunks_path)
    manifest_path = OUT_DIR / "manifest.json"
    sha = IngestManifest.model_validate_json(manifest_path.read_text(encoding="utf-8")).commit_sha \
        if manifest_path.exists() else None

    if args.dry_run:  # no API key, no model download: just show what would be sampled
        pool = sample_chunks(
            usable_sources(chunks, cfg), int(cfg.n_answerable * cfg.oversample), seed=cfg.seed,
            min_words=cfg.min_chunk_words, max_per_page=cfg.max_per_page,
        )
        counts = Counter(section_of(c.doc_id) for c in pool)
        print(f"DRY RUN | corpus {len(chunks)} chunks | candidates for answerable: {len(pool)}")
        for section, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"  {section:<28} {n}")
        print(f"Worst-case LLM calls: ~{2 * (len(pool) + int(cfg.n_unanswerable * cfg.oversample))}"
              f" (cap: {cfg.max_calls})")
        return

    from docrag.embeddings import load_embedder

    budget = CallBudget(cfg.max_calls)
    cache = ResponseCache(BENCH_DIR / ".cache" / "llm_calls.jsonl")  # git-ignored by `.cache/`
    try:
        gen = make_llm(cfg.gen_model, env, budget, temperature=cfg.gen_temperature, cache=cache)
        verify = make_llm(cfg.verify_model, env, budget, temperature=cfg.verify_temperature, cache=cache)
    except LLMError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"Loading filter embedder {cfg.embed_model} (first run downloads ~90 MB)...")
    embedder = load_embedder(cfg.embed_model)
    print(f"Generating with {cfg.gen_model}, verifying with {cfg.verify_model} (prompts {PROMPT_VERSION})")
    try:
        result = build_benchmark(
            chunks, gen, verify, embedder, cfg, budget, corpus_commit_sha=sha, progress=print
        )
    except LLMError as exc:
        raise SystemExit(f"LLM error: {exc}") from exc

    write_jsonl(BENCH_DIR / "questions.jsonl", result.items)
    write_jsonl(BENCH_DIR / "rejected.jsonl", result.rejected)
    (BENCH_DIR / "generation_log.json").write_text(
        result.log.model_dump_json(indent=2), encoding="utf-8"
    )
    log = result.log
    print(f"Accepted: {log.n_accepted} | calls used: {log.calls_used}/{cfg.max_calls}")
    print(f"Rejections: {log.rejections}")
    print(f"Specificity (answerable): {log.specificity_stats}")
    if log.stopped_by_budget:
        print("WARNING: call budget exhausted, the benchmark is partial. Re-run (cached calls are free).")
    print(f"Written to {BENCH_DIR}")


def cmd_eval_retrieval(args: argparse.Namespace) -> None:
    """Evaluate BM25 and/or dense retrieval on the answerable benchmark questions."""
    from docrag.dataset import load_benchmark, load_chunks
    from docrag.retrieval import BM25Retriever, DenseRetriever, load_or_build_embeddings
    from docrag.retrieval_eval import MRR_K, file_sha256, format_table, run_eval, write_outputs

    chunks_path, bench_path = OUT_DIR / "chunks.jsonl", BENCH_DIR / "questions.jsonl"
    for path, hint in ((chunks_path, "docrag build"), (bench_path, "docrag gen-questions")):
        if not path.exists():
            raise SystemExit(f"{path} not found: run `uv run {hint}` first")
    chunks, items = load_chunks(chunks_path), load_benchmark(bench_path)
    ks = tuple(sorted(set(args.ks)))

    retrievers: list = []
    if "bm25" in args.retrievers:
        retrievers.append(BM25Retriever(chunks))
    if "dense" in args.retrievers:
        from docrag.embeddings import load_embedder

        print(f"Loading {args.embed_model} (first run downloads ~130 MB)...")
        embedder = load_embedder(args.embed_model)
        matrix = load_or_build_embeddings(
            embedder, args.embed_model, chunks, OUT_DIR / "embeddings",
            use_cache=not args.no_cache, progress=print,
        )
        retrievers.append(DenseRetriever(embedder, [c.chunk_id for c in chunks], matrix))

    report, per_q, audit = run_eval(retrievers, items, chunks, ks)
    manifest_path = OUT_DIR / "manifest.json"
    sha = IngestManifest.model_validate_json(manifest_path.read_text(encoding="utf-8")).commit_sha \
        if manifest_path.exists() else None
    meta = {
        "corpus_commit_sha": sha,
        "n_chunks": len(chunks),
        "benchmark_sha256": file_sha256(bench_path),
        "n_answerable": sum(it.answerable for it in items),
        "n_unanswerable": sum(not it.answerable for it in items),
        "ks": list(ks),
        "mrr_k": MRR_K,
        "retrievers": args.retrievers,
        "dense_model": args.embed_model if "dense" in args.retrievers else None,
        "bm25_params": {"k1": 1.5, "b": 0.75},
    }
    write_outputs(Path(args.out_dir), meta, report, per_q, audit, ks)
    print(format_table(report, ks))
    print(f"Written to {args.out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="docrag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="clona docker/docs (sparse) in data/raw").set_defaults(func=cmd_fetch)
    b = sub.add_parser("build", help="Markdown -> chunks.jsonl + manifest.json")
    b.add_argument("--max-words", type=int, default=220)
    b.add_argument("--min-words", type=int, default=40)
    b.set_defaults(func=cmd_build)
    g = sub.add_parser("gen-questions", help="chunks.jsonl -> data/benchmark/questions.jsonl")
    defaults = GenConfig()
    g.add_argument("--n-answerable", type=int, default=defaults.n_answerable)
    g.add_argument("--n-unanswerable", type=int, default=defaults.n_unanswerable)
    g.add_argument("--seed", type=int, default=defaults.seed)
    g.add_argument("--oversample", type=float, default=defaults.oversample)
    g.add_argument("--max-calls", type=int, default=defaults.max_calls)
    g.add_argument("--min-specificity", type=float, default=defaults.min_specificity)
    g.add_argument("--dup-threshold", type=float, default=defaults.dup_threshold)
    g.add_argument("--gen-model", default=None, help="default: QUESTION_GEN_MODEL from .env")
    g.add_argument("--verify-model", default=None, help="default: QUESTION_VERIFY_MODEL from .env")
    g.add_argument("--dry-run", action="store_true", help="show the sampling plan, no API calls")
    g.set_defaults(func=cmd_gen_questions)
    r = sub.add_parser("eval-retrieval", help="Recall@k / MRR of BM25 and dense on the benchmark")
    r.add_argument("--retrievers", nargs="+", choices=["bm25", "dense"], default=["bm25", "dense"])
    r.add_argument("--ks", nargs="+", type=int, default=list(DEFAULT_KS))
    r.add_argument("--embed-model", default=DEFAULT_DENSE_MODEL)
    r.add_argument("--out-dir", default=str(ROOT / "results" / "m3_retrieval"))
    r.add_argument("--no-cache", action="store_true", help="recompute chunk embeddings")
    r.set_defaults(func=cmd_eval_retrieval)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
