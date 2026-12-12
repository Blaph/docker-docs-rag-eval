"""CLI: `docrag fetch` e `docrag build`."""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from docrag.chunking import chunk_page
from docrag.ingest import CONTENT_SUBDIR, REPO_URL, fetch_repo, load_pages
from docrag.schemas import ChunkingParams, IngestManifest

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "docker-docs"
OUT_DIR = ROOT / "data" / "processed"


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


def main() -> None:
    parser = argparse.ArgumentParser(prog="docrag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="clona docker/docs (sparse) in data/raw").set_defaults(func=cmd_fetch)
    b = sub.add_parser("build", help="Markdown -> chunks.jsonl + manifest.json")
    b.add_argument("--max-words", type=int, default=220)
    b.add_argument("--min-words", type=int, default=40)
    b.set_defaults(func=cmd_build)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
