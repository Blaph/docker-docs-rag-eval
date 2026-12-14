"""Retrievers for Milestone 3: a lexical baseline (BM25) and a dense baseline (bge-small).

Both index the same text (`Chunk.embed_text`: page title + heading path + body) and expose the
same `search()` method, so the evaluation code never needs to know which one it is talking to.
No FAISS and no external BM25 package: with ~7k chunks x 384 dims a NumPy matrix product is
instant, and writing BM25 by hand (~40 lines) keeps the formula visible and testable.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from docrag.embeddings import Embedder
from docrag.schemas import Chunk

DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float


class Retriever(Protocol):
    name: str

    def search(self, queries: list[str], k: int) -> list[list[Hit]]:
        """For each query, the k best chunks, best first."""
        ...


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores, best first. Ties go to the lower index (deterministic)."""
    return np.argsort(-scores, kind="stable")[: min(k, scores.shape[0])]


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

# A "word" is letters/digits/underscore, optionally glued by '-' or '.' (docker-compose.yml,
# --network, 3.8). Compounds are kept AND split, so both "docker-compose" and "compose" match.
_TOKEN_RE = re.compile(r"[a-z0-9_]+(?:[-.][a-z0-9_]+)*")


def bm25_tokens(text: str) -> list[str]:
    """Lowercase tokens; compounds like 'docker-compose.yml' also emit their parts.

    Deliberately no stemming and no stopword list: BM25's IDF already down-weights frequent
    words, and keeping the baseline simple makes it easier to explain.
    """
    out: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        out.append(tok)
        if "-" in tok or "." in tok:
            out.extend(p for p in re.split(r"[-.]", tok) if p)
    return out


class BM25Retriever:
    """Okapi BM25 with the non-negative Lucene-style IDF: log(1 + (N - df + 0.5) / (df + 0.5))."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._ids = [c.chunk_id for c in chunks]
        n = len(chunks)
        lengths = np.zeros(n, dtype=np.float64)
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for i, chunk in enumerate(chunks):
            toks = bm25_tokens(chunk.embed_text)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                docs, tfs = postings.setdefault(term, ([], []))
                docs.append(i)
                tfs.append(tf)
        avgdl = float(lengths.mean()) if n else 1.0
        # k1 * (1 - b + b * len / avgdl): the length-normalisation term, one value per chunk
        self._norm = k1 * (1.0 - b + b * lengths / (avgdl or 1.0))
        self._index: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, (docs, tfs) in postings.items():
            df = len(docs)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            self._index[term] = (np.array(docs), np.array(tfs, dtype=np.float64), idf)

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self._ids), dtype=np.float64)
        # Query term frequency is ignored (each distinct term counts once), as in most BM25 setups.
        for term in dict.fromkeys(bm25_tokens(query)):
            entry = self._index.get(term)
            if entry is None:
                continue
            docs, tf, idf = entry
            scores[docs] += idf * tf * (self.k1 + 1.0) / (tf + self._norm[docs])
        return scores

    def search(self, queries: list[str], k: int) -> list[list[Hit]]:
        results = []
        for q in queries:
            s = self.scores(q)
            results.append([Hit(self._ids[i], float(s[i])) for i in top_k_indices(s, k)])
        return results


# ---------------------------------------------------------------------------
# Dense
# ---------------------------------------------------------------------------


def corpus_fingerprint(model_name: str, texts: list[str]) -> str:
    """Hash of (model, every indexed text): the embeddings cache is valid only if it matches."""
    h = hashlib.sha256(model_name.encode("utf-8"))
    for t in texts:
        h.update(b"\x00")
        h.update(t.encode("utf-8"))
    return h.hexdigest()


def embed_corpus(
    embedder: Embedder,
    texts: list[str],
    batch_size: int = 256,
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Embed all passages in slices, so a long run prints progress instead of staying silent."""
    parts = []
    for start in range(0, len(texts), batch_size):
        parts.append(embedder.embed_documents(texts[start : start + batch_size]))
        if progress:
            progress(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)} chunks")
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, 0), dtype=np.float32)


def load_or_build_embeddings(
    embedder: Embedder,
    model_name: str,
    chunks: list[Chunk],
    cache_dir: Path,
    *,
    use_cache: bool = True,
    progress: Callable[[str], None] | None = None,
) -> np.ndarray:
    """Chunk embeddings from the on-disk cache, or computed and saved (git-ignored *.npy)."""
    texts = [c.embed_text for c in chunks]
    fp = corpus_fingerprint(model_name, texts)
    path = cache_dir / f"{model_name.replace('/', '_')}-{fp[:12]}.npy"
    if use_cache and path.exists():
        cached = np.load(path)
        if cached.shape[0] == len(chunks):
            if progress:
                progress(f"  embeddings cache hit: {path.name}")
            return cached.astype(np.float32, copy=False)
    matrix = embed_corpus(embedder, texts, progress=progress)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npy")  # write-then-rename: no half-written cache
        np.save(tmp, matrix)
        os.replace(tmp, path)
    return matrix


class DenseRetriever:
    """Exact cosine search: embeddings are unit-norm, so cosine == dot product."""

    name = "dense"

    def __init__(self, embedder: Embedder, chunk_ids: list[str], matrix: np.ndarray) -> None:
        if matrix.shape[0] != len(chunk_ids):
            raise ValueError(f"{matrix.shape[0]} embeddings for {len(chunk_ids)} chunks")
        self._embedder = embedder
        self._ids = chunk_ids
        self._matrix = matrix

    def search(self, queries: list[str], k: int) -> list[list[Hit]]:
        q = self._embedder.embed_queries(queries)
        sims = q @ self._matrix.T  # (n_queries, n_chunks)
        return [
            [Hit(self._ids[i], float(row[i])) for i in top_k_indices(row, k)] for row in sims
        ]
