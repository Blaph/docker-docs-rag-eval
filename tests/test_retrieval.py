"""Offline tests for the BM25 / dense retrievers (fake embedder, no model download)."""

import math

import numpy as np
import pytest
from fakes import HashEmbedder, make_chunk

from docrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    Hit,
    bm25_tokens,
    corpus_fingerprint,
    load_or_build_embeddings,
    top_k_indices,
)


def small_corpus():
    return [
        make_chunk("a/network", 0, "Publish a port with the publish flag to expose a container."),
        make_chunk("a/volumes", 0, "Use a named volume to persist database data between runs."),
        make_chunk("a/compose", 0, "Edit docker-compose.yml to define the services of your app."),
        make_chunk("a/build", 0, "Multi-stage builds keep the final image small and clean."),
    ]


# ---------------------------------------------------------------- helpers

def test_top_k_breaks_ties_by_lower_index() -> None:
    scores = np.array([0.5, 0.9, 0.5, 0.9])
    assert top_k_indices(scores, 3).tolist() == [1, 3, 0]
    assert top_k_indices(scores, 99).tolist() == [1, 3, 0, 2]


def test_bm25_tokens_keeps_compounds_and_their_parts() -> None:
    toks = bm25_tokens("Edit docker-compose.yml, then run --rm")
    assert {"docker-compose.yml", "docker", "compose", "yml", "rm"} <= set(toks)
    assert "edit" in toks and "then" in toks


# ---------------------------------------------------------------- BM25

def test_bm25_ranks_the_chunk_with_the_query_terms_first() -> None:
    bm25 = BM25Retriever(small_corpus())
    hits = bm25.search(["how to persist data with a named volume"], 4)[0]
    assert hits[0].chunk_id == "a/volumes#000"
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_bm25_matches_the_textbook_formula_for_a_single_term() -> None:
    chunks = small_corpus()
    bm25 = BM25Retriever(chunks, k1=1.5, b=0.75)
    lengths = [len(bm25_tokens(c.embed_text)) for c in chunks]
    avgdl = sum(lengths) / len(lengths)
    # 'persist' appears once, in chunk 1 only: df=1, tf=1
    idf = math.log(1 + (4 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 * 2.5 / (1 + 1.5 * (1 - 0.75 + 0.75 * lengths[1] / avgdl))
    assert bm25.scores("persist")[1] == pytest.approx(expected)
    assert bm25.scores("persist")[[0, 2, 3]].tolist() == [0.0, 0.0, 0.0]


def test_bm25_unknown_terms_give_zero_scores_and_stable_order() -> None:
    hits = BM25Retriever(small_corpus()).search(["zzzz qqqq"], 4)[0]
    assert all(h.score == 0.0 for h in hits)
    assert [h.chunk_id for h in hits] == [c.chunk_id for c in small_corpus()]


# ---------------------------------------------------------------- dense

class CountingEmbedder(HashEmbedder):
    """HashEmbedder that records how many passages it was asked to embed."""

    def __init__(self) -> None:
        self.doc_calls = 0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.doc_calls += len(texts)
        return super().embed_documents(texts)


def test_dense_retriever_finds_the_chunk_with_the_same_words() -> None:
    chunks = small_corpus()
    emb = HashEmbedder()
    matrix = emb.embed_documents([c.embed_text for c in chunks])
    dense = DenseRetriever(emb, [c.chunk_id for c in chunks], matrix)
    hits = dense.search(["Multi-stage builds keep the final image small"], 2)[0]
    assert hits[0].chunk_id == "a/build#000"
    assert -1.0 <= hits[0].score <= 1.0 + 1e-6


def test_dense_retriever_rejects_mismatched_matrix() -> None:
    with pytest.raises(ValueError):
        DenseRetriever(HashEmbedder(), ["a", "b"], np.zeros((3, 4), dtype=np.float32))


def test_embeddings_cache_is_reused_and_invalidated_on_text_change(tmp_path) -> None:
    chunks = small_corpus()
    emb = CountingEmbedder()
    m1 = load_or_build_embeddings(emb, "fake/model", chunks, tmp_path)
    assert emb.doc_calls == 4 and len(list(tmp_path.glob("*.npy"))) == 1

    m2 = load_or_build_embeddings(emb, "fake/model", chunks, tmp_path)
    assert emb.doc_calls == 4  # cache hit: nothing re-embedded
    assert np.array_equal(m1, m2)

    changed = [*chunks[:3], make_chunk("a/build", 0, "A completely different text now.")]
    load_or_build_embeddings(emb, "fake/model", changed, tmp_path)
    assert emb.doc_calls == 8  # different fingerprint -> recomputed
    assert len(list(tmp_path.glob("*.npy"))) == 2


def test_no_cache_flag_recomputes_and_writes_nothing(tmp_path) -> None:
    emb = CountingEmbedder()
    load_or_build_embeddings(emb, "fake/model", small_corpus(), tmp_path, use_cache=False)
    load_or_build_embeddings(emb, "fake/model", small_corpus(), tmp_path, use_cache=False)
    assert emb.doc_calls == 8 and not list(tmp_path.glob("*.npy"))


def test_fingerprint_depends_on_model_and_texts() -> None:
    assert corpus_fingerprint("m", ["a", "b"]) == corpus_fingerprint("m", ["a", "b"])
    assert corpus_fingerprint("m", ["a", "b"]) != corpus_fingerprint("m2", ["a", "b"])
    assert corpus_fingerprint("m", ["a", "b"]) != corpus_fingerprint("m", ["ab"])


def test_hit_is_a_plain_value_object() -> None:
    assert Hit("x#000", 0.5) == Hit("x#000", 0.5)
