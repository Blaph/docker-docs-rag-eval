"""Offline tests for the retrieval metrics and the report files (scripted retriever, no models)."""

import csv
import json

import numpy as np
import pytest
from fakes import make_chunk

from docrag.retrieval import BM25Retriever, Hit
from docrag.retrieval_eval import (
    bootstrap_ci,
    evaluate_retriever,
    format_table,
    run_eval,
    summarize,
    write_outputs,
)
from docrag.schemas import BenchmarkItem


class ScriptedRetriever:
    """Returns a fixed ranking per question text."""

    name = "scripted"

    def __init__(self, rankings: dict[str, list[str]]) -> None:
        self._rankings = rankings

    def search(self, queries: list[str], k: int) -> list[list[Hit]]:
        return [
            [Hit(cid, 1.0 - 0.1 * i) for i, cid in enumerate(self._rankings[q][:k])] for q in queries
        ]


def item(qid: str, question: str, gold: str | None, section: str = "s") -> BenchmarkItem:
    base = {"qid": qid, "question": question, "question_type": "how-to", "section": section,
            "gen_model": "g", "verify_model": "v"}
    if gold:
        return BenchmarkItem(**base, answerable=True, gold_chunk_id=gold, doc_id=gold.split("#")[0])
    return BenchmarkItem(**base, answerable=False, unanswerable_kind="out_of_scope")


CHUNKS = [make_chunk("p1", i, f"text one {i}") for i in range(3)] + [
    make_chunk("p2", i, f"text two {i}") for i in range(3)
]
IDS = [c.chunk_id for c in CHUNKS]  # p1#000 p1#001 p1#002 p2#000 p2#001 p2#002
BY_ID = {c.chunk_id: c for c in CHUNKS}


def test_ranks_and_aggregate_metrics() -> None:
    items = [
        item("q1", "gold first", "p1#000"),  # gold rank 1
        item("q2", "gold third", "p2#001"),  # gold rank 3, page rank 1 (p2#000 is first)
        item("q3", "gold absent", "p1#002"),  # never retrieved, page never retrieved
        item("u1", "no answer", None),
    ]
    ranking = {
        "gold first": ["p1#000", "p2#000", "p2#002"],
        "gold third": ["p2#000", "p1#001", "p2#001"],
        "gold absent": ["p2#000", "p2#001", "p2#002"],
    }
    res = evaluate_retriever(ScriptedRetriever(ranking), items, BY_ID, depth=3)
    assert len(res) == 3  # the unanswerable question is excluded
    assert [r.gold_rank for r in res] == [1, 3, None]
    assert [r.doc_rank for r in res] == [1, 1, None]

    s = summarize(res, (1, 3))
    assert s["n"] == 3
    assert s["recall@1"] == pytest.approx(1 / 3, abs=1e-4)
    assert s["recall@3"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["mrr@10"] == pytest.approx((1 + 1 / 3 + 0) / 3, abs=1e-4)
    assert s["doc_hit@1"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["doc_mrr@10"] == pytest.approx(2 / 3, abs=1e-4)


def test_gold_missing_from_corpus_fails_loudly() -> None:
    with pytest.raises(ValueError, match="different chunking run"):
        evaluate_retriever(ScriptedRetriever({"q": []}), [item("q1", "q", "gone#000")], BY_ID, 3)


def test_bootstrap_ci_is_deterministic_and_brackets_the_mean() -> None:
    vals = np.array([1.0] * 30 + [0.0] * 70)
    lo, hi = bootstrap_ci(vals)
    assert (lo, hi) == tuple(bootstrap_ci(vals))
    assert lo < vals.mean() < hi
    assert bootstrap_ci(np.array([])) == [0.0, 0.0]
    assert bootstrap_ci(np.ones(20)) == [1.0, 1.0]


def test_end_to_end_with_bm25_and_report_files(tmp_path) -> None:
    chunks = [
        make_chunk("net/ports", 0, "Publish container ports with the publish flag on docker run."),
        make_chunk("vol/data", 0, "Persist database data using a named volume."),
        make_chunk("img/multi", 0, "Multi-stage builds keep the final image small."),
    ]
    items = [
        item("q-ans-0001", "How do I publish container ports?", "net/ports#000", "net"),
        item("q-ans-0002", "How to persist database data with a named volume?", "vol/data#000", "vol"),
        item("q-una-0001", "What is the price of Kubernetes?", None, "net"),
    ]
    bm25 = BM25Retriever(chunks)
    report, per_q, audit = run_eval([bm25], items, chunks, ks=(1, 3))
    assert report["bm25"]["overall"]["recall@1"] == 1.0
    assert set(report["bm25"]["by_section"]) == {"net", "vol"}
    assert len(audit) == 1 and len(audit[0]["retrievers"]["bm25"]) == 3

    write_outputs(tmp_path, {"n_chunks": 3}, report, per_q, audit, (1, 3))
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["meta"]["n_chunks"] == 3 and "created_at" in metrics["meta"]
    assert "ci95" in metrics["retrievers"]["bm25"]

    rows = list(csv.DictReader((tmp_path / "metrics.csv").open(encoding="utf-8")))
    assert rows[0]["group_type"] == "overall" and rows[0]["recall@1"] == "1.0"
    assert {r["group"] for r in rows if r["group_type"] == "section"} == {"net", "vol"}

    pq = list(csv.DictReader((tmp_path / "per_question.csv").open(encoding="utf-8")))
    assert [r["qid"] for r in pq] == ["q-ans-0001", "q-ans-0002"]
    audit_rows = (tmp_path / "unanswerable_top3.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(audit_rows[0])["qid"] == "q-una-0001"

    assert "bm25" in format_table(report, (1, 3))
