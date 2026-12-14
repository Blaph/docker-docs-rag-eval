"""Retrieval metrics against the Milestone 2 benchmark (answerable questions only).

Metrics (all per question, then averaged):
- recall@k   : 1 if the gold chunk is in the top-k, else 0. With ONE gold chunk per question this
               is also the hit rate.
- mrr@10     : 1/rank of the gold chunk if rank <= 10, else 0.
- doc_hit@k  : 1 if ANY of the top-k chunks belongs to the gold page (more lenient: another chunk
               of the right page probably leads the reader to the answer).
- doc_mrr@10 : like mrr@10 but on the first chunk coming from the gold page.

Unanswerable questions have no gold chunk, so they are excluded from the metrics. We only dump
their top-3 hits (+ scores) for the manual audit planned in the final checklist.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from docrag.retrieval import Retriever
from docrag.schemas import BenchmarkItem, Chunk

DEFAULT_KS = (1, 3, 5, 10, 20)
MRR_K = 10
N_BOOT = 1000
BOOT_SEED = 0


@dataclass(frozen=True)
class QuestionResult:
    qid: str
    section: str
    question_type: str
    gold_chunk_id: str
    gold_rank: int | None  # 1-based rank of the gold chunk; None if outside the retrieved depth
    doc_rank: int | None  # 1-based rank of the first chunk from the gold page
    top1_chunk_id: str
    top1_score: float


def evaluate_retriever(
    retriever: Retriever, items: list[BenchmarkItem], chunk_by_id: dict[str, Chunk], depth: int
) -> list[QuestionResult]:
    answerable = [it for it in items if it.answerable]
    missing = sorted({it.gold_chunk_id for it in answerable if it.gold_chunk_id not in chunk_by_id})
    if missing:
        raise ValueError(
            f"{len(missing)} gold chunk ids are not in chunks.jsonl (e.g. {missing[:3]}): "
            "the benchmark was built on a different chunking run; regenerate it or rebuild chunks."
        )
    all_hits = retriever.search([it.question for it in answerable], depth)
    results = []
    for it, hits in zip(answerable, all_hits, strict=True):
        gold_doc = chunk_by_id[it.gold_chunk_id].doc_id
        gold_rank = next((r for r, h in enumerate(hits, 1) if h.chunk_id == it.gold_chunk_id), None)
        doc_rank = next(
            (r for r, h in enumerate(hits, 1) if chunk_by_id[h.chunk_id].doc_id == gold_doc), None
        )
        results.append(
            QuestionResult(
                qid=it.qid, section=it.section, question_type=it.question_type,
                gold_chunk_id=it.gold_chunk_id, gold_rank=gold_rank, doc_rank=doc_rank,
                top1_chunk_id=hits[0].chunk_id if hits else "",
                top1_score=hits[0].score if hits else 0.0,
            )
        )
    return results


def metric_arrays(results: list[QuestionResult], ks: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Per-question 0/1 (or reciprocal-rank) values for every metric."""

    def hit(rank: int | None, k: int) -> float:
        return float(rank is not None and rank <= k)

    def rr(rank: int | None) -> float:
        return 1.0 / rank if rank is not None and rank <= MRR_K else 0.0

    out: dict[str, np.ndarray] = {}
    for k in ks:
        out[f"recall@{k}"] = np.array([hit(r.gold_rank, k) for r in results])
    out[f"mrr@{MRR_K}"] = np.array([rr(r.gold_rank) for r in results])
    for k in ks:
        out[f"doc_hit@{k}"] = np.array([hit(r.doc_rank, k) for r in results])
    out[f"doc_mrr@{MRR_K}"] = np.array([rr(r.doc_rank) for r in results])
    return out


def summarize(results: list[QuestionResult], ks: tuple[int, ...]) -> dict[str, float | int]:
    row: dict[str, float | int] = {"n": len(results)}
    for name, arr in metric_arrays(results, ks).items():
        row[name] = round(float(arr.mean()), 4) if len(arr) else 0.0
    return row


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> list[float]:
    """95% percentile bootstrap CI of the mean: resample the questions with replacement."""
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def report_for(results: list[QuestionResult], ks: tuple[int, ...]) -> dict:
    def group(attr: str) -> dict[str, dict]:
        keys = sorted({getattr(r, attr) for r in results})
        return {k: summarize([r for r in results if getattr(r, attr) == k], ks) for k in keys}

    return {
        "overall": summarize(results, ks),
        "ci95": {name: bootstrap_ci(arr) for name, arr in metric_arrays(results, ks).items()},
        "by_section": group("section"),
        "by_question_type": group("question_type"),
    }


def unanswerable_audit(
    retrievers: list[Retriever], items: list[BenchmarkItem], chunk_by_id: dict[str, Chunk], top: int = 3
) -> list[dict]:
    """Top-`top` hits per retriever for every unanswerable question (manual audit + abstention)."""
    una = [it for it in items if not it.answerable]
    rows: list[dict] = [
        {"qid": it.qid, "question": it.question, "unanswerable_kind": it.unanswerable_kind,
         "retrievers": {}}
        for it in una
    ]
    for ret in retrievers:
        for row, hits in zip(rows, ret.search([it.question for it in una], top), strict=True):
            row["retrievers"][ret.name] = [
                {"chunk_id": h.chunk_id, "score": round(h.score, 4),
                 "title": chunk_by_id[h.chunk_id].title, "url": chunk_by_id[h.chunk_id].url,
                 "snippet": " ".join(chunk_by_id[h.chunk_id].text.split())[:240]}
                for h in hits
            ]
    return rows


def run_eval(
    retrievers: list[Retriever],
    items: list[BenchmarkItem],
    chunks: list[Chunk],
    ks: tuple[int, ...] = DEFAULT_KS,
) -> tuple[dict, dict[str, list[QuestionResult]], list[dict]]:
    """Evaluate every retriever; return (report, per-question results, unanswerable audit)."""
    chunk_by_id = {c.chunk_id: c for c in chunks}
    depth = max(max(ks), MRR_K)
    per_q = {r.name: evaluate_retriever(r, items, chunk_by_id, depth) for r in retrievers}
    report = {name: report_for(res, ks) for name, res in per_q.items()}
    return report, per_q, unanswerable_audit(retrievers, items, chunk_by_id)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_outputs(
    out_dir: Path,
    meta: dict,
    report: dict,
    per_q: dict[str, list[QuestionResult]],
    audit: list[dict],
    ks: tuple[int, ...],
) -> None:
    """metrics.json (full), metrics.csv (flat table), per_question.csv, unanswerable_top3.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "created_at": datetime.now(UTC).isoformat(timespec="seconds")}
    (out_dir / "metrics.json").write_text(
        json.dumps({"meta": meta, "retrievers": report}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    metric_names = list(next(iter(report.values()))["overall"]) if report else ["n"]
    with (out_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["retriever", "group_type", "group", *metric_names])
        for name, rep in report.items():
            w.writerow([name, "overall", "all", *(rep["overall"][m] for m in metric_names)])
            for gtype, key in (("section", "by_section"), ("question_type", "by_question_type")):
                for g, row in rep[key].items():
                    w.writerow([name, gtype, g, *(row[m] for m in metric_names)])

    with (out_dir / "per_question.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        fields = list(QuestionResult.__dataclass_fields__)
        w.writerow(["retriever", *fields])
        for name, results in per_q.items():
            for r in results:
                d = asdict(r)
                w.writerow([name, *("" if d[k] is None else d[k] for k in fields)])

    with (out_dir / "unanswerable_top3.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in audit:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def format_table(report: dict, ks: tuple[int, ...]) -> str:
    """Compact console table: the headline numbers per retriever."""
    cols = [f"recall@{k}" for k in ks] + [f"mrr@{MRR_K}", "doc_hit@5", f"doc_mrr@{MRR_K}"]
    cols = [c for c in cols if c in next(iter(report.values()))["overall"]]
    lines = ["retriever  " + "  ".join(f"{c:>9}" for c in cols)]
    for name, rep in report.items():
        lines.append(f"{name:<10} " + "  ".join(f"{rep['overall'][c]:>9.3f}" for c in cols))
    return "\n".join(lines)
