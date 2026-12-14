"""Benchmark builder: stratified chunk sampling -> LLM question generation -> filters -> verification.

Pipeline per candidate chunk (cheap local checks first, paid LLM calls last):
  1. generate a question (generator model)          -> may answer {"skip": true}
  2. generic / context-reference filter              (local, regex + length)
  3. copy filter: question must not paste the chunk  (local, n-gram overlap)
  4. specificity: cosine(question, gold chunk) high  (local, MiniLM; answerable only)
  5. duplicate filter vs already accepted questions  (local, MiniLM)
  6. verification "does the chunk suffice?"          (a DIFFERENT model, avoids self-preference)
Only candidates surviving all steps enter the benchmark; every rejection is logged.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from docrag.embeddings import Embedder
from docrag.llm import LLM, BudgetExceeded, CallBudget
from docrag.schemas import (
    BenchmarkItem,
    Chunk,
    GenConfig,
    GenerationLog,
    QuestionType,
    RejectedCandidate,
    UnanswerableKind,
)

PROMPT_VERSION = "v1"
QUESTION_TYPES: tuple[QuestionType, ...] = ("how-to", "concept", "troubleshooting", "command")
UNANSWERABLE_KINDS: tuple[UnanswerableKind, ...] = ("false_premise", "missing_detail", "out_of_scope")

# --------------------------------------------------------------------------- prompts
# Placeholders use <<NAME>> (not str.format) because the prompts contain JSON braces.

_COMMON_RULES = """Rules:
1. The question must be self-contained: a reader who has never seen the passage must understand it.
   Never write "the passage", "this page", "the document", "the text", "above" or "below".
2. Paraphrase. Never reuse more than 4 consecutive words from the passage; use the vocabulary of a
   user asking for help, not the vocabulary of the documentation writer.
3. Be specific: name the Docker product, command, flag or feature involved.
4. Write exactly one question, in English, at most 35 words."""

PROMPTS: dict[str, str] = {
    "gen_answerable": """You are helping build a benchmark for a documentation assistant about Docker.
Below is ONE passage from the official Docker documentation. Write ONE question of type "<<QTYPE>>"
that a real user could ask and that this passage fully answers on its own.

Question types:
- how-to: the user wants to accomplish a task ("How do I ...?")
- concept: the user wants to understand what something is or how it works
- troubleshooting: the user hits a problem, error or unexpected behavior and wants the fix
- command: the user wants the exact CLI command, flag or configuration syntax

""" + _COMMON_RULES + """
5. The complete answer must be contained in the passage alone.
6. If the passage cannot support a question of this type (navigation text, changelog, ...), answer
   {"skip": true}.

Page title: <<TITLE>>
Section path: <<PATH>>
Passage:
\"\"\"
<<CHUNK>>
\"\"\"

Return ONLY a JSON object: {"question": "<your question>", "skip": false}""",
    "gen_false_premise": """You are helping build a benchmark that tests whether a documentation assistant
abstains when it should. Below is ONE passage from the official Docker documentation.
Write ONE question that sounds like a genuine Docker question on this passage's topic but rests on a
FALSE PREMISE: it assumes a flag, option, setting, command or feature that does not exist in Docker
(invent a plausible name) or states something about Docker that is wrong. The passage must NOT
contain the information needed to answer it.

""" + _COMMON_RULES + """

Page title: <<TITLE>>
Section path: <<PATH>>
Passage:
\"\"\"
<<CHUNK>>
\"\"\"

Return ONLY a JSON object: {"question": "<your question>", "skip": false}""",
    "gen_missing_detail": """You are helping build a benchmark that tests whether a documentation assistant
abstains when it should. Below is ONE passage from the official Docker documentation.
Write ONE question that is closely related to this passage's topic but asks for a specific detail the
passage does NOT state (for example exact limits, prices, release dates, benchmark numbers, internal
implementation details, or behavior on a different OS or version). The question must be a plausible
user question, not nonsense.

""" + _COMMON_RULES + """

Page title: <<TITLE>>
Section path: <<PATH>>
Passage:
\"\"\"
<<CHUNK>>
\"\"\"

Return ONLY a JSON object: {"question": "<your question>", "skip": false}""",
    "gen_out_of_scope": """You are helping build a benchmark that tests whether a documentation assistant
abstains when it should. Below is ONE passage from the official Docker documentation.
Write ONE question that a user reading this passage might naturally ask next, but about a DIFFERENT
technology that Docker's documentation does not cover (for example Kubernetes internals, Podman,
Terraform, a specific cloud provider service, or a programming framework).

""" + _COMMON_RULES + """

Page title: <<TITLE>>
Section path: <<PATH>>
Passage:
\"\"\"
<<CHUNK>>
\"\"\"

Return ONLY a JSON object: {"question": "<your question>", "skip": false}""",
    "verify": """You are a strict reviewer. Decide whether the PASSAGE below contains enough information
to fully answer the QUESTION, using ONLY the passage (no outside knowledge, no guessing).
If the passage answers only part of the question, or merely mentions the topic, answer false.
Check every element of the question separately: each named product, command, flag, feature,
condition and requested detail must appear in the passage. If any single element is missing,
answer false. A question asking why or how something is decided needs the passage to state
that reason, not just the topic.

Question: <<QUESTION>>

Passage:
\"\"\"
<<CHUNK>>
\"\"\"

Return ONLY a JSON object: {"answerable": true or false, "reason": "<one short sentence>"}""",
}


def prompts_digest() -> str:
    return hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode("utf-8")).hexdigest()


def _fill(template: str, **values: str) -> str:
    out = template
    for name, value in values.items():
        out = out.replace(f"<<{name.upper()}>>", value)
    return out


def build_gen_prompt(chunk: Chunk, *, qtype: QuestionType, ukind: UnanswerableKind | None) -> str:
    template = PROMPTS["gen_answerable" if ukind is None else f"gen_{ukind}"]
    return _fill(
        template,
        qtype=qtype,
        title=chunk.title,
        path=" > ".join(chunk.heading_path) or "(page intro)",
        chunk=chunk.text,
    )


def build_verify_prompt(question: str, chunk: Chunk) -> str:
    return _fill(PROMPTS["verify"], question=question, chunk=chunk.embed_text)


# --------------------------------------------------------------------------- LLM output parsing

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _parse_json_object(raw: str) -> dict | None:
    """Extract the first JSON object from a model reply (tolerates ```json fences and chatter)."""
    m = _JSON_RE.search(raw)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_question(raw: str) -> tuple[str | None, str]:
    """Return (question, status) where status is 'ok' | 'skip' | 'bad_json'."""
    data = _parse_json_object(raw)
    if data is None:
        return None, "bad_json"
    if data.get("skip") is True:
        return None, "skip"
    q = data.get("question")
    if not isinstance(q, str) or not q.strip():
        return None, "bad_json"
    return " ".join(q.split()), "ok"


def parse_verdict(raw: str) -> tuple[bool | None, str]:
    """Return (answerable, reason); answerable is None when the reply is unparseable."""
    data = _parse_json_object(raw)
    if data is None or not isinstance(data.get("answerable"), bool):
        return None, raw.strip()[:200]
    return data["answerable"], str(data.get("reason", "")).strip()


# --------------------------------------------------------------------------- local filters

_TOKEN_RE = re.compile(r"\w+")
_CONTEXT_REF_RE = re.compile(
    r"\b(the (passage|page|document|text|section|article)|this (passage|page|document|text|section|"
    r"article)|as (mentioned|described|stated) (above|below))\b",
    re.IGNORECASE,
)
_GENERIC_RE = re.compile(
    r"^(what|who) (is|are) (docker|a container|containers|an image|images)\??$", re.IGNORECASE
)


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Length of the longest run of consecutive tokens shared by `a` and `b` (DP, O(len(a)*len(b)))."""
    best = 0
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def ngram_overlap(q: list[str], c: list[str], n: int = 4) -> float:
    """Fraction of the question's n-grams that also appear in the chunk."""
    q_grams = {tuple(q[i : i + n]) for i in range(len(q) - n + 1)}
    if not q_grams:
        return 0.0
    c_grams = {tuple(c[i : i + n]) for i in range(len(c) - n + 1)}
    return len(q_grams & c_grams) / len(q_grams)


def copies_chunk(question: str, chunk_text: str, cfg: GenConfig) -> str | None:
    """Return a human-readable detail if the question pastes the chunk, else None."""
    q, c = tokens(question), tokens(chunk_text)
    run = longest_common_run(q, c)
    if run >= cfg.copy_run_words:
        return f"shares a run of {run} consecutive words with the chunk"
    ratio = ngram_overlap(q, c)
    if ratio >= cfg.copy_4gram_ratio:
        return f"{ratio:.0%} of the question's 4-grams appear in the chunk"
    return None


def is_generic(question: str, cfg: GenConfig) -> str | None:
    """Return the rejection reason ('generic' | 'context_reference') or None if the question is ok."""
    if len(question.split()) < cfg.min_question_words or _GENERIC_RE.match(question.strip()):
        return "generic"
    if _CONTEXT_REF_RE.search(question):
        return "context_reference"
    return None


# --------------------------------------------------------------------------- sampling


def section_of(doc_id: str) -> str:
    return doc_id.split("/")[0]


def allocate(capacity: dict[str, int], total: int) -> dict[str, int]:
    """Split `total` picks across sections proportionally to sqrt(capacity), respecting capacity.

    sqrt-proportional (not linear) so huge sections (e.g. 'manuals/docker-hub') do not drown small
    ones, while small sections still stay below their natural weight. Largest-remainder rounding.
    """
    total = min(total, sum(capacity.values()))
    alloc = dict.fromkeys(capacity, 0)
    active = {k for k, v in capacity.items() if v > 0}
    remaining = total
    while remaining > 0 and active:
        weights = {k: math.sqrt(capacity[k]) for k in active}
        wsum = sum(weights.values())
        ideal = {k: remaining * weights[k] / wsum for k in active}
        capped = {k for k in active if ideal[k] >= capacity[k]}
        if capped:  # these sections are exhausted: give them everything, redistribute the rest
            for k in sorted(capped):
                alloc[k] = capacity[k]
                remaining -= capacity[k]
            active -= capped
            continue
        base = {k: int(ideal[k]) for k in active}
        leftover = remaining - sum(base.values())
        for k in sorted(active, key=lambda k: (-(ideal[k] - base[k]), k))[:leftover]:
            base[k] += 1
        for k, v in base.items():
            alloc[k] = v
        remaining = 0
    return alloc


_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_LIST_LINE_RE = re.compile(r"^\s*([-*+]|\d+\.)\s+")


def is_prose_chunk(chunk: Chunk, min_prose_words: int) -> bool:
    """True if the chunk has enough running prose to be a fair question source.

    Code fences, bullet/list lines (typical of index and table-of-contents chunks) and markdown
    table rows do not count as prose. A chunk made only of code or links cannot ground a natural question.
    """
    words = 0
    in_fence = False
    for line in chunk.text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence or not line.strip() or _LIST_LINE_RE.match(line) or line.lstrip().startswith("|"):
            continue  # markdown table rows are not running prose either
        words += len(line.split())
    return words >= min_prose_words


def usable_sources(chunks: list[Chunk], cfg: GenConfig) -> list[Chunk]:
    """Drop unfit question sources: noisy pages, and chunks without enough running prose."""
    return [
        c
        for c in chunks
        if not any(sub in c.doc_id for sub in cfg.exclude_doc_substrings)
        and is_prose_chunk(c, cfg.min_prose_words)
    ]


def sample_chunks(
    chunks: list[Chunk],
    n: int,
    *,
    seed: int,
    min_words: int,
    max_per_page: int,
    exclude: frozenset[str] = frozenset(),
) -> list[Chunk]:
    """Stratified (by docs section), seeded, page-diverse sample, returned in interleaved order.

    The interleaving makes any prefix of the list roughly proportional to the section quotas, so
    stopping early (enough questions accepted) keeps the stratification.
    """
    rng = random.Random(seed)
    by_section: dict[str, list[Chunk]] = {}
    for c in sorted(chunks, key=lambda c: c.chunk_id):
        if c.n_words >= min_words and c.chunk_id not in exclude:
            by_section.setdefault(section_of(c.doc_id), []).append(c)

    pools: dict[str, list[Chunk]] = {}
    for section in sorted(by_section):
        items = by_section[section][:]
        rng.shuffle(items)
        per_page: Counter[str] = Counter()
        kept: list[Chunk] = []
        for c in items:
            if per_page[c.doc_id] < max_per_page:
                per_page[c.doc_id] += 1
                kept.append(c)
        pools[section] = kept

    quotas = allocate({s: len(p) for s, p in pools.items()}, n)
    keyed: list[tuple[float, str, str, Chunk]] = []
    for section, quota in quotas.items():
        for i, c in enumerate(pools[section][:quota]):
            keyed.append(((i + 0.5) / quota, section, c.chunk_id, c))
    keyed.sort(key=lambda t: t[:3])
    return [t[3] for t in keyed]


_TROUBLE_RE = re.compile(
    r"\b(error|errors|fail|fails|failed|failure|cannot|can't|unable|troubleshoot\w*|issue|issues|"
    r"not working|denied|timeout|workaround|known problem)\b",
    re.IGNORECASE,
)


def assign_question_type(chunk: Chunk, seed: int) -> QuestionType:
    """Pick a question type with weights driven by the chunk content (code -> command/how-to...)."""
    weights = {"how-to": 3.0, "concept": 3.0, "troubleshooting": 1.0, "command": 2.0}
    if "```" in chunk.text:
        weights["command"] *= 3.0
        weights["how-to"] *= 1.5
        weights["concept"] *= 0.3
    if _TROUBLE_RE.search(" ".join(chunk.heading_path)) or len(_TROUBLE_RE.findall(chunk.text)) >= 2:
        weights["troubleshooting"] *= 6.0
    rng = random.Random(f"{seed}:{chunk.chunk_id}")  # per-chunk stream: independent of order
    return rng.choices(QUESTION_TYPES, weights=[weights[t] for t in QUESTION_TYPES])[0]


# --------------------------------------------------------------------------- pipeline


@dataclass
class BuildResult:
    items: list[BenchmarkItem]
    rejected: list[RejectedCandidate]
    log: GenerationLog


@dataclass
class _State:
    cfg: GenConfig
    gen: LLM
    verify: LLM
    embedder: Embedder
    budget: CallBudget
    chunks_by_id: dict[str, Chunk]
    progress: Callable[[str], None]
    accepted_vecs: list[np.ndarray] = field(default_factory=list)
    chunk_vecs: dict[str, np.ndarray] = field(default_factory=dict)
    rejected: list[RejectedCandidate] = field(default_factory=list)
    reasons: Counter = field(default_factory=Counter)
    candidates: Counter = field(default_factory=Counter)
    specificities: list[float] = field(default_factory=list)


def _reject(st: _State, chunk: Chunk, answerable: bool, question: str | None, reason: str, detail: str = "") -> None:
    st.reasons[reason] += 1
    st.rejected.append(
        RejectedCandidate(
            source_chunk_id=chunk.chunk_id,
            answerable_target=answerable,
            question=question,
            reason=reason,
            detail=detail,
        )
    )


def _process_candidate(
    st: _State, chunk: Chunk, *, qtype: QuestionType, ukind: UnanswerableKind | None, qid: str
) -> BenchmarkItem | None:
    answerable = ukind is None
    st.candidates["answerable" if answerable else "unanswerable"] += 1

    raw = st.gen.complete(build_gen_prompt(chunk, qtype=qtype, ukind=ukind))
    question, status = parse_question(raw)
    if question is None:
        _reject(st, chunk, answerable, None, f"llm_{status}", raw.strip()[:200])
        return None

    reason = is_generic(question, st.cfg)
    if reason:
        _reject(st, chunk, answerable, question, reason)
        return None

    detail = copies_chunk(question, chunk.text, st.cfg)
    if detail:
        _reject(st, chunk, answerable, question, "copy", detail)
        return None

    specificity: float | None = None
    if answerable:
        if chunk.chunk_id not in st.chunk_vecs:
            st.chunk_vecs[chunk.chunk_id] = st.embedder.embed_documents([chunk.embed_text])[0]
        q_query = st.embedder.embed_queries([question])[0]
        specificity = float(np.dot(q_query, st.chunk_vecs[chunk.chunk_id]))
        if specificity < st.cfg.min_specificity:
            _reject(st, chunk, answerable, question, "low_specificity", f"cosine={specificity:.3f}")
            return None

    q_vec = st.embedder.embed_documents([question])[0]
    if st.accepted_vecs:
        sims = np.stack(st.accepted_vecs) @ q_vec
        if float(sims.max()) >= st.cfg.dup_threshold:
            _reject(st, chunk, answerable, question, "duplicate", f"cosine={float(sims.max()):.3f}")
            return None

    verdict_raw = st.verify.complete(build_verify_prompt(question, chunk))
    verdict, why = parse_verdict(verdict_raw)
    if verdict is None:
        _reject(st, chunk, answerable, question, "verifier_bad_json", why)
        return None
    if verdict != answerable:  # answerable items need True, unanswerable items need False
        _reject(st, chunk, answerable, question, "verifier_disagrees", f"verifier said {verdict}: {why}")
        return None

    st.accepted_vecs.append(q_vec)
    if specificity is not None:
        st.specificities.append(specificity)
    return BenchmarkItem(
        qid=qid,
        question=question,
        answerable=answerable,
        question_type=qtype,
        section=section_of(chunk.doc_id),
        doc_id=chunk.doc_id,
        source_chunk_id=chunk.chunk_id,
        gold_chunk_id=chunk.chunk_id if answerable else None,
        unanswerable_kind=ukind,
        specificity=None if specificity is None else round(specificity, 4),
        verifier_reason=why,
        gen_model=st.gen.model,
        verify_model=st.verify.model,
    )


def build_benchmark(
    chunks: list[Chunk],
    gen: LLM,
    verify: LLM,
    embedder: Embedder,
    cfg: GenConfig,
    budget: CallBudget,
    *,
    corpus_commit_sha: str | None = None,
    progress: Callable[[str], None] = lambda _msg: None,
) -> BuildResult:
    """Run the whole generation pipeline. Stops gracefully (partial result) if the budget ends."""
    st = _State(cfg, gen, verify, embedder, budget, {c.chunk_id: c for c in chunks}, progress)
    items: list[BenchmarkItem] = []
    stopped = False

    sources = usable_sources(chunks, cfg)
    n_ans_cand = math.ceil(cfg.n_answerable * cfg.oversample)
    n_una_cand = math.ceil(cfg.n_unanswerable * cfg.oversample)
    answerable_pool = sample_chunks(
        sources, n_ans_cand, seed=cfg.seed, min_words=cfg.min_chunk_words, max_per_page=cfg.max_per_page
    )
    used = frozenset(c.chunk_id for c in answerable_pool)
    unanswerable_pool = sample_chunks(
        sources, n_una_cand, seed=cfg.seed + 1, min_words=cfg.min_chunk_words,
        max_per_page=cfg.max_per_page, exclude=used,
    )

    # Reserve ~2 calls per unanswerable candidate so phase 1 can never starve phase 2.
    reserve = 2 * len(unanswerable_pool)
    try:
        with budget.reserve(reserve):
            for i, chunk in enumerate(answerable_pool, 1):
                if sum(it.answerable for it in items) >= cfg.n_answerable:
                    break
                n = sum(it.answerable for it in items) + 1
                item = _process_candidate(
                    st, chunk, qtype=assign_question_type(chunk, cfg.seed), ukind=None, qid=f"q-ans-{n:04d}"
                )
                if item:
                    items.append(item)
                if i % 25 == 0:
                    done = sum(it.answerable for it in items)
                    progress(f"answerable: {done}/{cfg.n_answerable} accepted, {i} tried, {budget.used} calls")
    except BudgetExceeded:
        stopped = True
        progress("budget exhausted during the answerable phase")

    try:
        for i, chunk in enumerate(unanswerable_pool, 1):
            n_una = sum(not it.answerable for it in items)
            if n_una >= cfg.n_unanswerable:
                break
            ukind = UNANSWERABLE_KINDS[(i - 1) % len(UNANSWERABLE_KINDS)]
            item = _process_candidate(
                st, chunk, qtype=assign_question_type(chunk, cfg.seed), ukind=ukind, qid=f"q-una-{n_una + 1:04d}"
            )
            if item:
                items.append(item)
            if i % 10 == 0:
                done = sum(not it.answerable for it in items)
                progress(f"unanswerable: {done}/{cfg.n_unanswerable} accepted, {i} tried, {budget.used} calls")
    except BudgetExceeded:
        stopped = True
        progress("budget exhausted during the unanswerable phase")

    spec = st.specificities
    spec_stats = (
        {"min": min(spec), "p10": float(np.percentile(spec, 10)), "median": statistics.median(spec),
         "max": max(spec)}
        if spec else {}
    )
    log = GenerationLog(
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        corpus_commit_sha=corpus_commit_sha,
        n_corpus_chunks=len(chunks),
        config=cfg,
        prompt_version=PROMPT_VERSION,
        prompts=PROMPTS,
        prompts_sha256=prompts_digest(),
        calls_used=budget.used,
        stopped_by_budget=stopped,
        n_candidates=dict(st.candidates),
        n_accepted={
            "answerable": sum(it.answerable for it in items),
            "unanswerable": sum(not it.answerable for it in items),
        },
        rejections=dict(sorted(st.reasons.items())),
        accepted_by_type=dict(Counter(it.question_type for it in items)),
        accepted_by_section=dict(sorted(Counter(it.section for it in items if it.answerable).items())),
        specificity_stats={k: round(v, 4) for k, v in spec_stats.items()},
    )
    return BuildResult(items=items, rejected=st.rejected, log=log)


# --------------------------------------------------------------------------- I/O


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(row.model_dump_json() + "\n")


def load_benchmark(path: Path) -> list[BenchmarkItem]:
    with path.open(encoding="utf-8") as f:
        return [BenchmarkItem.model_validate_json(line) for line in f if line.strip()]
