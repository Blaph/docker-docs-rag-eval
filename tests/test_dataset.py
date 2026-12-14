"""Offline tests for sampling, filters and the generation pipeline (LLMs and embedder are fakes)."""

import json
from collections import Counter

from fakes import HashEmbedder, ScriptedLLM, make_chunk, question, verdict

from docrag.dataset import (
    allocate,
    assign_question_type,
    build_benchmark,
    copies_chunk,
    is_generic,
    longest_common_run,
    parse_question,
    parse_verdict,
    sample_chunks,
    tokens,
)
from docrag.llm import CallBudget
from docrag.schemas import GenConfig


def corpus(n_sections: int = 3, pages: int = 4, per_page: int = 3):
    out = []
    for s in range(n_sections):
        for p in range(pages):
            for k in range(per_page):
                i = f"{s}{p}{k}"
                text = f"Configure topic{i} by editing the topic{i} settings file. " + " ".join(
                    f"filler{i}x{j}" for j in range(50)
                )
                out.append(make_chunk(f"sec{s}/page{p}", k, text))
    return out


# ---------------------------------------------------------------- parsing

def test_parse_question_handles_fences_skip_and_garbage() -> None:
    assert parse_question('```json\n{"question": " How  do I x? ", "skip": false}\n```') == ("How do I x?", "ok")
    assert parse_question('{"skip": true}') == (None, "skip")
    assert parse_question("sorry, no") == (None, "bad_json")
    assert parse_question('{"question": ""}') == (None, "bad_json")


def test_parse_verdict() -> None:
    assert parse_verdict('{"answerable": true, "reason": "yes"}') == (True, "yes")
    assert parse_verdict('{"answerable": "maybe"}')[0] is None
    assert parse_verdict("nonsense")[0] is None


# ---------------------------------------------------------------- local filters

def test_longest_common_run() -> None:
    assert longest_common_run(tokens("a b c d e"), tokens("x b c d y")) == 3
    assert longest_common_run([], ["a"]) == 0


def test_copy_filter_flags_pasted_text_but_not_paraphrase() -> None:
    cfg = GenConfig()
    chunk = "To enable the experimental feature you must edit the daemon json file and restart the service now"
    pasted = "you must edit the daemon json file and restart the service now?"
    assert copies_chunk(pasted, chunk, cfg) is not None
    assert copies_chunk("How can I turn on experimental features in Docker?", chunk, cfg) is None


def test_generic_and_context_reference_filters() -> None:
    cfg = GenConfig()
    assert is_generic("What is Docker?", cfg) == "generic"
    assert is_generic("Why?", cfg) == "generic"
    assert is_generic("What does this page say about volumes?", cfg) == "context_reference"
    assert is_generic("How do I mount a named volume in Compose?", cfg) is None


# ---------------------------------------------------------------- sampling

def test_allocate_respects_capacity_total_and_sqrt_weighting() -> None:
    a = allocate({"big": 900, "small": 100, "tiny": 2}, 60)
    assert sum(a.values()) == 60 and a["tiny"] <= 2
    assert a["big"] / a["small"] < 9  # sqrt weighting: far less than the 9x natural ratio
    assert allocate({"a": 3, "b": 2}, 100) == {"a": 3, "b": 2}  # cannot exceed capacity


def test_sampling_is_deterministic_stratified_and_page_diverse() -> None:
    chunks = corpus()
    kw = dict(seed=7, min_words=40, max_per_page=2)
    a, b = sample_chunks(chunks, 12, **kw), sample_chunks(chunks, 12, **kw)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == 12
    assert set(Counter(c.doc_id.split("/")[0] for c in a).values()) == {4}  # equal sections -> equal quota
    assert max(Counter(c.doc_id for c in a).values()) <= 2
    assert [c.chunk_id for c in sample_chunks(chunks, 12, seed=8, min_words=40, max_per_page=2)] != [
        c.chunk_id for c in a
    ]


def test_sampling_skips_tiny_and_excluded_chunks() -> None:
    chunks = [make_chunk("s/p", 0, "tiny chunk"), *corpus(1, 1, 2)]
    got = sample_chunks(chunks, 10, seed=1, min_words=40, max_per_page=5, exclude=frozenset({"sec0/page0#000"}))
    assert {c.chunk_id for c in got} == {"sec0/page0#001"}


def test_question_type_is_deterministic_and_content_aware() -> None:
    code = make_chunk("a/b", 0, "Run:\n```bash\ndocker run x\n```\n" + "w " * 50)
    assert assign_question_type(code, 1) == assign_question_type(code, 1)
    types = Counter(assign_question_type(make_chunk("a/b", i, "Run:\n```\ncmd\n```"), 1) for i in range(300))
    assert types["command"] > types["concept"]
    trouble = make_chunk("a/b", 0, "error: cannot connect. Another error occurs.", path=["Troubleshooting"])
    top = Counter(assign_question_type(trouble, i) for i in range(300)).most_common(1)[0][0]
    assert top == "troubleshooting"


# ---------------------------------------------------------------- pipeline

def _topic(prompt: str) -> str:
    # the generator prompt embeds the chunk text, which contains "topic<id>"
    return prompt.split("Configure topic")[1].split(" ")[0]


def run(gen_fn, verify_fn, *, cfg: GenConfig, chunks=None, max_calls: int = 10_000):
    budget = CallBudget(max_calls)
    gen, ver = ScriptedLLM("gen-m", gen_fn, budget), ScriptedLLM("ver-m", verify_fn, budget)
    res = build_benchmark(chunks or corpus(), gen, ver, HashEmbedder(), cfg, budget)
    return res, gen, ver


def small_cfg(**kw) -> GenConfig:
    base = dict(n_answerable=6, n_unanswerable=3, oversample=2.0, min_specificity=0.0, seed=3)
    return GenConfig(**{**base, **kw})


def good_gen(prompt: str) -> str:
    if "FALSE PREMISE" in prompt or "abstain" in prompt:
        t = _topic(prompt)
        return question(f"Which flag zz{t}a zz{t}b zz{t}c zz{t}d enables the quantum mode in Docker?")
    t = _topic(prompt)
    return question(f"How do I change xx{t}a xx{t}b xx{t}c of topic{t} configuration safely?")


def verifier(prompt: str) -> str:
    # unanswerable questions mention 'quantum'; the chunk never answers those
    return verdict("quantum" not in prompt.split("Question:")[1].split("Passage:")[0])


def test_pipeline_builds_valid_stratified_items_and_logs_everything() -> None:
    res, *_ = run(good_gen, verifier, cfg=small_cfg())
    ans = [i for i in res.items if i.answerable]
    una = [i for i in res.items if not i.answerable]
    assert len(ans) == 6 and len(una) == 3
    assert {i.unanswerable_kind for i in una} == {"false_premise", "missing_detail", "out_of_scope"}
    assert all(i.gold_chunk_id == i.source_chunk_id for i in ans)
    assert all(i.gen_model == "gen-m" and i.verify_model == "ver-m" for i in res.items)
    assert len({i.gold_chunk_id for i in ans} & {i.source_chunk_id for i in una}) == 0  # disjoint sources
    assert [i.qid for i in ans] == [f"q-ans-{n:04d}" for n in range(1, 7)]
    assert res.log.n_accepted == {"answerable": 6, "unanswerable": 3}
    assert res.log.config.seed == 3 and res.log.prompts_sha256


def test_pipeline_is_reproducible() -> None:
    a, _, _ = run(good_gen, verifier, cfg=small_cfg())
    b, _, _ = run(good_gen, verifier, cfg=small_cfg())
    assert [i.model_dump() for i in a.items] == [i.model_dump() for i in b.items]


def test_generator_and_verifier_are_called_with_distinct_roles() -> None:
    _, gen, ver = run(good_gen, verifier, cfg=small_cfg())
    assert gen.prompts and ver.prompts
    assert all("Return ONLY a JSON object: {\"question\"" in p for p in gen.prompts)
    assert all('"answerable"' in p for p in ver.prompts)


def test_verifier_disagreement_and_llm_skip_are_rejected_and_logged() -> None:
    n = {"i": 0}

    def gen(prompt: str) -> str:
        n["i"] += 1
        return '{"skip": true}' if n["i"] % 3 == 0 else good_gen(prompt)

    res, _, _ = run(gen, lambda p: verdict(False), cfg=small_cfg(n_answerable=2, n_unanswerable=0))
    assert not [i for i in res.items if i.answerable]  # verifier said "no" to everything
    assert res.log.rejections.get("verifier_disagrees", 0) > 0
    assert res.log.rejections.get("llm_skip", 0) > 0
    assert all(r.reason for r in res.rejected)


def test_copy_and_low_specificity_and_duplicates_are_filtered() -> None:
    def copy_gen(prompt: str) -> str:
        return question(f"Configure topic{_topic(prompt)} by editing the topic{_topic(prompt)} settings file")

    res, *_ = run(copy_gen, lambda p: verdict(True), cfg=small_cfg(n_answerable=3, n_unanswerable=0, copy_run_words=5))
    assert not res.items and res.log.rejections["copy"] > 0

    res, *_ = run(
        lambda p: question("How do I change something completely unrelated here?"),
        lambda p: verdict(True),
        cfg=small_cfg(n_answerable=3, n_unanswerable=0, min_specificity=0.9),
    )
    assert not res.items and res.log.rejections["low_specificity"] > 0

    res, *_ = run(
        lambda p: question("How do I change something completely unrelated here?"),
        lambda p: verdict(True),
        cfg=small_cfg(n_answerable=3, n_unanswerable=0),
    )
    assert len(res.items) == 1  # identical questions: only the first survives
    assert res.log.rejections["duplicate"] >= 1


def test_budget_stop_returns_partial_result_and_keeps_phase_two_alive() -> None:
    # 2 calls per accepted question; budget leaves room for the reserved unanswerable phase
    res, *_ = run(good_gen, verifier, cfg=small_cfg(n_answerable=6, n_unanswerable=2, oversample=2.0), max_calls=14)
    assert res.log.calls_used <= 14
    assert any(not i.answerable for i in res.items)  # reservation protected the abstention set
    assert res.log.stopped_by_budget


def test_pipeline_output_is_valid_json_lines() -> None:
    res, *_ = run(good_gen, verifier, cfg=small_cfg())
    for item in res.items:
        assert json.loads(item.model_dump_json())["qid"] == item.qid


def test_noisy_pages_are_never_used_as_sources() -> None:
    from docrag.dataset import usable_sources

    chunks = [
        make_chunk("desktop/previous-versions/edge-releases-mac", 0, "w " * 60),
        make_chunk("engine/release-notes/27", 0, "w " * 60),
        make_chunk("retired/old", 0, "w " * 60),
        make_chunk("engine/install", 0, "w " * 60),
    ]
    assert [c.doc_id for c in usable_sources(chunks, GenConfig())] == ["engine/install"]


def test_code_only_and_index_chunks_are_not_sources() -> None:
    from docrag.dataset import is_prose_chunk

    code = make_chunk("a/b", 0, "```bash\n" + "\n".join("docker run x" for _ in range(40)) + "\n```")
    index = make_chunk("a/b", 1, "\n".join(f"- [Item {i}](/x/{i}/)" for i in range(30)))
    prose = make_chunk("a/b", 2, "Docker Compose lets you define services. " * 8)
    assert not is_prose_chunk(code, 25)
    assert not is_prose_chunk(index, 25)
    assert is_prose_chunk(prose, 25)


def test_verifier_prompt_checks_every_element() -> None:
    from docrag.dataset import PROMPTS

    assert "every element" in PROMPTS["verify"]
    assert "why or how" in PROMPTS["verify"]


def test_table_only_chunks_are_not_sources() -> None:
    from docrag.dataset import is_prose_chunk

    table = make_chunk("a/b", 0, "\n".join(f"| col{i} | value {i} with words |" for i in range(30)))
    assert not is_prose_chunk(table, 25)
