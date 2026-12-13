"""Schema tests: the BenchmarkItem invariants must hold for every row written to disk."""

import pytest
from pydantic import ValidationError

from docrag.schemas import BenchmarkItem

BASE = dict(
    qid="q-ans-0001", question="How do I x?", question_type="how-to", section="engine",
    gen_model="g", verify_model="v",
)


def test_answerable_item_requires_gold_chunk() -> None:
    with pytest.raises(ValidationError):
        BenchmarkItem(**BASE, answerable=True)
    item = BenchmarkItem(**BASE, answerable=True, gold_chunk_id="a#000", source_chunk_id="a#000")
    assert item.unanswerable_kind is None


def test_unanswerable_item_requires_kind_and_no_gold() -> None:
    with pytest.raises(ValidationError):
        BenchmarkItem(**BASE, answerable=False)
    with pytest.raises(ValidationError):
        BenchmarkItem(**BASE, answerable=False, unanswerable_kind="out_of_scope", gold_chunk_id="a#000")
    ok = BenchmarkItem(**BASE, answerable=False, unanswerable_kind="out_of_scope")
    assert ok.gold_chunk_id is None


def test_invalid_question_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        BenchmarkItem(**{**BASE, "question_type": "poem"}, answerable=False, unanswerable_kind="out_of_scope")


def test_jsonl_roundtrip() -> None:
    item = BenchmarkItem(**BASE, answerable=True, gold_chunk_id="a#000")
    assert BenchmarkItem.model_validate_json(item.model_dump_json()) == item


def test_filter_embedder_is_not_the_retrieval_embedder() -> None:
    # Guard against circularity: the question filter must not use the model we will evaluate.
    from docrag.schemas import GenConfig

    assert "bge" not in GenConfig().embed_model.lower()
