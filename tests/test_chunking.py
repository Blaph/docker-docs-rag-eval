"""Test deterministici del chunking: nessuna rete, nessun modello."""

from docrag.chunking import chunk_page
from docrag.schemas import ChunkingParams, DocPage


def make_page(body: str) -> DocPage:
    return DocPage(doc_id="a/b", url="https://docs.docker.com/a/b/", title="T", body=body)


def test_splits_on_headings_and_tracks_path() -> None:
    body = "Intro text.\n\n## Install\n\nRun it.\n\n### Linux\n\nUse apt.\n"
    chunks = chunk_page(make_page(body), ChunkingParams(min_words=1, tiny_words=0))
    assert [c.heading_path for c in chunks] == [[], ["Install"], ["Install", "Linux"]]


def test_hash_inside_code_fence_is_not_a_heading() -> None:
    body = "## Setup\n\n```bash\n# a comment\necho hi\n```\n"
    chunks = chunk_page(make_page(body), ChunkingParams(min_words=1))
    assert len(chunks) == 1
    assert "# a comment" in chunks[0].text


def test_respects_max_words_and_keeps_all_content() -> None:
    body = "## S\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10))
    chunks = chunk_page(make_page(body), ChunkingParams(max_words=80, min_words=1))
    assert len(chunks) > 1
    assert all(c.n_words <= 80 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"Paragraph {i} " in joined for i in range(10))


def test_oversize_code_block_is_split_with_balanced_fences() -> None:
    code = "\n".join(f"line{i} a b c d e" for i in range(60))
    body = f"## S\n\n```bash\n{code}\n```\n"
    chunks = chunk_page(make_page(body), ChunkingParams(max_words=50, min_words=1))
    assert len(chunks) > 1
    assert all(c.text.count("```") == 2 for c in chunks)


def test_tiny_chunk_is_merged_with_previous() -> None:
    body = "## A\n\n" + "word " * 60 + "\n\n## B\n\nTiny.\n"
    chunks = chunk_page(make_page(body), ChunkingParams(max_words=220, min_words=40))
    assert len(chunks) == 1
    assert "Tiny." in chunks[0].text


def test_ids_are_stable_and_sequential() -> None:
    body = "## A\n\n" + "w " * 100 + "\n\n## B\n\n" + "w " * 100
    first = chunk_page(make_page(body), ChunkingParams(max_words=120))
    second = chunk_page(make_page(body), ChunkingParams(max_words=120))
    assert first == second
    assert [c.chunk_id for c in first] == ["a/b#000", "a/b#001"]


def test_embed_text_prepends_title_and_heading_path() -> None:
    chunks = chunk_page(make_page("## Install\n\nRun it now please.\n"), ChunkingParams(min_words=1))
    assert chunks[0].embed_text.startswith("T > Install\n\n")


def test_tiny_first_chunk_is_merged_forward_into_same_section() -> None:
    body = "## Rel\n\n2017-05-04\n\n### Notes\n\n" + "word " * 60 + "\n"
    chunks = chunk_page(make_page(body), ChunkingParams(max_words=220, min_words=40, tiny_words=10))
    assert len(chunks) == 1
    assert chunks[0].text.startswith("2017-05-04")
    assert chunks[0].heading_path == ["Rel", "Notes"]


def test_tiny_chunk_is_not_merged_into_unrelated_section() -> None:
    body = "## A\n\nHi there.\n\n## B\n\n" + "word " * 60 + "\n"
    chunks = chunk_page(make_page(body), ChunkingParams(max_words=220, min_words=40, tiny_words=10))
    assert len(chunks) == 2
    assert chunks[0].text == "Hi there."


def test_tiny_chunk_is_kept_if_merge_would_exceed_max_words() -> None:
    body = "## A\n\nHi.\n\n### B\n\n" + "word " * 100 + "\n"
    chunks = chunk_page(make_page(body), ChunkingParams(max_words=100, min_words=40, tiny_words=10))
    assert chunks[0].text == "Hi."
