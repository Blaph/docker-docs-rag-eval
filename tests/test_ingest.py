"""Test deterministici di parsing/pulizia con file temporanei."""

from pathlib import Path

from docrag.ingest import clean_markdown, load_pages, parse_page

SAMPLE = """---
title: Install Docker Engine on Ubuntu
description: How to install.
keywords: docker, ubuntu
---

{{< tabs >}}
{{< tab name="Apt" >}}
See [the guide](/engine/) and ![logo](a.png).
{{< /tab >}}
{{< /tabs >}}

<!-- hidden -->
## Prerequisites

Need 64-bit Ubuntu.
"""


def test_clean_markdown_strips_hugo_noise_but_keeps_tab_name_and_link_text() -> None:
    out = clean_markdown(SAMPLE.split("---\n", 2)[2])
    assert "{{" not in out and "hidden" not in out
    assert "**Apt**" in out and "the guide" in out and "(/engine/)" not in out


def test_parse_page_metadata_and_url() -> None:
    page = parse_page(SAMPLE, Path("engine/install/ubuntu.md"))
    assert page is not None
    assert page.title == "Install Docker Engine on Ubuntu"
    assert page.keywords == ["docker", "ubuntu"]
    assert page.doc_id == "engine/install/ubuntu"
    assert page.url == "https://docs.docker.com/engine/install/ubuntu/"


def test_index_page_url_drops_underscore_index() -> None:
    page = parse_page("---\ntitle: Engine\n---\nHello world.\n", Path("engine/_index.md"))
    assert page is not None and page.url == "https://docs.docker.com/engine/"


def test_skips_never_rendered_and_empty_pages() -> None:
    assert parse_page("---\ntitle: X\nbuild:\n  render: never\n---\nBody\n", Path("x.md")) is None
    assert parse_page("---\ntitle: X\n---\n\n", Path("y.md")) is None


def test_load_pages_is_sorted_and_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "content" / "manuals"
    (root / "b").mkdir(parents=True)
    (root / "b" / "z.md").write_text("---\ntitle: Z\n---\nZ body.\n", encoding="utf-8")
    (root / "a.md").write_text("---\ntitle: A\n---\nA body.\n", encoding="utf-8")
    ids = [p.doc_id for p in load_pages(tmp_path)]
    assert ids == ["a", "b/z"]


def test_hugo_url_front_matter_overrides_path() -> None:
    raw = "---\ntitle: Models\nurl: /ai/compose/models-and-compose/\n---\nBody text.\n"
    page = parse_page(raw, Path("compose/how-tos/models.md"))
    assert page is not None
    assert page.url == "https://docs.docker.com/ai/compose/models-and-compose/"
