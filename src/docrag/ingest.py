"""Ingestion: fetch del repo docker/docs, parsing front matter, pulizia Hugo."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

from docrag.schemas import DocPage

REPO_URL = "https://github.com/docker/docs.git"
CONTENT_SUBDIR = "content/manuals"
SITE_URL = "https://docs.docker.com"

_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_TAB_RE = re.compile(r"\{\{[<%]\s*tab\s+name=\"([^\"]+)\"[^>%]*[>%]\}\}")
_SHORTCODE_RE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")


def fetch_repo(dest: Path, repo_url: str = REPO_URL, subdir: str = CONTENT_SUBDIR) -> str:
    """Sparse clone shallow (solo `subdir`, solo ultimo commit). Ritorna lo SHA."""
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", repo_url, str(dest)],
            check=True,
        )
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", subdir], check=True)
    out = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def clean_markdown(body: str) -> str:
    """Rimuove rumore non informativo per il retrieval (shortcode Hugo, commenti, link/immagini)."""
    body = _COMMENT_RE.sub("", body)
    body = _TAB_RE.sub(lambda m: f"**{m.group(1)}**", body)  # mantiene il nome del tab
    body = _SHORTCODE_RE.sub("", body)
    body = _IMAGE_RE.sub(lambda m: m.group(1), body)
    body = _LINK_RE.sub(lambda m: m.group(1), body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def _public_url(meta: dict, url_path: str) -> str:
    """Public docs.docker.com URL. Hugo's `url:` front matter overrides the path-based URL."""
    override = meta.get("url")
    if isinstance(override, str) and override.startswith("/"):
        return f"{SITE_URL}{override.rstrip('/')}/"
    return f"{SITE_URL}/{url_path}/".replace("//", "/").replace("https:/", "https://")


def parse_page(raw: str, rel_path: Path) -> DocPage | None:
    """Parsa un file .md. Ritorna None se la pagina va scartata (non renderizzata o vuota)."""
    meta: dict = {}
    body = raw
    m = _FRONT_MATTER_RE.match(raw)
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
        except yaml.YAMLError:
            return None
        body = raw[m.end():]
    if not isinstance(meta, dict):
        return None
    build = meta.get("build")
    if isinstance(build, dict) and build.get("render") == "never":
        return None
    body = clean_markdown(body)
    if not body:
        return None

    doc_id = rel_path.with_suffix("").as_posix()
    url_path = "/".join(p for p in doc_id.split("/") if p != "_index")
    keywords = meta.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()]
    return DocPage(
        doc_id=doc_id,
        url=_public_url(meta, url_path),
        title=str(meta.get("title") or Path(doc_id).name.replace("-", " ").title()),
        description=str(meta.get("description") or "").strip(),
        keywords=[str(k) for k in keywords],
        body=body,
    )


def load_pages(repo_dir: Path, subdir: str = CONTENT_SUBDIR) -> list[DocPage]:
    """Legge tutti i .md sotto `subdir`, in ordine alfabetico (output deterministico)."""
    root = repo_dir / subdir
    pages: list[DocPage] = []
    for path in sorted(root.rglob("*.md")):
        page = parse_page(path.read_text(encoding="utf-8"), path.relative_to(root))
        if page is not None:
            pages.append(page)
    return pages
