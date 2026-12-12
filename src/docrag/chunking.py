"""Chunking heading-aware e code-fence-aware, in Python puro.

Regole (tutte deterministiche):
1. Si divide la pagina ai titoli Markdown fino a `max_heading_level` (default ##/###).
2. Dentro una sezione si lavora per *blocchi* (paragrafi, liste, blocchi di codice interi).
3. I blocchi si impacchettano finché si resta sotto `max_words`.
4. Un blocco troppo grande viene spezzato (frasi per il testo, righe per il codice).
5. I chunk troppo corti (< `min_words`) si fondono col precedente se ci stanno.
6. I chunk degeneri (< `tiny_words`) che non hanno potuto fondersi all'indietro si
   antepongono al chunk successivo, se questo è nella stessa sezione o in una sottosezione.
Le "parole" sono `str.split()`: approssimazione di ~1.3 token/parola, sufficiente
per restare sotto i 512 token di bge-small senza scaricare un tokenizer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from docrag.schemas import Chunk, ChunkingParams, DocPage

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_ANCHOR_RE = re.compile(r"\s*\{#[^}]+\}\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _words(text: str) -> int:
    return len(text.split())


@dataclass
class _Section:
    heading_path: list[str]
    lines: list[str]


def _split_sections(body: str, max_level: int) -> list[_Section]:
    """Divide il body ai titoli, ignorando i '#' dentro i blocchi di codice."""
    sections: list[_Section] = [_Section([], [])]
    stack: list[tuple[int, str]] = []
    in_fence = False
    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING_RE.match(line)
        if m and len(m.group(1)) <= max_level:
            level = len(m.group(1))
            title = _ANCHOR_RE.sub("", m.group(2)).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            sections.append(_Section([t for _, t in stack], []))
        else:
            sections[-1].lines.append(line)
    return [s for s in sections if any(line.strip() for line in s.lines)]


def _split_blocks(lines: list[str]) -> list[str]:
    """Raggruppa le righe in blocchi separati da righe vuote; i code fence restano interi."""
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    for line in lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        if not in_fence and not line.strip() and not _FENCE_RE.match(line):
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_oversize(block: str, max_words: int) -> list[str]:
    """Spezza un blocco più grande di `max_words`."""
    lines = block.splitlines()
    if lines and _FENCE_RE.match(lines[0]):  # codice: spezza per righe e richiude il fence
        fence = _FENCE_RE.match(lines[0]).group(1)  # type: ignore[union-attr]
        opening = lines[0]
        inner = [ln for ln in lines[1:] if not (_FENCE_RE.match(ln) and ln.strip() == fence)]
        pieces, cur, count = [], [], 0
        for ln in inner:
            w = _words(ln)
            if cur and count + w > max_words:
                pieces.append("\n".join([opening, *cur, fence]))
                cur, count = [], 0
            cur.append(ln)
            count += w
        if cur:
            pieces.append("\n".join([opening, *cur, fence]))
        return pieces
    # testo/liste: spezza per frasi (o per righe se non ci sono punti)
    units = _SENTENCE_SPLIT_RE.split(block) if len(lines) == 1 else lines
    pieces, cur, count = [], [], 0
    for u in units:
        w = _words(u)
        if cur and count + w > max_words:
            pieces.append(" ".join(cur) if len(lines) == 1 else "\n".join(cur))
            cur, count = [], 0
        cur.append(u)
        count += w
    if cur:
        pieces.append(" ".join(cur) if len(lines) == 1 else "\n".join(cur))
    return pieces


def _pack(blocks: list[str], max_words: int) -> list[str]:
    texts: list[str] = []
    cur: list[str] = []
    count = 0
    for block in blocks:
        parts = _split_oversize(block, max_words) if _words(block) > max_words else [block]
        for part in parts:
            w = _words(part)
            if cur and count + w > max_words:
                texts.append("\n\n".join(cur))
                cur, count = [], 0
            cur.append(part)
            count += w
    if cur:
        texts.append("\n\n".join(cur))
    return texts


def _merge_tiny_forward(
    items: list[tuple[list[str], str]], params: ChunkingParams
) -> list[tuple[list[str], str]]:
    """Antepone i chunk degeneri al successivo (stessa sezione o sottosezione)."""
    out: list[tuple[list[str], str]] = []
    carry: tuple[list[str], str] | None = None
    for path, text in items:
        if carry is not None:
            c_path, c_text = carry
            carry = None
            fits = _words(c_text) + _words(text) <= params.max_words
            if fits and path[: len(c_path)] == c_path:  # stessa sezione o sottosezione
                text = f"{c_text}\n\n{text}"
            else:
                out.append((c_path, c_text))
        if _words(text) < params.tiny_words:
            carry = (path, text)
        else:
            out.append((path, text))
    if carry is not None:
        out.append(carry)
    return out


def chunk_page(page: DocPage, params: ChunkingParams | None = None) -> list[Chunk]:
    """Trasforma una `DocPage` in una lista ordinata di `Chunk`."""
    params = params or ChunkingParams()
    raw: list[tuple[list[str], str]] = []
    for section in _split_sections(page.body, params.max_heading_level):
        blocks = _split_blocks(section.lines)
        for text in _pack(blocks, params.max_words):
            raw.append((section.heading_path, text))

    merged: list[tuple[list[str], str]] = []
    for path, text in raw:  # fondi i chunk troppo corti col precedente
        if (
            merged
            and _words(text) < params.min_words
            and _words(merged[-1][1]) + _words(text) <= params.max_words
        ):
            prev_path, prev_text = merged[-1]
            merged[-1] = (prev_path, f"{prev_text}\n\n{text}")
        else:
            merged.append((path, text))

    merged = _merge_tiny_forward(merged, params)

    return [
        Chunk(
            chunk_id=f"{page.doc_id}#{i:03d}",
            doc_id=page.doc_id,
            url=page.url,
            title=page.title,
            heading_path=path,
            position=i,
            text=text.strip(),
            n_words=_words(text),
        )
        for i, (path, text) in enumerate(merged)
        if text.strip()
    ]
