"""Deterministic fakes shared by the offline tests (no network, no model download)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable

import numpy as np

from docrag.llm import CallBudget
from docrag.schemas import Chunk


class HashEmbedder:
    """Bag-of-words hashed into 256 dims, L2-normalised: similar wording -> similar vector."""

    DIM = 256

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.DIM, dtype=np.float32)
        for tok in re.findall(r"\w+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.DIM] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])

    embed_documents = embed_queries


class ScriptedLLM:
    """LLM stand-in: `fn(prompt) -> str`. Records every prompt it receives."""

    def __init__(self, model: str, fn: Callable[[str], str], budget: CallBudget | None = None) -> None:
        self.model = model
        self._fn = fn
        self._budget = budget
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        if self._budget is not None:
            self._budget.spend()  # mimic HttpLLM: every call is metered
        self.prompts.append(prompt)
        return self._fn(prompt)


def make_chunk(doc_id: str, pos: int, text: str, *, title: str = "T", path: list[str] | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#{pos:03d}",
        doc_id=doc_id,
        url=f"https://docs.docker.com/{doc_id}/",
        title=title,
        heading_path=path or ["Section"],
        position=pos,
        text=text,
        n_words=len(text.split()),
    )


def verdict(answerable: bool, reason: str = "ok") -> str:
    return json.dumps({"answerable": answerable, "reason": reason})


def question(q: str) -> str:
    return json.dumps({"question": q, "skip": False})
