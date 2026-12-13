"""Local sentence embeddings (CPU) behind a tiny interface.

The benchmark builder only needs two things from an embedder, so tests can plug in a
deterministic fake instead of downloading a model. The same wrapper serves two roles:
the question filters (all-MiniLM-L6-v2) and, from Milestone 3, dense retrieval (bge-small).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Unit-norm vectors for search queries (with the model's query instruction)."""
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Unit-norm vectors for passages / symmetric text comparison (no instruction)."""
        ...


class SentenceEmbedder:
    """sentence-transformers wrapper. The import is lazy so tests never need torch."""

    def __init__(self, model_name: str, query_prefix: str = "") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._query_prefix = query_prefix
        self._model = SentenceTransformer(model_name, device="cpu")

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self._query_prefix + t for t in texts])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


def load_embedder(model_name: str) -> SentenceEmbedder:
    """bge models need their query instruction; other models (MiniLM...) take plain text."""
    prefix = BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() else ""
    return SentenceEmbedder(model_name, prefix)
