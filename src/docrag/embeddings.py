"""Local embeddings with BAAI/bge-small-en-v1.5 (CPU, ~130 MB), behind a tiny interface.

The benchmark builder only needs two things from an embedder, so tests can plug in a
deterministic fake instead of downloading a model.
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


class BgeEmbedder:
    """sentence-transformers wrapper. The import is lazy so tests never need torch."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device="cpu")

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, normalize_embeddings=True, batch_size=16, show_progress_bar=False
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([BGE_QUERY_INSTRUCTION + t for t in texts])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)
