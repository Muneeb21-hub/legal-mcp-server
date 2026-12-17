"""Local ONNX nomic-embed-text embedder (768-dim, zero external API calls)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class LocalNomicEmbedder:
    """Local embedding wrapper applying Nomic v1.5 document/query task prefixes."""

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1.5-Q",
        expected_dim: int = 768,
        threads: int | None = None,
        cache_dir: str | None = None,
        _model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        if _model is not None:
            self._model = _model
        else:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=model_name,
                cache_dir=cache_dir,
                threads=threads,
            )

    def _validate_vectors(self, raw_vectors: Any) -> list[list[float]]:
        vectors: list[list[float]] = []
        for vec in raw_vectors:
            floats = [float(x) for x in vec]
            if len(floats) != self.expected_dim:
                raise ValueError(
                    f"Expected {self.expected_dim}-dim vector from {self.model_name}, "
                    f"got {len(floats)}."
                )
            vectors.append(floats)
        return vectors

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
    ) -> list[list[float]]:
        """Embed chunk texts using Nomic's required 'search_document: ' prefix."""
        if not texts:
            return []
        prefixed = [f"search_document: {text}" for text in texts]
        raw = self._model.embed(prefixed, batch_size=batch_size)
        return self._validate_vectors(raw)

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query using Nomic's required 'search_query: ' prefix."""
        prefixed = [f"search_query: {query}"]
        vectors = self._validate_vectors(self._model.embed(prefixed, batch_size=1))
        if not vectors:
            raise RuntimeError("Embedding model returned no vector for query.")
        return vectors[0]
