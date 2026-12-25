"""Sentence Transformer embeddings for incident documents and queries."""

from math import sqrt
from typing import Any

from langchain_core.embeddings import Embeddings


def _load_sentence_transformer(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class IncidentEmbeddingModel(Embeddings):
    """Create normalized embeddings with the all-MiniLM-L6-v2 model."""

    MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __init__(self) -> None:
        """Load the sentence transformer once for this instance."""
        try:
            model = _load_sentence_transformer(self.MODEL_NAME)
            dimension = model.get_sentence_embedding_dimension()
        except Exception as exc:
            raise RuntimeError(
                f"Could not load embedding model {self.MODEL_NAME!r}: {exc}"
            ) from exc

        if dimension != self.EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Embedding model {self.MODEL_NAME!r} returned dimension "
                f"{dimension}; expected {self.EMBEDDING_DIMENSION}."
            )

        self._model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple non-empty texts as normalized float vectors."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings")
        if not texts:
            return []
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("every document text must be a string")
        if any(not text.strip() for text in texts):
            raise ValueError("document texts must not be empty")

        try:
            embeddings = self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Could not encode document texts: {exc}") from exc

        vectors = embeddings.tolist()
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Model returned {len(vectors)} embeddings for {len(texts)} texts."
            )
        return [self._normalize_vector(vector) for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed one non-empty query as a normalized float vector."""
        if not isinstance(text, str):
            raise TypeError("query text must be a string")
        if not text.strip():
            raise ValueError("query text must not be empty")

        try:
            embedding = self._model.encode(
                text,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Could not encode query text: {exc}") from exc

        return self._normalize_vector(embedding.tolist())

    @classmethod
    def _normalize_vector(cls, vector: list[float]) -> list[float]:
        if len(vector) != cls.EMBEDDING_DIMENSION:
            raise RuntimeError(
                f"Model returned an embedding with {len(vector)} dimensions; "
                f"expected {cls.EMBEDDING_DIMENSION}."
            )

        values = [float(value) for value in vector]
        norm = sqrt(sum(value * value for value in values))
        if norm == 0:
            raise RuntimeError("Model returned a zero-length embedding vector.")
        return [value / norm for value in values]
