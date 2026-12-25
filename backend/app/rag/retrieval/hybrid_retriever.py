"""Deterministic hybrid retrieval combining semantic and BM25 results."""

import hashlib
import json
import logging
from collections.abc import Sequence

from langchain_core.documents import Document

from backend.app.rag.retrieval.bm25_retriever import BM25IncidentRetriever
from backend.app.rag.retrieval.semantic_retriever import SemanticIncidentRetriever

logger = logging.getLogger(__name__)


class HybridIncidentRetriever:
    """Combine semantic and BM25 retrieval without modifying source documents."""

    def __init__(
        self,
        semantic_retriever: SemanticIncidentRetriever,
        bm25_retriever: BM25IncidentRetriever,
    ) -> None:
        """Initialize with existing semantic and keyword retrievers."""
        if not callable(getattr(semantic_retriever, "retrieve", None)):
            raise TypeError("semantic_retriever must provide a retrieve method")
        if not callable(getattr(bm25_retriever, "retrieve", None)):
            raise TypeError("bm25_retriever must provide a retrieve method")
        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever

    @staticmethod
    def _identity(document: Document) -> str:
        try:
            serialized = json.dumps(
                {
                    "page_content": document.page_content,
                    "metadata": document.metadata,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Document metadata must be JSON-serializable for deduplication: "
                f"{exc}"
            ) from exc
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_results(
        documents: Sequence[Document],
        retriever_name: str,
    ) -> None:
        if not isinstance(documents, (list, tuple)):
            raise RuntimeError(
                f"{retriever_name} retriever must return a list of Documents."
            )
        if any(not isinstance(document, Document) for document in documents):
            raise RuntimeError(
                f"{retriever_name} retriever returned a non-Document result."
            )

    def retrieve(self, query: str, k: int = 5) -> list[Document]:
        """Retrieve, interleave, deduplicate, and truncate incident results."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        try:
            semantic_results = self.semantic_retriever.retrieve(query, k=k)
        except Exception as exc:
            logger.exception("Semantic retriever failed during hybrid search")
            raise RuntimeError(f"Semantic retriever failed: {exc}") from exc
        self._validate_results(semantic_results, "Semantic")

        try:
            bm25_results = self.bm25_retriever.retrieve(query, k=k)
        except Exception as exc:
            logger.exception("BM25 retriever failed during hybrid search")
            raise RuntimeError(f"BM25 retriever failed: {exc}") from exc
        self._validate_results(bm25_results, "BM25")

        combined: list[Document] = []
        seen: set[str] = set()
        for position in range(max(len(semantic_results), len(bm25_results))):
            for results in (semantic_results, bm25_results):
                if position >= len(results):
                    continue
                document = results[position]
                identity = self._identity(document)
                if identity not in seen:
                    seen.add(identity)
                    combined.append(document)
                    if len(combined) == k:
                        return combined
        return combined
