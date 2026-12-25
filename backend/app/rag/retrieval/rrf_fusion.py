"""Reciprocal Rank Fusion for ranked incident document results."""

import hashlib
import json

from langchain_core.documents import Document


class ReciprocalRankFusion:
    """Combine ranked document lists using the standard RRF formula."""

    def __init__(self, c: int = 60) -> None:
        """Initialize fusion with a positive rank constant ``c``."""
        if isinstance(c, bool) or not isinstance(c, int):
            raise TypeError("c must be an integer")
        if c <= 0:
            raise ValueError("c must be greater than zero")
        self.c = c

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
                "Document metadata must be JSON-serializable for deduplication: "
                f"{exc}"
            ) from exc
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def _validate_results(
        results: list[Document],
        result_name: str,
    ) -> None:
        if not isinstance(results, list):
            raise TypeError(f"{result_name} results must be a list of Documents")
        for rank, document in enumerate(results, start=1):
            if not isinstance(document, Document):
                raise TypeError(
                    f"{result_name} result at rank {rank} must be a LangChain Document"
                )

    def fuse(
        self,
        semantic_results: list[Document],
        bm25_results: list[Document],
        k: int = 5,
    ) -> list[Document]:
        """Fuse semantic and BM25 rankings into at most ``k`` Documents.

        Each unique document contributes ``1 / (c + rank)`` once per input
        ranking. Ties retain the order in which document identities first
        appeared: semantic results first, followed by BM25-only results.
        """
        self._validate_results(semantic_results, "semantic")
        self._validate_results(bm25_results, "BM25")
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        documents_by_id: dict[str, Document] = {}
        scores: dict[str, float] = {}
        first_seen_order: dict[str, int] = {}

        for ranked_results in (semantic_results, bm25_results):
            seen_in_ranking: set[str] = set()
            for rank, document in enumerate(ranked_results, start=1):
                identity = self._identity(document)
                if identity in seen_in_ranking:
                    continue
                seen_in_ranking.add(identity)

                if identity not in documents_by_id:
                    documents_by_id[identity] = document
                    scores[identity] = 0.0
                    first_seen_order[identity] = len(first_seen_order)
                scores[identity] += 1.0 / (self.c + rank)

        ranked_ids = sorted(
            scores,
            key=lambda identity: (
                -scores[identity],
                first_seen_order[identity],
            ),
        )
        return [documents_by_id[identity] for identity in ranked_ids[:k]]
