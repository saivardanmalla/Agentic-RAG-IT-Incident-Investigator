"""Common strategy-based interface for incident retrieval."""

import logging

from langchain_core.documents import Document

from backend.app.rag.retrieval.bm25_retriever import BM25IncidentRetriever
from backend.app.rag.retrieval.hybrid_retriever import HybridIncidentRetriever
from backend.app.rag.retrieval.rrf_fusion import ReciprocalRankFusion
from backend.app.rag.retrieval.semantic_retriever import SemanticIncidentRetriever

logger = logging.getLogger(__name__)

SUPPORTED_STRATEGIES = frozenset({"semantic", "bm25", "hybrid", "rrf"})


class IncidentRetrieverManager:
    """Route incident queries through existing semantic and keyword retrievers."""

    def __init__(
        self,
        semantic_retriever: SemanticIncidentRetriever,
        bm25_retriever: BM25IncidentRetriever,
        hybrid_retriever: HybridIncidentRetriever | None = None,
        rrf_fusion: ReciprocalRankFusion | None = None,
    ) -> None:
        """Manage existing retriever instances without rebuilding their indexes."""
        self._validate_retriever(semantic_retriever, "semantic_retriever")
        self._validate_retriever(bm25_retriever, "bm25_retriever")
        if hybrid_retriever is not None:
            self._validate_retriever(hybrid_retriever, "hybrid_retriever")
        if rrf_fusion is not None and not callable(
            getattr(rrf_fusion, "fuse", None)
        ):
            raise TypeError("rrf_fusion must provide a fuse method")

        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.hybrid_retriever = (
            hybrid_retriever
            if hybrid_retriever is not None
            else HybridIncidentRetriever(semantic_retriever, bm25_retriever)
        )
        self.rrf_fusion = (
            rrf_fusion if rrf_fusion is not None else ReciprocalRankFusion()
        )

    @staticmethod
    def _validate_retriever(retriever: object, name: str) -> None:
        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError(f"{name} must provide a retrieve method")

    @staticmethod
    def _validate_documents(
        documents: list[Document],
        strategy: str,
    ) -> list[Document]:
        if not isinstance(documents, list):
            raise RuntimeError(f"{strategy} retrieval must return a list of Documents")
        if any(not isinstance(document, Document) for document in documents):
            raise RuntimeError(
                f"{strategy} retrieval returned a non-Document result"
            )
        return documents

    def _retrieve_from(self, strategy: str, query: str, k: int) -> list[Document]:
        retriever = {
            "semantic": self.semantic_retriever,
            "bm25": self.bm25_retriever,
            "hybrid": self.hybrid_retriever,
        }[strategy]
        try:
            documents = retriever.retrieve(query, k=k)
        except Exception as exc:
            logger.exception("%s retrieval failed", strategy)
            raise RuntimeError(f"{strategy} retrieval failed: {exc}") from exc
        return self._validate_documents(documents, strategy)

    def retrieve(
        self,
        query: str,
        strategy: str = "hybrid",
        k: int = 5,
    ) -> list[Document]:
        """Retrieve incident Documents using the selected strategy."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        if not isinstance(strategy, str):
            raise TypeError("strategy must be a string")
        normalized_strategy = strategy.casefold()
        if normalized_strategy not in SUPPORTED_STRATEGIES:
            supported = ", ".join(sorted(SUPPORTED_STRATEGIES))
            raise ValueError(
                f"Unsupported retrieval strategy {strategy!r}; "
                f"choose one of: {supported}."
            )
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("k must be an integer")
        if k <= 0:
            raise ValueError("k must be greater than zero")

        if normalized_strategy in {"semantic", "bm25", "hybrid"}:
            return self._retrieve_from(normalized_strategy, query, k)

        semantic_results = self._retrieve_from("semantic", query, k)
        bm25_results = self._retrieve_from("bm25", query, k)
        try:
            results = self.rrf_fusion.fuse(semantic_results, bm25_results, k=k)
        except Exception as exc:
            logger.exception("RRF retrieval failed")
            raise RuntimeError(f"rrf retrieval failed: {exc}") from exc
        return self._validate_documents(results, "rrf")
