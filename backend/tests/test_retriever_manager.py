from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.retrieval.bm25_retriever import BM25IncidentRetriever
from backend.app.rag.retrieval.hybrid_retriever import HybridIncidentRetriever
from backend.app.rag.retrieval.retriever_manager import (
    IncidentRetrieverManager,
    SUPPORTED_STRATEGIES,
)
from backend.app.rag.retrieval.rrf_fusion import ReciprocalRankFusion
from backend.app.rag.retrieval.semantic_retriever import SemanticIncidentRetriever
from backend.app.rag.vector_store import IncidentVectorStore


def _document(incident_id: str, content: str | None = None) -> Document:
    return Document(
        page_content=content or f"Incident {incident_id}",
        metadata={"incident_id": incident_id, "service": "Test Service"},
    )


def _manager(
    semantic_results: list[Document] | None = None,
    bm25_results: list[Document] | None = None,
) -> tuple[MagicMock, MagicMock, IncidentRetrieverManager]:
    semantic = MagicMock()
    bm25 = MagicMock()
    semantic.retrieve.return_value = semantic_results if semantic_results is not None else []
    bm25.retrieve.return_value = bm25_results if bm25_results is not None else []
    return semantic, bm25, IncidentRetrieverManager(semantic, bm25)


def test_initialization_manages_existing_retrievers_and_supported_strategies() -> None:
    semantic, bm25, manager = _manager()

    assert manager.semantic_retriever is semantic
    assert manager.bm25_retriever is bm25
    assert isinstance(manager.hybrid_retriever, HybridIncidentRetriever)
    assert isinstance(manager.rrf_fusion, ReciprocalRankFusion)
    assert SUPPORTED_STRATEGIES == {"semantic", "bm25", "hybrid", "rrf"}


@pytest.mark.parametrize(
    ("strategy", "expected_source"),
    [("semantic", "semantic"), ("bm25", "bm25"), ("hybrid", "hybrid")],
)
def test_routes_selected_retriever(
    strategy: str,
    expected_source: str,
) -> None:
    document = _document("INC001")
    semantic, bm25, manager = _manager([document], [document])
    hybrid = MagicMock()
    hybrid.retrieve.return_value = [document]
    manager.hybrid_retriever = hybrid

    results = manager.retrieve("payment API issue", strategy=strategy, k=2)

    assert results == [document]
    if expected_source == "semantic":
        semantic.retrieve.assert_called_once_with("payment API issue", k=2)
        bm25.retrieve.assert_not_called()
        hybrid.retrieve.assert_not_called()
    elif expected_source == "bm25":
        bm25.retrieve.assert_called_once_with("payment API issue", k=2)
        semantic.retrieve.assert_not_called()
        hybrid.retrieve.assert_not_called()
    else:
        hybrid.retrieve.assert_called_once_with("payment API issue", k=2)
        semantic.retrieve.assert_not_called()
        bm25.retrieve.assert_not_called()


def test_default_strategy_is_hybrid_with_default_top_five() -> None:
    document = _document("INC001")
    _, _, manager = _manager()
    manager.hybrid_retriever = MagicMock()
    manager.hybrid_retriever.retrieve.return_value = [document]

    results = manager.retrieve("payment outage")

    assert results == [document]
    manager.hybrid_retriever.retrieve.assert_called_once_with("payment outage", k=5)


def test_rrf_retrieves_both_rankings_and_fuses_results() -> None:
    semantic_document = _document("INC001")
    bm25_document = _document("INC002")
    semantic, bm25, manager = _manager([semantic_document], [bm25_document])
    fusion = MagicMock()
    fusion.fuse.return_value = [semantic_document, bm25_document]
    manager.rrf_fusion = fusion

    results = manager.retrieve("database timeout", strategy="rrf", k=2)

    assert results == [semantic_document, bm25_document]
    semantic.retrieve.assert_called_once_with("database timeout", k=2)
    bm25.retrieve.assert_called_once_with("database timeout", k=2)
    fusion.fuse.assert_called_once_with(
        [semantic_document],
        [bm25_document],
        k=2,
    )


def test_invalid_strategy_is_rejected() -> None:
    semantic, bm25, manager = _manager()

    with pytest.raises(ValueError, match="Unsupported retrieval strategy"):
        manager.retrieve("incident", strategy="unknown")

    semantic.retrieve.assert_not_called()
    bm25.retrieve.assert_not_called()


@pytest.mark.parametrize("query", ["", " ", "\t"])
def test_empty_query_is_rejected(query: str) -> None:
    _, _, manager = _manager()

    with pytest.raises(ValueError, match="query must not be empty"):
        manager.retrieve(query)


def test_non_string_query_is_rejected() -> None:
    _, _, manager = _manager()

    with pytest.raises(TypeError, match="query must be a string"):
        manager.retrieve(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_is_rejected(k: int) -> None:
    _, _, manager = _manager()

    with pytest.raises(ValueError, match="k must be greater than zero"):
        manager.retrieve("incident", k=k)


@pytest.mark.parametrize("k", [1.5, True, "2"])
def test_non_integer_k_is_rejected(k: object) -> None:
    _, _, manager = _manager()

    with pytest.raises(TypeError, match="k must be an integer"):
        manager.retrieve("incident", k=k)  # type: ignore[arg-type]


def test_non_string_strategy_is_rejected() -> None:
    _, _, manager = _manager()

    with pytest.raises(TypeError, match="strategy must be a string"):
        manager.retrieve("incident", strategy=None)  # type: ignore[arg-type]


def test_strategy_selection_is_case_insensitive() -> None:
    document = _document("INC001")
    _, _, manager = _manager([document], [])

    assert manager.retrieve("payment", strategy="SEMANTIC") == [document]
    manager.semantic_retriever.retrieve.assert_called_once_with("payment", k=5)


def test_empty_results_are_returned_without_substitution() -> None:
    semantic, bm25, manager = _manager([], [])

    assert manager.retrieve("no matches", strategy="semantic") == []
    assert manager.retrieve("no matches", strategy="bm25") == []
    assert manager.retrieve("no matches", strategy="hybrid") == []
    assert manager.retrieve("no matches", strategy="rrf") == []
    semantic.retrieve.assert_called()
    bm25.retrieve.assert_called()


@pytest.mark.parametrize(
    ("strategy", "attribute", "error"),
    [
        ("semantic", "semantic_retriever", "semantic outage"),
        ("bm25", "bm25_retriever", "BM25 unavailable"),
        ("hybrid", "hybrid_retriever", "hybrid outage"),
        ("rrf", "semantic_retriever", "semantic outage"),
    ],
)
def test_retrieval_errors_include_strategy_context(
    strategy: str,
    attribute: str,
    error: str,
) -> None:
    _, _, manager = _manager()
    if attribute == "hybrid_retriever":
        manager.hybrid_retriever = MagicMock()
    retriever = getattr(manager, attribute)
    retriever.retrieve.side_effect = RuntimeError(error)

    expected_error = (
        f"semantic retrieval failed: {error}"
        if strategy == "rrf"
        else f"{strategy} retrieval failed: {error}"
    )
    with pytest.raises(RuntimeError, match=expected_error):
        manager.retrieve("incident", strategy=strategy)


def test_invalid_retriever_results_are_reported() -> None:
    _, _, manager = _manager()
    manager.semantic_retriever.retrieve.return_value = ["not a document"]

    with pytest.raises(RuntimeError, match="non-Document"):
        manager.retrieve("incident", strategy="semantic")


def test_constructor_rejects_retrievers_without_retrieve() -> None:
    with pytest.raises(TypeError, match="semantic_retriever"):
        IncidentRetrieverManager(object(), MagicMock())  # type: ignore[arg-type]


class _FakeEmbeddings(Embeddings):
    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.casefold()
        if "payment" in normalized:
            return [1.0, 0.0, 0.0]
        if "database" in normalized:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_integration_routes_all_strategies_through_existing_retrievers(
    tmp_path: Path,
) -> None:
    documents = [
        _document("INC001", "Payment API returned HTTP 500 errors."),
        _document("INC002", "Gateway rejected purchases after an outage."),
        _document("INC003", "Database connection timed out during peak traffic."),
    ]
    vector_store = IncidentVectorStore(
        collection_name="retriever_manager_test",
        persist_directory=tmp_path / "chroma_db",
        embedding_function=_FakeEmbeddings(),
    )
    vector_store.add_documents(documents)
    semantic_retriever = SemanticIncidentRetriever(vector_store)
    bm25_retriever = BM25IncidentRetriever(documents)
    manager = IncidentRetrieverManager(semantic_retriever, bm25_retriever)

    for strategy in ("semantic", "bm25", "hybrid", "rrf"):
        results = manager.retrieve("payment checkout error", strategy=strategy, k=2)
        assert len(results) <= 2
        assert all(isinstance(document, Document) for document in results)

    semantic_results = manager.retrieve("payment checkout error", strategy="semantic")
    bm25_results = manager.retrieve("payment checkout error", strategy="bm25")
    assert semantic_results
    assert bm25_results
    assert semantic_results[0].metadata["incident_id"] == "INC001"
    assert bm25_results[0].metadata["incident_id"] == "INC001"
