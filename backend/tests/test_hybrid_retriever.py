from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.retrieval.bm25_retriever import BM25IncidentRetriever
from backend.app.rag.retrieval.hybrid_retriever import HybridIncidentRetriever
from backend.app.rag.retrieval.semantic_retriever import SemanticIncidentRetriever
from backend.app.rag.vector_store import IncidentVectorStore


def _document(incident_id: str, content: str | None = None) -> Document:
    return Document(
        page_content=content or f"Incident {incident_id}",
        metadata={"incident_id": incident_id, "service": "Test Service"},
    )


def _mock_retrievers(
    semantic_results: list[Document] | None = None,
    bm25_results: list[Document] | None = None,
) -> tuple[MagicMock, MagicMock, HybridIncidentRetriever]:
    semantic = MagicMock()
    bm25 = MagicMock()
    semantic.retrieve.return_value = semantic_results or []
    bm25.retrieve.return_value = bm25_results or []
    return semantic, bm25, HybridIncidentRetriever(semantic, bm25)


def test_hybrid_retriever_initialization() -> None:
    semantic = MagicMock()
    bm25 = MagicMock()

    retriever = HybridIncidentRetriever(semantic, bm25)

    assert retriever.semantic_retriever is semantic
    assert retriever.bm25_retriever is bm25


def test_semantic_retriever_is_called_with_query_and_top_k() -> None:
    document = _document("INC001")
    semantic, bm25, retriever = _mock_retrievers([document], [])

    assert retriever.retrieve("payment API", k=1) == [document]

    semantic.retrieve.assert_called_once_with("payment API", k=1)
    bm25.retrieve.assert_called_once_with("payment API", k=1)


def test_bm25_retriever_results_are_included() -> None:
    document = _document("INC002")
    _, bm25, retriever = _mock_retrievers([], [document])

    results = retriever.retrieve("database timeout")

    assert results == [document]
    bm25.retrieve.assert_called_once_with("database timeout", k=5)


def test_results_are_interleaved_semantic_first_deterministically() -> None:
    semantic_results = [_document("S1"), _document("S2")]
    bm25_results = [_document("B1"), _document("B2")]
    _, _, retriever = _mock_retrievers(semantic_results, bm25_results)

    results = retriever.retrieve("incident")

    assert [document.metadata["incident_id"] for document in results] == [
        "S1",
        "B1",
        "S2",
        "B2",
    ]


def test_duplicate_documents_are_removed_by_stable_identity() -> None:
    semantic_document = _document("INC001", "Payment service failed.")
    bm25_duplicate = _document("INC001", "Payment service failed.")
    bm25_only = _document("INC002", "Database connections timed out.")
    _, _, retriever = _mock_retrievers(
        [semantic_document],
        [bm25_duplicate, bm25_only],
    )

    results = retriever.retrieve("payment service failure")

    assert results == [semantic_document, bm25_only]
    assert len(results) == 2


def test_deduplication_is_independent_of_metadata_key_order() -> None:
    semantic_document = Document(
        page_content="Network connectivity failure.",
        metadata={"incident_id": "INC001", "service": "Network"},
    )
    bm25_duplicate = Document(
        page_content="Network connectivity failure.",
        metadata={"service": "Network", "incident_id": "INC001"},
    )
    _, _, retriever = _mock_retrievers(
        [semantic_document],
        [bm25_duplicate],
    )

    assert retriever.retrieve("network failure") == [semantic_document]


def test_metadata_and_content_are_preserved_without_mutating_input() -> None:
    semantic_document = _document(
        "INC001",
        "Authentication service unavailable.",
    )
    original_metadata = semantic_document.metadata.copy()
    _, _, retriever = _mock_retrievers([semantic_document], [])

    result = retriever.retrieve("authentication unavailable")[0]

    assert result is semantic_document
    assert result.page_content == "Authentication service unavailable."
    assert result.metadata == original_metadata


def test_top_k_limits_combined_results_and_is_passed_to_both_retrievers() -> None:
    semantic = [_document("S1"), _document("S2"), _document("S3")]
    bm25 = [_document("B1"), _document("B2"), _document("B3")]
    semantic_mock, bm25_mock, retriever = _mock_retrievers(semantic, bm25)

    results = retriever.retrieve("incident", k=3)

    assert [document.metadata["incident_id"] for document in results] == [
        "S1",
        "B1",
        "S2",
    ]
    semantic_mock.retrieve.assert_called_once_with("incident", k=3)
    bm25_mock.retrieve.assert_called_once_with("incident", k=3)


@pytest.mark.parametrize("query", ["", " ", "\t"])
def test_empty_query_is_rejected_before_calling_retrievers(query: str) -> None:
    semantic, bm25, retriever = _mock_retrievers()

    with pytest.raises(ValueError, match="query must not be empty"):
        retriever.retrieve(query)

    semantic.retrieve.assert_not_called()
    bm25.retrieve.assert_not_called()


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_is_rejected(k: int) -> None:
    semantic, bm25, retriever = _mock_retrievers()

    with pytest.raises(ValueError, match="k must be greater than zero"):
        retriever.retrieve("incident", k=k)

    semantic.retrieve.assert_not_called()
    bm25.retrieve.assert_not_called()


@pytest.mark.parametrize("k", [1.5, True, "3"])
def test_non_integer_k_is_rejected(k: object) -> None:
    _, _, retriever = _mock_retrievers()

    with pytest.raises(TypeError, match="k must be an integer"):
        retriever.retrieve("incident", k=k)  # type: ignore[arg-type]


def test_empty_retrieval_results_return_empty_list() -> None:
    _, _, retriever = _mock_retrievers([], [])

    assert retriever.retrieve("incident") == []


def test_semantic_retriever_failure_has_context() -> None:
    semantic, bm25, retriever = _mock_retrievers()
    semantic.retrieve.side_effect = RuntimeError("Chroma unavailable")

    with pytest.raises(RuntimeError, match="Semantic retriever failed: Chroma unavailable"):
        retriever.retrieve("incident")

    bm25.retrieve.assert_not_called()


def test_bm25_retriever_failure_has_context() -> None:
    semantic, bm25, retriever = _mock_retrievers()
    bm25.retrieve.side_effect = RuntimeError("BM25 index failed")

    with pytest.raises(RuntimeError, match="BM25 retriever failed: BM25 index failed"):
        retriever.retrieve("incident")

    semantic.retrieve.assert_called_once_with("incident", k=5)


class _FakeEmbeddings(Embeddings):
    @staticmethod
    def _embed(text: str) -> list[float]:
        if "payment" in text.casefold():
            return [1.0, 0.0, 0.0]
        if "database" in text.casefold():
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_integration_with_semantic_and_bm25_retrievers(
    tmp_path: Path,
) -> None:
    documents = [
        _document("INC001", "Payment API returned HTTP 500 errors."),
        _document("INC002", "Payment gateway rejected checkout requests."),
        _document("INC003", "Payment service experienced transaction failures."),
        _document("INC004", "Database connection timed out."),
    ]
    vector_store = IncidentVectorStore(
        collection_name="hybrid_retrieval_test",
        persist_directory=tmp_path / "chroma_db",
        embedding_function=_FakeEmbeddings(),
    )
    vector_store.add_documents(documents)
    semantic_retriever = SemanticIncidentRetriever(vector_store)
    bm25_retriever = BM25IncidentRetriever(documents)
    retriever = HybridIncidentRetriever(semantic_retriever, bm25_retriever)

    results = retriever.retrieve("payment checkout errors", k=3)

    result_ids = [document.metadata["incident_id"] for document in results]
    assert len(results) == 3
    assert len(result_ids) == len(set(result_ids))
    assert {"INC001", "INC002"}.issubset(result_ids)
