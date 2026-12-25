from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.retrieval.semantic_retriever import (
    SemanticIncidentRetriever,
)
from backend.app.rag.vector_store import IncidentVectorStore


def _documents(count: int = 5) -> list[Document]:
    return [
        Document(
            page_content=f"Historical incident {index}",
            metadata={"incident_id": f"INC{index:03}", "severity": "high"},
        )
        for index in range(count)
    ]


def test_retriever_initialization_uses_existing_vector_store() -> None:
    vector_store = MagicMock()

    retriever = SemanticIncidentRetriever(vector_store)

    assert retriever.vector_store is vector_store


def test_retrieve_returns_documents_and_preserves_metadata() -> None:
    expected_documents = _documents(2)
    vector_store = MagicMock()
    vector_store.similarity_search.return_value = expected_documents
    retriever = SemanticIncidentRetriever(vector_store)

    results = retriever.retrieve("payment failures", k=2)

    assert results == expected_documents
    assert all(isinstance(document, Document) for document in results)
    assert results[0].metadata == expected_documents[0].metadata
    vector_store.similarity_search.assert_called_once_with("payment failures", k=2)


def test_retrieve_uses_default_top_five() -> None:
    vector_store = MagicMock()
    vector_store.similarity_search.return_value = _documents(5)
    retriever = SemanticIncidentRetriever(vector_store)

    results = retriever.retrieve("database connection timeout")

    assert len(results) == 5
    vector_store.similarity_search.assert_called_once_with(
        "database connection timeout",
        k=5,
    )


def test_retrieve_passes_custom_top_k() -> None:
    vector_store = MagicMock()
    vector_store.similarity_search.return_value = _documents(3)
    retriever = SemanticIncidentRetriever(vector_store)

    results = retriever.retrieve("service outage", k=3)

    assert len(results) == 3
    vector_store.similarity_search.assert_called_once_with("service outage", k=3)


@pytest.mark.parametrize("query", ["", " ", "\t"])
def test_retrieve_rejects_empty_query(query: str) -> None:
    vector_store = MagicMock()
    retriever = SemanticIncidentRetriever(vector_store)

    with pytest.raises(ValueError, match="query must not be empty"):
        retriever.retrieve(query)

    vector_store.similarity_search.assert_not_called()


@pytest.mark.parametrize("k", [0, -1])
def test_retrieve_rejects_non_positive_k(k: int) -> None:
    vector_store = MagicMock()
    retriever = SemanticIncidentRetriever(vector_store)

    with pytest.raises(ValueError, match="k must be greater than zero"):
        retriever.retrieve("payment problem", k=k)

    vector_store.similarity_search.assert_not_called()


@pytest.mark.parametrize("k", [1.5, True, "2"])
def test_retrieve_rejects_non_integer_k(k: object) -> None:
    vector_store = MagicMock()
    retriever = SemanticIncidentRetriever(vector_store)

    with pytest.raises(TypeError, match="k must be an integer"):
        retriever.retrieve("payment problem", k=k)  # type: ignore[arg-type]

    vector_store.similarity_search.assert_not_called()


def test_retrieve_returns_empty_list_when_no_matches() -> None:
    vector_store = MagicMock()
    vector_store.similarity_search.return_value = []
    retriever = SemanticIncidentRetriever(vector_store)

    assert retriever.retrieve("unmatched incident") == []


def test_retrieve_wraps_vector_store_errors() -> None:
    vector_store = MagicMock()
    vector_store.similarity_search.side_effect = RuntimeError("database unavailable")
    retriever = SemanticIncidentRetriever(vector_store)

    with pytest.raises(
        RuntimeError,
        match="Semantic incident retrieval failed: database unavailable",
    ):
        retriever.retrieve("payment outage")


def test_retriever_rejects_invalid_vector_store() -> None:
    with pytest.raises(TypeError, match="similarity_search"):
        SemanticIncidentRetriever(object())  # type: ignore[arg-type]


class _TrackingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.queries: list[str] = []

    @staticmethod
    def _vector(text: str) -> list[float]:
        if "payment" in text.lower():
            return [1.0, 0.0, 0.0]
        if "database" in text.lower():
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._vector(text)


def test_retrieval_integrates_with_temporary_chroma_collection(
    tmp_path: Path,
) -> None:
    embeddings = _TrackingEmbeddings()
    vector_store = IncidentVectorStore(
        collection_name="semantic_retrieval_test",
        persist_directory=tmp_path / "chroma_db",
        embedding_function=embeddings,
    )
    vector_store.add_documents(
        [
            Document(
                page_content="Payment API returned HTTP 500 errors.",
                metadata={"incident_id": "INC001", "service": "Payment API"},
            ),
            Document(
                page_content="A payment gateway rejected checkout requests.",
                metadata={"incident_id": "INC002", "service": "Payment Gateway"},
            ),
            Document(
                page_content="Database connections timed out during peak load.",
                metadata={"incident_id": "INC003", "service": "Database"},
            ),
        ]
    )
    retriever = SemanticIncidentRetriever(vector_store)

    results = retriever.retrieve("payment checkout errors", k=2)

    assert embeddings.queries == ["payment checkout errors"]
    assert len(results) == 2
    assert {document.metadata["incident_id"] for document in results} == {
        "INC001",
        "INC002",
    }
    assert all(isinstance(document, Document) for document in results)
