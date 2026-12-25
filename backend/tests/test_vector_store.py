from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    IncidentVectorStore,
)


class _FakeEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if "payment" in lowered:
            return [1.0, 0.0, 0.0]
        if "database" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _make_store(
    tmp_path: Path,
    *,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> IncidentVectorStore:
    return IncidentVectorStore(
        collection_name=collection_name,
        persist_directory=tmp_path / "chroma_db",
        embedding_function=_FakeEmbeddings(),
    )


def _documents() -> list[Document]:
    return [
        Document(
            page_content="Payment API returned HTTP 500 errors.",
            metadata={
                "incident_id": "INC001",
                "service": "Payment API",
                "severity": "high",
                "chunk_index": 0,
            },
        ),
        Document(
            page_content="Database connection timed out.",
            metadata={
                "incident_id": "INC002",
                "service": "Database",
                "severity": "critical",
                "chunk_index": 1,
            },
        ),
    ]


def test_vector_store_initialization_creates_persistent_collection(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path, collection_name="test_incidents")

    assert store.collection_name == "test_incidents"
    assert store.persist_directory == tmp_path / "chroma_db"
    assert store._vector_store is not None
    assert store._vector_store._collection.name == "test_incidents"
    assert store.persist_directory.exists()
    assert DEFAULT_PERSIST_DIRECTORY.name == "chroma_db"


def test_add_documents_preserves_metadata_and_searches_similarly(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    documents = _documents()

    store.add_documents(documents)
    results = store.similarity_search("payment outage", k=1)

    assert len(results) == 1
    assert results[0].page_content == documents[0].page_content
    assert results[0].metadata == documents[0].metadata


def test_add_documents_empty_input_is_a_no_op(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    assert store.add_documents([]) is None
    assert store._vector_store is not None
    assert store._vector_store._collection.count() == 0


def test_add_documents_rejects_empty_content(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    with pytest.raises(ValueError, match="empty page_content"):
        store.add_documents([Document(page_content="  ")])


def test_similarity_search_rejects_empty_query(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    with pytest.raises(ValueError, match="query must not be empty"):
        store.similarity_search(" ")


@pytest.mark.parametrize("k", [0, -1])
def test_similarity_search_rejects_non_positive_k(tmp_path: Path, k: int) -> None:
    store = _make_store(tmp_path)

    with pytest.raises(ValueError, match="k must be greater than zero"):
        store.similarity_search("payment", k=k)


def test_similarity_search_rejects_non_integer_k(tmp_path: Path) -> None:
    store = _make_store(tmp_path)

    with pytest.raises(TypeError, match="k must be an integer"):
        store.similarity_search("payment", k=1.5)  # type: ignore[arg-type]


def test_adding_same_document_twice_does_not_duplicate_it(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    documents = [_documents()[0]]

    store.add_documents(documents)
    store.add_documents(documents)

    assert store._vector_store is not None
    assert store._vector_store._collection.count() == 1


def test_collection_deletion_removes_collection_and_can_recreate(
    tmp_path: Path,
) -> None:
    store = _make_store(tmp_path)
    store.add_documents([_documents()[0]])

    store.delete_collection()

    assert store.collection_name not in store._client.list_collections()
    store.add_documents([_documents()[1]])
    assert store._vector_store is not None
    assert store._vector_store._collection.count() == 1


def test_persisted_collection_is_available_to_new_store(tmp_path: Path) -> None:
    first_store = _make_store(tmp_path, collection_name="persisted_incidents")
    first_store.add_documents([_documents()[0]])

    reopened_store = IncidentVectorStore(
        collection_name="persisted_incidents",
        persist_directory=tmp_path / "chroma_db",
        embedding_function=_FakeEmbeddings(),
    )

    results = reopened_store.similarity_search("payment", k=1)

    assert len(results) == 1
    assert results[0].metadata["incident_id"] == "INC001"


def test_task_one_and_two_chunks_can_be_stored(tmp_path: Path) -> None:
    from backend.app.rag.ingestion.document_chunker import chunk_documents
    from backend.app.rag.ingestion.document_loader import load_incidents

    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "incidents"
        / "historical_incidents.json"
    )
    chunks = chunk_documents(load_incidents(str(dataset_path)))
    store = _make_store(tmp_path)

    store.add_documents(chunks)

    assert store._vector_store is not None
    assert store._vector_store._collection.count() == len(chunks) == 11
