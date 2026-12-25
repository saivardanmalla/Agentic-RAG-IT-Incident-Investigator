import pytest
from langchain_core.documents import Document

from backend.app.rag.ingestion.document_chunker import chunk_documents


def test_chunk_documents_splits_with_character_limit_and_overlap() -> None:
    source_text = "0123456789" * 120
    document = Document(
        page_content=source_text,
        metadata={"incident_id": "INC001", "service": "Payment API"},
    )
    original_metadata = document.metadata.copy()

    chunks = chunk_documents([document], chunk_size=500, chunk_overlap=100)

    assert len(chunks) == 3
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)
    assert chunks[0].page_content[-100:] == chunks[1].page_content[:100]
    assert chunks[1].page_content[-100:] == chunks[2].page_content[:100]
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert all(
        chunk.metadata["incident_id"] == "INC001"
        and chunk.metadata["service"] == "Payment API"
        for chunk in chunks
    )
    assert document.metadata == original_metadata
    assert document.page_content == source_text


def test_chunk_documents_uses_requested_defaults() -> None:
    document = Document(page_content="incident " * 150)

    chunks = chunk_documents([document])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)


def test_chunk_documents_handles_empty_input() -> None:
    assert chunk_documents([]) == []


def test_chunk_documents_ignores_empty_document_content() -> None:
    assert chunk_documents([Document(page_content="", metadata={"id": "empty"})]) == []


@pytest.mark.parametrize("chunk_size", [-1, -500])
def test_chunk_documents_rejects_negative_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match="chunk_size must not be negative"):
        chunk_documents([], chunk_size=chunk_size)


def test_chunk_documents_rejects_zero_chunk_size() -> None:
    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        chunk_documents([], chunk_size=0)


def test_chunk_documents_rejects_negative_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap must not be negative"):
        chunk_documents([], chunk_overlap=-1)


@pytest.mark.parametrize("chunk_overlap", [10, 11])
def test_chunk_documents_rejects_overlap_equal_to_or_greater_than_chunk_size(
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError, match="chunk_overlap must be less than chunk_size"):
        chunk_documents([], chunk_size=10, chunk_overlap=chunk_overlap)


def test_chunk_documents_handles_multiple_documents() -> None:
    documents = [
        Document(
            page_content="A" * 24,
            metadata={"incident_id": "INC001"},
        ),
        Document(
            page_content="B" * 24,
            metadata={"incident_id": "INC002"},
        ),
    ]

    chunks = chunk_documents(documents, chunk_size=10, chunk_overlap=2)

    assert [chunk.metadata["incident_id"] for chunk in chunks] == [
        "INC001",
        "INC001",
        "INC001",
        "INC002",
        "INC002",
        "INC002",
    ]
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(6))
