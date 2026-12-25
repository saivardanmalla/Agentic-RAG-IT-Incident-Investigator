import pytest
from langchain_core.documents import Document

from backend.app.rag.retrieval.bm25_retriever import BM25IncidentRetriever


def _documents() -> list[Document]:
    return [
        Document(
            page_content=(
                "Payment API returned HTTP 500 errors after a recent release."
            ),
            metadata={"incident_id": "INC001", "service": "Payment API"},
        ),
        Document(
            page_content=(
                "Database connection timeout interrupted checkout processing."
            ),
            metadata={"incident_id": "INC002", "service": "Database"},
        ),
        Document(
            page_content=(
                "Authentication service unavailable; users could not sign in."
            ),
            metadata={"incident_id": "INC003", "service": "Authentication"},
        ),
        Document(
            page_content=(
                "Payment API response latency increased during peak traffic."
            ),
            metadata={"incident_id": "INC004", "service": "Payment API"},
        ),
    ]


def test_initialization_builds_retriever() -> None:
    documents = _documents()

    retriever = BM25IncidentRetriever(documents)

    assert retriever._bm25 is not None
    assert len(retriever._documents) == len(documents)


def test_successful_keyword_retrieval_returns_relevant_document() -> None:
    retriever = BM25IncidentRetriever(_documents())

    results = retriever.retrieve("database connection timeout")

    assert results[0].metadata["incident_id"] == "INC002"


def test_exact_keyword_retrieval() -> None:
    retriever = BM25IncidentRetriever(_documents())

    results = retriever.retrieve("500")

    assert [document.metadata["incident_id"] for document in results] == ["INC001"]


def test_error_message_retrieval() -> None:
    retriever = BM25IncidentRetriever(_documents())

    results = retriever.retrieve("HTTP 500 errors")

    assert results
    assert results[0].metadata["incident_id"] == "INC001"


def test_service_name_retrieval() -> None:
    retriever = BM25IncidentRetriever(_documents())

    results = retriever.retrieve("Authentication Service")

    assert results[0].metadata["incident_id"] == "INC003"


def test_retrieval_respects_top_k() -> None:
    retriever = BM25IncidentRetriever(_documents())

    results = retriever.retrieve("payment API", k=1)

    assert len(results) == 1
    assert results[0].metadata["incident_id"] in {"INC001", "INC004"}


def test_retrieval_preserves_document_metadata() -> None:
    source_document = _documents()[0]
    original_content = source_document.page_content
    original_metadata = source_document.metadata.copy()
    retriever = BM25IncidentRetriever([source_document])

    result = retriever.retrieve("payment")[0]

    assert result is source_document
    assert result.page_content == original_content
    assert result.metadata == original_metadata


@pytest.mark.parametrize("query", ["", " ", "\t"])
def test_retrieve_rejects_empty_query(query: str) -> None:
    retriever = BM25IncidentRetriever(_documents())

    with pytest.raises(ValueError, match="query must not be empty"):
        retriever.retrieve(query)


@pytest.mark.parametrize("k", [0, -1])
def test_retrieve_rejects_non_positive_k(k: int) -> None:
    retriever = BM25IncidentRetriever(_documents())

    with pytest.raises(ValueError, match="k must be greater than zero"):
        retriever.retrieve("payment", k=k)


@pytest.mark.parametrize("k", [1.5, True, "2"])
def test_retrieve_rejects_non_integer_k(k: object) -> None:
    retriever = BM25IncidentRetriever(_documents())

    with pytest.raises(TypeError, match="k must be an integer"):
        retriever.retrieve("payment", k=k)  # type: ignore[arg-type]


def test_empty_document_collection_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least one Document"):
        BM25IncidentRetriever([])


def test_document_with_empty_content_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty page_content"):
        BM25IncidentRetriever([Document(page_content="  ")])


def test_no_match_returns_empty_list() -> None:
    retriever = BM25IncidentRetriever(_documents())

    assert retriever.retrieve("redis cache outage") == []


def test_retrieval_is_case_insensitive() -> None:
    retriever = BM25IncidentRetriever(_documents())

    lower_case = retriever.retrieve("payment api")
    upper_case = retriever.retrieve("PAYMENT API")

    assert [doc.metadata["incident_id"] for doc in lower_case] == [
        doc.metadata["incident_id"] for doc in upper_case
    ]
