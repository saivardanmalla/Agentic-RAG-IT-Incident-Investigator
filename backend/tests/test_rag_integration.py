import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from backend.app.rag.embeddings import IncidentEmbeddingModel
from backend.app.rag.ingestion.document_chunker import chunk_documents
from backend.app.rag.ingestion.document_loader import load_incidents
from backend.app.rag.rag_chain import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    IncidentRAGChain,
    IncidentRAGResponse,
)
from backend.app.rag.retrieval.bm25_retriever import BM25IncidentRetriever
from backend.app.rag.retrieval.hybrid_retriever import HybridIncidentRetriever
from backend.app.rag.retrieval.retriever_manager import IncidentRetrieverManager
from backend.app.rag.retrieval.rrf_fusion import ReciprocalRankFusion
from backend.app.rag.retrieval.semantic_retriever import SemanticIncidentRetriever
from backend.app.rag.vector_store import IncidentVectorStore

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "incidents"
    / "historical_incidents.json"
)


class _FakeArray:
    def __init__(self, values: list[float] | list[list[float]]) -> None:
        self._values = values

    def tolist(self) -> list[float] | list[list[float]]:
        return self._values


class _DeterministicSentenceModel:
    def get_sentence_embedding_dimension(self) -> int:
        return 384

    @staticmethod
    def _encode_one(text: str) -> list[float]:
        lowered = text.casefold()
        token_indices: set[int] = set()
        if "payment" in lowered:
            token_indices.add(0)
        if "database" in lowered or "connection" in lowered:
            token_indices.add(1)
        if "authentication" in lowered or "login" in lowered:
            token_indices.add(2)
        if "redis" in lowered or "cache" in lowered:
            token_indices.add(3)
        if "http" in lowered or "500" in lowered:
            token_indices.add(4)
        if not token_indices:
            token_indices.add(5)
        vector = [0.0] * 384
        for token_index in token_indices:
            vector[token_index] = 1.0
        return vector

    def encode(
        self,
        texts: str | list[str],
        **_kwargs: object,
    ) -> _FakeArray:
        if isinstance(texts, str):
            return _FakeArray(self._encode_one(texts))
        return _FakeArray([self._encode_one(text) for text in texts])


@pytest.fixture
def incident_documents() -> list[Document]:
    return load_incidents(str(DATASET_PATH))


@pytest.fixture
def fake_embedding_model(
    monkeypatch: pytest.MonkeyPatch,
) -> IncidentEmbeddingModel:
    monkeypatch.setattr(
        "backend.app.rag.embeddings._load_sentence_transformer",
        lambda _model_name: _DeterministicSentenceModel(),
    )
    return IncidentEmbeddingModel()


@pytest.fixture
def rag_pipeline(
    tmp_path: Path,
    incident_documents: list[Document],
    fake_embedding_model: IncidentEmbeddingModel,
) -> SimpleNamespace:
    chunks = chunk_documents(incident_documents)
    vector_store = IncidentVectorStore(
        collection_name="rag_integration",
        persist_directory=tmp_path / "chroma_db",
        embedding_function=fake_embedding_model,
    )
    vector_store.add_documents(chunks)
    semantic_retriever = SemanticIncidentRetriever(vector_store)
    bm25_retriever = BM25IncidentRetriever(chunks)
    hybrid_retriever = HybridIncidentRetriever(
        semantic_retriever,
        bm25_retriever,
    )
    fusion = ReciprocalRankFusion()
    manager = IncidentRetrieverManager(
        semantic_retriever,
        bm25_retriever,
        hybrid_retriever=hybrid_retriever,
        rrf_fusion=fusion,
    )
    llm = MagicMock()
    llm.invoke.return_value = (
        "The Payment API returned HTTP 500 errors after deployment and the "
        "connection pool was exhausted [INC001]."
    )
    chain = IncidentRAGChain(manager, llm)
    return SimpleNamespace(
        chunks=chunks,
        embedding_model=fake_embedding_model,
        vector_store=vector_store,
        semantic_retriever=semantic_retriever,
        bm25_retriever=bm25_retriever,
        hybrid_retriever=hybrid_retriever,
        fusion=fusion,
        manager=manager,
        llm=llm,
        chain=chain,
    )


def test_document_ingestion_validation_chunking_and_metadata(
    incident_documents: list[Document],
) -> None:
    assert len(incident_documents) == 10
    assert all(isinstance(document, Document) for document in incident_documents)
    assert incident_documents[0].metadata["incident_id"] == "INC001"
    assert incident_documents[0].metadata["service"] == "Payment API"

    chunks = chunk_documents(incident_documents)

    assert chunks
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)
    assert all("incident_id" in chunk.metadata for chunk in chunks)
    assert all("chunk_index" in chunk.metadata for chunk in chunks)
    assert {chunk.metadata["incident_id"] for chunk in chunks} == {
        document.metadata["incident_id"] for document in incident_documents
    }


def test_embedding_generation_for_pipeline_chunks(
    rag_pipeline: SimpleNamespace,
) -> None:
    texts = [chunk.page_content for chunk in rag_pipeline.chunks]

    embeddings = rag_pipeline.embedding_model.embed_documents(texts)

    assert len(embeddings) == len(rag_pipeline.chunks)
    assert all(len(embedding) == 384 for embedding in embeddings)
    assert all(
        all(isinstance(value, float) for value in embedding)
        for embedding in embeddings
    )
    assert all(
        sum(value * value for value in embedding) == pytest.approx(1.0)
        for embedding in embeddings
    )


def test_chroma_storage_semantic_search_and_persistence(
    tmp_path: Path,
    incident_documents: list[Document],
    fake_embedding_model: IncidentEmbeddingModel,
) -> None:
    chunks = chunk_documents(incident_documents)
    persist_directory = tmp_path / "persistent_test_db"
    first_store = IncidentVectorStore(
        collection_name="persistence_integration",
        persist_directory=persist_directory,
        embedding_function=fake_embedding_model,
    )
    first_store.add_documents(chunks)

    reopened_store = IncidentVectorStore(
        collection_name="persistence_integration",
        persist_directory=persist_directory,
        embedding_function=fake_embedding_model,
    )
    results = SemanticIncidentRetriever(reopened_store).retrieve(
        "Payment API HTTP 500",
        k=3,
    )

    assert results
    assert len(results) <= 3
    assert any(document.metadata["incident_id"] == "INC001" for document in results)
    payment_result = next(
        document for document in results
        if document.metadata["incident_id"] == "INC001"
    )
    assert payment_result.metadata["service"] == "Payment API"
    assert persist_directory.exists()


@pytest.mark.parametrize("strategy", ["semantic", "bm25", "hybrid", "rrf"])
def test_all_retrieval_strategies_through_manager(
    rag_pipeline: SimpleNamespace,
    strategy: str,
) -> None:
    results = rag_pipeline.manager.retrieve(
        "Payment API HTTP 500 errors",
        strategy=strategy,
        k=3,
    )

    assert results
    assert len(results) <= 3
    assert all(isinstance(document, Document) for document in results)
    assert any(document.metadata["incident_id"] == "INC001" for document in results)


def test_manager_top_k_and_results_consistent_across_strategies(
    rag_pipeline: SimpleNamespace,
) -> None:
    for strategy in ("semantic", "bm25", "hybrid", "rrf"):
        results = rag_pipeline.manager.retrieve(
            "Payment API HTTP 500 errors",
            strategy=strategy,
            k=1,
        )
        assert len(results) <= 1


def test_complete_rag_chain_retrieves_formats_and_cites_evidence(
    rag_pipeline: SimpleNamespace,
) -> None:
    response = rag_pipeline.chain.invoke(
        "Why did the Payment API return HTTP 500 errors?",
        strategy="hybrid",
        k=3,
    )

    assert isinstance(response, IncidentRAGResponse)
    assert response.question == "Why did the Payment API return HTTP 500 errors?"
    assert response.retrieval_strategy == "hybrid"
    assert response.retrieved_documents
    assert "INC001" in response.source_incident_ids
    assert "INC001" in response.answer
    assert "Payment API" in response.answer
    assert rag_pipeline.llm.invoke.call_count == 1
    prompt = rag_pipeline.llm.invoke.call_args.args[0]
    assert "Historical incident evidence:" in prompt
    assert "Root Cause:" in prompt
    assert "[INC001]" in prompt


def test_missing_dataset_reports_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.json"):
        load_incidents(str(tmp_path / "missing.json"))


def test_invalid_json_reports_decode_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{bad json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_incidents(str(path))


def test_empty_incident_collection_has_no_semantic_matches(
    tmp_path: Path,
    fake_embedding_model: IncidentEmbeddingModel,
) -> None:
    empty_dataset = tmp_path / "empty.json"
    empty_dataset.write_text("[]", encoding="utf-8")
    with pytest.warns(UserWarning, match="empty"):
        incidents = load_incidents(str(empty_dataset))
    chunks = chunk_documents(incidents)
    store = IncidentVectorStore(
        collection_name="empty_integration",
        persist_directory=tmp_path / "empty_db",
        embedding_function=fake_embedding_model,
    )
    store.add_documents(chunks)

    assert chunks == []
    assert SemanticIncidentRetriever(store).retrieve("Payment API") == []


def test_invalid_query_is_rejected_by_complete_chain(
    rag_pipeline: SimpleNamespace,
) -> None:
    rag_pipeline.manager.retrieve = MagicMock()

    with pytest.raises(ValueError, match="question must not be empty"):
        rag_pipeline.chain.invoke(" ")

    rag_pipeline.manager.retrieve.assert_not_called()
    rag_pipeline.llm.invoke.assert_not_called()


def test_vector_store_initialization_failure_is_clear(
    tmp_path: Path,
    fake_embedding_model: IncidentEmbeddingModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "backend.app.rag.vector_store.chromadb.PersistentClient",
        MagicMock(side_effect=OSError("database unavailable")),
    )

    with pytest.raises(RuntimeError, match="Could not initialize ChromaDB"):
        IncidentVectorStore(
            collection_name="failing_collection",
            persist_directory=tmp_path / "failing_db",
            embedding_function=fake_embedding_model,
        )


def test_retriever_failure_propagates_through_chain_with_context(
    rag_pipeline: SimpleNamespace,
) -> None:
    rag_pipeline.vector_store.similarity_search = MagicMock(
        side_effect=RuntimeError("query failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Could not retrieve incident evidence",
    ):
        rag_pipeline.chain.invoke(
            "Why did payment fail?",
            strategy="semantic",
        )


def test_mock_llm_failure_is_reported_without_external_calls(
    rag_pipeline: SimpleNamespace,
) -> None:
    rag_pipeline.llm.invoke.side_effect = OSError("mock provider failure")

    with pytest.raises(
        RuntimeError,
        match="Could not generate an incident answer",
    ):
        rag_pipeline.chain.invoke("Why did payment fail?")

    assert rag_pipeline.llm.invoke.call_count == 1


def test_complete_chain_returns_insufficient_evidence_without_llm(
    tmp_path: Path,
    incident_documents: list[Document],
    fake_embedding_model: IncidentEmbeddingModel,
) -> None:
    store = IncidentVectorStore(
        collection_name="no_evidence_integration",
        persist_directory=tmp_path / "no_evidence_db",
        embedding_function=fake_embedding_model,
    )
    semantic = SemanticIncidentRetriever(store)
    bm25 = BM25IncidentRetriever(incident_documents)
    manager = IncidentRetrieverManager(semantic, bm25)
    llm = MagicMock()
    chain = IncidentRAGChain(manager, llm)

    response = chain.invoke(
        "unmatchedkeyword",
        strategy="hybrid",
        k=5,
    )

    assert response.answer == INSUFFICIENT_EVIDENCE_ANSWER
    assert response.retrieved_documents == []
    assert response.source_incident_ids == []
    llm.invoke.assert_not_called()
