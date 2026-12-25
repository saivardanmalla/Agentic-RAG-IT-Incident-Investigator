from pathlib import Path
from unittest.mock import MagicMock

import pytest

from backend.app.rag.embeddings import IncidentEmbeddingModel


class _ArrayResult:
    def __init__(self, values: list[float] | list[list[float]]) -> None:
        self._values = values

    def tolist(self) -> list[float] | list[list[float]]:
        return self._values


def _fake_model() -> MagicMock:
    model = MagicMock()
    model.get_sentence_embedding_dimension.return_value = 384
    raw_vector = [3.0, 4.0] + [0.0] * 382

    def encode(texts: str | list[str], **_kwargs: object) -> _ArrayResult:
        if isinstance(texts, list):
            return _ArrayResult([raw_vector.copy() for _ in texts])
        return _ArrayResult(raw_vector.copy())

    model.encode.side_effect = encode
    return model


def _model_with_mock(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[IncidentEmbeddingModel, MagicMock]:
    model = _fake_model()
    loader = MagicMock(return_value=model)
    monkeypatch.setattr(
        "backend.app.rag.embeddings._load_sentence_transformer",
        loader,
    )

    embedding_model = IncidentEmbeddingModel()

    loader.assert_called_once_with(IncidentEmbeddingModel.MODEL_NAME)
    return embedding_model, model


def test_model_initialization_and_single_load(monkeypatch: pytest.MonkeyPatch) -> None:
    embedding_model, model = _model_with_mock(monkeypatch)

    embedding_model.embed_documents(["incident"])
    embedding_model.embed_query("query")

    assert model.encode.call_count == 2


def test_embed_documents_returns_normalized_float_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_model, model = _model_with_mock(monkeypatch)

    vectors = embedding_model.embed_documents(["payment failure", "database timeout"])

    assert len(vectors) == 2
    assert all(len(vector) == 384 for vector in vectors)
    assert all(isinstance(vector, list) for vector in vectors)
    assert all(isinstance(value, float) for vector in vectors for value in vector)
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])
    assert sum(value * value for value in vectors[0]) == pytest.approx(1.0)
    assert model.encode.call_args.kwargs["normalize_embeddings"] is True


def test_embed_query_returns_normalized_float_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_model, _ = _model_with_mock(monkeypatch)

    vector = embedding_model.embed_query("Why did payment fail?")

    assert len(vector) == 384
    assert all(isinstance(value, float) for value in vector)
    assert vector[:2] == pytest.approx([0.6, 0.8])
    assert sum(value * value for value in vector) == pytest.approx(1.0)


def test_documents_and_query_have_consistent_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_model, _ = _model_with_mock(monkeypatch)

    document_vector = embedding_model.embed_documents(["incident"])[0]
    query_vector = embedding_model.embed_query("query")

    assert len(document_vector) == len(query_vector) == 384


def test_embed_documents_returns_empty_list_for_empty_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_model, model = _model_with_mock(monkeypatch)

    assert embedding_model.embed_documents([]) == []
    model.encode.assert_not_called()


@pytest.mark.parametrize(
    ("texts", "error", "message"),
    [
        (None, TypeError, "list of strings"),
        ([1], TypeError, "must be a string"),
        ([""], ValueError, "must not be empty"),
        (["  "], ValueError, "must not be empty"),
    ],
)
def test_embed_documents_rejects_invalid_input(
    monkeypatch: pytest.MonkeyPatch,
    texts: object,
    error: type[Exception],
    message: str,
) -> None:
    embedding_model, _ = _model_with_mock(monkeypatch)

    with pytest.raises(error, match=message):
        embedding_model.embed_documents(texts)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query", "error", "message"),
    [
        ("", ValueError, "must not be empty"),
        ("  ", ValueError, "must not be empty"),
        (None, TypeError, "must be a string"),
    ],
)
def test_embed_query_rejects_invalid_input(
    monkeypatch: pytest.MonkeyPatch,
    query: object,
    error: type[Exception],
    message: str,
) -> None:
    embedding_model, _ = _model_with_mock(monkeypatch)

    with pytest.raises(error, match=message):
        embedding_model.embed_query(query)  # type: ignore[arg-type]


def test_model_loading_error_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    loader = MagicMock(side_effect=OSError("download unavailable"))
    monkeypatch.setattr(
        "backend.app.rag.embeddings._load_sentence_transformer",
        loader,
    )

    with pytest.raises(RuntimeError, match="Could not load embedding model"):
        IncidentEmbeddingModel()


def test_encoding_error_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _fake_model()
    model.encode.side_effect = OSError("model failure")
    monkeypatch.setattr(
        "backend.app.rag.embeddings._load_sentence_transformer",
        MagicMock(return_value=model),
    )
    embedding_model = IncidentEmbeddingModel()

    with pytest.raises(RuntimeError, match="Could not encode document texts"):
        embedding_model.embed_documents(["incident"])


def test_embeds_task_two_document_chunks_with_mocked_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.app.rag.ingestion.document_chunker import chunk_documents
    from backend.app.rag.ingestion.document_loader import load_incidents

    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "incidents"
        / "historical_incidents.json"
    )
    chunks = chunk_documents(load_incidents(str(dataset_path)))
    embedding_model, model = _model_with_mock(monkeypatch)

    vectors = embedding_model.embed_documents(
        [chunk.page_content for chunk in chunks]
    )

    assert len(chunks) == 11
    assert len(vectors) == len(chunks)
    assert model.encode.call_args.args[0] == [chunk.page_content for chunk in chunks]
