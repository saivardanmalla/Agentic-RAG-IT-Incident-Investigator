import json
from pathlib import Path

import pytest

from backend.app.rag.ingestion.document_loader import load_incidents

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "incidents"
    / "historical_incidents.json"
)


def _record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "incident_id": "INC001",
        "title": "Payment API HTTP 500 errors",
        "description": "Checkout requests returned HTTP 500 errors.",
        "service": "Payment API",
        "severity": "high",
        "root_cause": "Connection pool exhaustion.",
        "resolution": "Adjusted the pool and verified checkout.",
        "status": "resolved",
        "created_at": "2025-01-14T09:32:00Z",
    }
    record.update(overrides)
    return record


def _write_json(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "incidents.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_load_incidents_returns_dataset_records_and_content() -> None:
    documents = load_incidents(str(DATASET_PATH))

    assert len(documents) == 10
    assert documents[0].metadata == {
        "incident_id": "INC001",
        "service": "Payment API",
        "severity": "high",
        "status": "resolved",
        "created_at": "2025-01-14T09:32:00Z",
    }
    assert "Payment API HTTP 500 errors" in documents[0].page_content
    assert "connection pool capacity" in documents[0].page_content
    assert "Created At: 2025-01-14T09:32:00Z" in documents[0].page_content


def test_load_incidents_missing_file_raises_clear_exception(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="missing.json"):
        load_incidents(str(missing_path))


def test_load_incidents_invalid_json_raises_decode_error(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_incidents(str(path))


def test_load_incidents_empty_dataset_warns_and_returns_empty_list(
    tmp_path: Path,
) -> None:
    path = _write_json(tmp_path, [])

    with pytest.warns(UserWarning, match="empty"):
        assert load_incidents(str(path)) == []


@pytest.mark.parametrize("data", [{"incident_id": "INC001"}, "incidents", 42, None])
def test_load_incidents_invalid_root_raises_value_error(
    tmp_path: Path, data: object
) -> None:
    path = _write_json(tmp_path, data)

    with pytest.raises(ValueError, match="JSON list"):
        load_incidents(str(path))


def test_load_incidents_skips_malformed_records_with_warnings(
    tmp_path: Path,
) -> None:
    malformed = _record()
    del malformed["resolution"]
    wrong_type = _record(severity=3)
    path = _write_json(tmp_path, [_record(), malformed, wrong_type, None])

    with pytest.warns(UserWarning) as recorded_warnings:
        documents = load_incidents(str(path))

    assert len(documents) == 1
    assert len(recorded_warnings) == 3
    assert "resolution" in str(recorded_warnings[0].message)
    assert "severity" in str(recorded_warnings[1].message)
    assert "JSON object" in str(recorded_warnings[2].message)


def test_load_incidents_skips_empty_record_with_warning(tmp_path: Path) -> None:
    path = _write_json(tmp_path, [{}])

    with pytest.warns(UserWarning, match="incident_id"):
        assert load_incidents(str(path)) == []


def test_load_incidents_supports_unicode_text(tmp_path: Path) -> None:
    path = _write_json(
        tmp_path,
        [_record(description="Service recovered after café résumé processing.")],
    )

    document = load_incidents(str(path))[0]

    assert "café résumé" in document.page_content


def test_load_incidents_accepts_utf8_bom(tmp_path: Path) -> None:
    path = tmp_path / "bom.json"
    path.write_text(json.dumps([_record()]), encoding="utf-8-sig")

    assert len(load_incidents(str(path))) == 1