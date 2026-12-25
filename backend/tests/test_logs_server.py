import json
from pathlib import Path

import pytest

from backend.app.mcp.servers import logs_server
from backend.app.mcp.servers.logs_server import (
    JsonlLogReader,
    get_logs_by_service,
    get_logs_by_time_range,
    get_recent_logs,
    filter_logs_by_level,
    search_logs,
)


@pytest.fixture
def log_records() -> list[dict[str, object]]:
    return [
        {
            "timestamp": "2025-01-01T08:00:00Z",
            "level": "INFO",
            "service": "Order API",
            "message": "Payment request completed",
            "request_id": "req-001",
        },
        {
            "timestamp": "2025-01-01T09:00:00+00:00",
            "level": "WARNING",
            "service": "Payment API",
            "message": "Payment retry scheduled",
            "attempt": 2,
        },
        {
            "timestamp": "2025-01-01T10:00:00Z",
            "level": "ERROR",
            "service": "Payment API",
            "message": (
                "Payment failed password=supersecret "
                "Authorization: Bearer abc.def.token"
            ),
            "api_key": "sensitive-api-key",
            "environment_variables": {"NVIDIA_API_KEY": "another-secret"},
            "details": "token: nested-secret",
        },
        {
            "timestamp": "2025-01-02T10:00:00Z",
            "level": "CRITICAL",
            "service": "Database",
            "message": "Database unavailable token=critical-secret",
        },
        {
            "timestamp": "2025-01-02T11:00:00Z",
            "level": "INFO",
            "service": "Authentication",
            "message": "Login success",
        },
    ]


@pytest.fixture
def log_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    log_records: list[dict[str, object]],
) -> Path:
    path = tmp_path / "application.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in log_records),
        encoding="utf-8",
    )
    monkeypatch.setenv(logs_server.LOG_FILE_ENV_VAR, str(path))
    return path


def test_mcp_server_initialization_registers_all_tools() -> None:
    assert logs_server.mcp.name == "it-incident-logs"
    assert set(logs_server.mcp._tool_manager._tools) == {
        "search_logs",
        "get_recent_logs",
        "filter_logs_by_level",
        "get_logs_by_service",
        "get_logs_by_time_range",
    }


def test_search_logs_matches_query_and_returns_no_match(
    log_file: Path,
) -> None:
    results = search_logs("PAYMENT")
    no_matches = search_logs("no-such-event")

    assert len(results) == 3
    assert all("payment" in item["message"].casefold() for item in results)
    assert no_matches == []


def test_get_recent_logs_returns_latest_first(log_file: Path) -> None:
    results = get_recent_logs(limit=2)

    assert [item["timestamp"] for item in results] == [
        "2025-01-02T11:00:00Z",
        "2025-01-02T10:00:00Z",
    ]


def test_filter_logs_by_level(log_file: Path) -> None:
    results = filter_logs_by_level("error")

    assert len(results) == 1
    assert results[0]["level"] == "ERROR"
    assert results[0]["service"] == "Payment API"


def test_get_logs_by_service_is_case_insensitive_exact_match(
    log_file: Path,
) -> None:
    results = get_logs_by_service("payment api")

    assert len(results) == 2
    assert all(item["service"] == "Payment API" for item in results)


def test_get_logs_by_time_range_is_inclusive(log_file: Path) -> None:
    results = get_logs_by_time_range(
        "2025-01-01T09:00:00Z",
        "2025-01-01T10:00:00+00:00",
    )

    assert [item["level"] for item in results] == ["WARNING", "ERROR"]


def test_pagination_and_result_limit_are_applied(log_file: Path) -> None:
    results = search_logs("payment", limit=1, offset=1)
    recent_page = get_recent_logs(limit=2, offset=1)

    assert len(results) == 1
    assert results[0]["level"] == "WARNING"
    assert [item["timestamp"] for item in recent_page] == [
        "2025-01-02T10:00:00Z",
        "2025-01-01T10:00:00Z",
    ]


def test_missing_log_file_raises_clear_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_path = tmp_path / "missing.jsonl"
    monkeypatch.setenv(logs_server.LOG_FILE_ENV_VAR, str(missing_path))

    with pytest.raises(FileNotFoundError, match="does not exist"):
        get_recent_logs()


def test_malformed_jsonl_and_invalid_record_timestamp_are_skipped(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "partially-malformed.jsonl"
    valid_record = {
        "timestamp": "2025-01-01T00:00:00Z",
        "level": "INFO",
        "service": "Test",
        "message": "valid",
    }
    bad_timestamp = {**valid_record, "timestamp": "not-a-timestamp"}
    path.write_text(
        "{malformed json}\n"
        + json.dumps(bad_timestamp)
        + "\n"
        + json.dumps(valid_record)
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(logs_server.LOG_FILE_ENV_VAR, str(path))

    results = get_recent_logs()

    assert len(results) == 1
    assert results[0]["message"] == "valid"
    assert "Skipping malformed log record" in caplog.text


def test_invalid_record_shapes_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "invalid-records.jsonl"
    path.write_text(
        json.dumps(["not", "an", "object"])
        + "\n"
        + json.dumps({"timestamp": "2025-01-01T00:00:00Z"})
        + "\n",
        encoding="utf-8",
    )

    assert JsonlLogReader(path).get_recent_logs() == []


@pytest.mark.parametrize(
    ("query", "error", "message"),
    [
        (" ", ValueError, "query must not be empty"),
        (None, TypeError, "query must be a string"),
    ],
)
def test_search_validates_query(
    log_file: Path,
    query: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        search_logs(query)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("level", "error", "message"),
    [
        ("TRACE", ValueError, "level must be one of"),
        ("", ValueError, "level must be one of"),
        (None, TypeError, "level must be a string"),
    ],
)
def test_level_filter_validates_level(
    log_file: Path,
    level: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        filter_logs_by_level(level)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("limit", "offset", "error", "message"),
    [
        (0, 0, ValueError, "limit must be between"),
        (1001, 0, ValueError, "limit must be between"),
        (1.5, 0, TypeError, "limit must be an integer"),
        (1, -1, ValueError, "offset must be between"),
        (1, True, TypeError, "offset must be an integer"),
    ],
)
def test_pagination_validation(
    log_file: Path,
    limit: object,
    offset: object,
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        get_recent_logs(
            limit=limit,  # type: ignore[arg-type]
            offset=offset,  # type: ignore[arg-type]
        )


def test_service_filter_validates_service(log_file: Path) -> None:
    with pytest.raises(ValueError, match="service must not be empty"):
        get_logs_by_service(" ")


@pytest.mark.parametrize(
    ("start_time", "end_time", "message"),
    [
        ("bad-time", "2025-01-02T00:00:00Z", "valid ISO 8601 timestamp"),
        ("2025-01-01T00:00:00", "2025-01-02T00:00:00Z", "include a timezone"),
        (
            "2025-01-02T00:00:00Z",
            "2025-01-01T00:00:00Z",
            "start_time must be earlier",
        ),
    ],
)
def test_time_range_validates_timestamps(
    log_file: Path,
    start_time: str,
    end_time: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        get_logs_by_time_range(start_time, end_time)


def test_sensitive_values_and_fields_are_redacted(log_file: Path) -> None:
    all_results = get_recent_logs(limit=20)
    serialized = json.dumps(all_results)

    for secret in (
        "supersecret",
        "abc.def.token",
        "sensitive-api-key",
        "another-secret",
        "nested-secret",
        "critical-secret",
    ):
        assert secret not in serialized
    assert all_results[2]["api_key"] == "[REDACTED]"
    assert all_results[2]["environment_variables"] == "[REDACTED]"
    assert all_results[2]["details"] == "token: [REDACTED]"
    assert "password=[REDACTED]" in all_results[2]["message"]
    assert "Authorization: [REDACTED]" in all_results[2]["message"]
