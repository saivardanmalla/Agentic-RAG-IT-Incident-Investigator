import json
from pathlib import Path
from typing import Any

import pytest

from backend.app.mcp.servers import metrics_server
from backend.app.mcp.servers.metrics_server import (
    MetricsDataError,
    MetricsDataStore,
    compare_metrics,
    detect_metric_anomalies,
    get_average_metric,
    get_metric_history,
    get_metrics,
    get_service_health,
)


@pytest.fixture
def samples() -> list[dict[str, Any]]:
    return [
        {
            "timestamp": f"2026-01-0{day}T00:00:00Z",
            "service": "service-a",
            "metric_name": "cpu",
            "value": value,
            "unit": "percent",
            "data_source": "historical",
        }
        for day, value in ((1, 10), (2, 11), (3, 12), (4, 100))
    ] + [
        {
            "timestamp": f"2026-01-0{day}T00:00:00Z",
            "service": "service-b",
            "metric_name": "cpu",
            "value": value,
            "unit": "percent",
            "data_source": "synthetic",
        }
        for day, value in ((1, 40), (2, 50))
    ] + [
        {
            "timestamp": "2026-01-04T00:00:00Z",
            "service": "service-a",
            "metric_name": "memory",
            "value": 90,
            "unit": "percent",
            "data_source": "historical",
        },
        {
            "timestamp": "2026-01-04T00:00:00Z",
            "service": "service-a",
            "metric_name": "request_count",
            "value": 120,
            "unit": "count",
            "data_source": "historical",
        },
    ]


@pytest.fixture
def metrics_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: list[dict[str, Any]],
) -> Path:
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps(samples), encoding="utf-8")
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, str(path))
    return path


def test_server_initialization_registers_all_tools() -> None:
    assert metrics_server.mcp.name == "it-incident-metrics"
    assert set(metrics_server.mcp._tool_manager._tools) == {
        "get_metrics",
        "get_metric_history",
        "get_average_metric",
        "detect_metric_anomalies",
        "compare_metrics",
        "get_service_health",
    }


def test_get_metrics_filters_service_and_metric_and_preserves_fields(
    metrics_file: Path,
) -> None:
    result = get_metrics("SERVICE-A", "CPU")

    assert len(result) == 4
    assert result[0] == {
        "timestamp": "2026-01-01T00:00:00Z",
        "service": "service-a",
        "metric_name": "cpu",
        "value": 10.0,
        "unit": "percent",
        "data_source": "historical",
    }


def test_get_metrics_supports_each_metric_type(metrics_file: Path) -> None:
    assert get_metrics("service-a", "request_count")[0]["value"] == 120.0
    assert get_metrics("service-not-found", "cpu") == []


def test_metric_history_filters_inclusive_time_range(metrics_file: Path) -> None:
    result = get_metric_history(
        "service-a",
        "cpu",
        "2026-01-02T00:00:00Z",
        "2026-01-03T00:00:00Z",
    )

    assert [sample["value"] for sample in result] == [11.0, 12.0]


def test_average_metric_returns_arithmetic_mean(metrics_file: Path) -> None:
    result = get_average_metric(
        "service-a",
        "cpu",
        "2026-01-01T00:00:00Z",
        "2026-01-02T00:00:00Z",
    )

    assert result["average"] == 10.5
    assert result["sample_count"] == 2
    assert result["unit"] == "percent"
    assert result["data_sources"] == ["historical"]


def test_average_metric_returns_empty_summary_without_samples(
    metrics_file: Path,
) -> None:
    result = get_average_metric(
        "unknown",
        "cpu",
        "2026-01-01T00:00:00Z",
        "2026-01-02T00:00:00Z",
    )

    assert result["average"] is None
    assert result["sample_count"] == 0


def test_anomaly_detection_uses_median_absolute_deviation(
    metrics_file: Path,
) -> None:
    result = detect_metric_anomalies("service-a", "cpu")

    assert result["method"] == "median_absolute_deviation_3x"
    assert result["sample_count"] == 4
    assert result["anomaly_count"] == 1
    assert result["anomalies"][0]["value"] == 100.0


def test_anomaly_detection_reports_insufficient_baseline(
    metrics_file: Path,
) -> None:
    result = detect_metric_anomalies("service-b", "cpu")

    assert result["anomaly_count"] == 0
    assert "At least 3 samples" in result["message"]


def test_anomaly_detection_paginates_anomaly_results(
    metrics_file: Path,
    samples: list[dict[str, Any]],
) -> None:
    samples.extend(
        [
            {
                "timestamp": "2026-01-05T00:00:00Z",
                "service": "service-a",
                "metric_name": "cpu",
                "value": 99,
                "unit": "percent",
                "data_source": "historical",
            }
        ]
    )
    metrics_file.write_text(json.dumps(samples), encoding="utf-8")

    result = detect_metric_anomalies("service-a", "cpu", limit=1, offset=1)

    assert result["anomaly_count"] == 2
    assert len(result["anomalies"]) == 1
    assert result["anomalies"][0]["value"] == 99.0


def test_compare_metrics_between_services(metrics_file: Path) -> None:
    result = compare_metrics(
        "service-a",
        "cpu",
        comparison_service="service-b",
    )

    assert result["comparisons"][0]["average"] == 33.25
    assert result["comparisons"][1]["average"] == 45.0
    assert result["average_difference"] == 11.75


def test_compare_metrics_between_time_windows(metrics_file: Path) -> None:
    result = compare_metrics(
        "service-a",
        "cpu",
        start_time="2026-01-01T00:00:00Z",
        end_time="2026-01-02T00:00:00Z",
        comparison_start_time="2026-01-03T00:00:00Z",
        comparison_end_time="2026-01-04T00:00:00Z",
    )

    assert [entry["average"] for entry in result["comparisons"]] == [10.5, 56.0]
    assert result["average_difference"] == 45.5


def test_service_health_uses_latest_values_and_thresholds(
    metrics_file: Path,
) -> None:
    result = get_service_health("service-a")

    assert result["overall_health"] == "critical"
    assert result["metrics"]["cpu"]["value"] == 100.0
    assert result["metrics"]["cpu"]["health"] == "critical"
    assert result["metrics"]["memory"]["health"] == "warning"
    assert result["metrics"]["request_count"]["health"] == "not_scored"
    assert "disk" in result["missing_metrics"]


def test_service_health_returns_unknown_when_service_has_no_samples(
    metrics_file: Path,
) -> None:
    result = get_service_health("not-found")

    assert result["overall_health"] == "unknown"
    assert len(result["missing_metrics"]) == 6


@pytest.mark.parametrize(
    ("limit", "offset", "exception"),
    [(0, 0, ValueError), (1001, 0, ValueError), (1.5, 0, TypeError), (1, -1, ValueError)],
)
def test_result_limit_validation(
    metrics_file: Path,
    limit: int,
    offset: int,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        get_metrics("service-a", limit=limit, offset=offset)


def test_result_limit_and_offset_are_applied(metrics_file: Path) -> None:
    result = get_metrics("service-a", "cpu", limit=1, offset=2)

    assert len(result) == 1
    assert result[0]["value"] == 12.0


@pytest.mark.parametrize(
    ("service", "metric_name"),
    [("", "cpu"), ("service-a", ""), ("service-a", "network")],
)
def test_invalid_service_or_metric_is_rejected(
    metrics_file: Path,
    service: str,
    metric_name: str,
) -> None:
    with pytest.raises(ValueError):
        get_metrics(service, metric_name)


@pytest.mark.parametrize(
    ("start_time", "end_time"),
    [
        ("bad-time", "2026-01-02T00:00:00Z"),
        ("2026-01-01T00:00:00", "2026-01-02T00:00:00Z"),
        ("2026-01-03T00:00:00Z", "2026-01-02T00:00:00Z"),
    ],
)
def test_invalid_time_ranges_are_rejected(
    metrics_file: Path,
    start_time: str,
    end_time: str,
) -> None:
    with pytest.raises(ValueError):
        get_metric_history("service-a", "cpu", start_time, end_time)


def test_compare_requires_second_service_or_time_window(
    metrics_file: Path,
) -> None:
    with pytest.raises(ValueError, match="comparison_service"):
        compare_metrics("service-a", "cpu")


def test_compare_time_windows_requires_both_ranges(metrics_file: Path) -> None:
    with pytest.raises(ValueError, match="required when comparing time windows"):
        compare_metrics(
            "service-a",
            "cpu",
            comparison_start_time="2026-01-03T00:00:00Z",
            comparison_end_time="2026-01-04T00:00:00Z",
        )


def test_missing_metrics_file_raises_clear_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing = tmp_path / "missing.json"
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, str(missing))

    with pytest.raises(FileNotFoundError, match="does not exist"):
        get_metrics("service-a")


def test_malformed_json_file_raises_clear_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, str(path))

    with pytest.raises(MetricsDataError, match="Invalid JSON"):
        get_metrics("service-a")


def test_invalid_json_root_raises_clear_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "root.json"
    path.write_text(json.dumps({"records": []}), encoding="utf-8")
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, str(path))

    with pytest.raises(MetricsDataError, match="root must be a list"):
        get_metrics("service-a")


def test_jsonl_support_and_malformed_records_are_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    samples: list[dict[str, Any]],
) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps(samples[0]),
                "{bad json",
                json.dumps({**samples[1], "timestamp": "invalid"}),
                json.dumps(samples[2]),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, str(path))

    results = get_metrics("service-a", "cpu")

    assert [sample["value"] for sample in results] == [10.0, 12.0]


def test_empty_json_dataset_returns_empty_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "empty.json"
    path.write_text("[]", encoding="utf-8")
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, str(path))

    assert get_metrics("service-a") == []


@pytest.mark.parametrize(
    "record",
    [
        {"timestamp": "2026-01-01T00:00:00Z"},
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "service": "service-a",
            "metric_name": "cpu",
            "value": True,
            "data_source": "historical",
        },
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "service": "service-a",
            "metric_name": "cpu",
            "value": float("nan"),
            "data_source": "historical",
        },
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "service": "service-a",
            "metric_name": "cpu",
            "value": 101,
            "data_source": "historical",
        },
    ],
)
def test_malformed_metric_records_are_skipped(record: dict[str, Any]) -> None:
    with pytest.raises((TypeError, ValueError)):
        MetricsDataStore._parse_record(record)


def test_relative_dataset_path_traversal_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(metrics_server.METRICS_FILE_ENV_VAR, "..\\secret.json")

    with pytest.raises(ValueError, match="parent-directory traversal"):
        get_metrics("service-a")


def test_secret_assignment_in_service_name_is_redacted() -> None:
    record = {
        "timestamp": "2026-01-01T00:00:00Z",
        "service": "api_key=do-not-leak extra-secret",
        "metric_name": "cpu",
        "value": 10,
        "data_source": "historical",
    }

    sample = MetricsDataStore._parse_record(record)

    assert "do-not-leak" not in json.dumps(sample.record)
    assert sample.record["service"] == "[REDACTED]"


def test_bundled_dataset_is_explicitly_synthetic() -> None:
    records = list(MetricsDataStore(metrics_server.DEFAULT_METRICS_FILE).iter_samples())

    assert len(records) == 30
    assert {sample.record["data_source"] for sample in records} == {"synthetic"}
