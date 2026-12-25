"""MCP tools for investigating historical application and infrastructure metrics."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import statistics
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

DEFAULT_METRICS_FILE = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "metrics"
    / "historical_metrics.json"
)
METRICS_FILE_ENV_VAR = "MCP_METRICS_FILE"
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
MAX_OFFSET = 100_000
METRIC_UNITS = {
    "cpu": "percent",
    "memory": "percent",
    "disk": "percent",
    "request_count": "count",
    "latency": "ms",
    "error_rate": "percent",
}
PERCENT_METRICS = frozenset({"cpu", "memory", "disk", "error_rate"})
HEALTH_THRESHOLDS = {
    "cpu": (80.0, 90.0),
    "memory": (85.0, 95.0),
    "disk": (90.0, 95.0),
    "latency": (1000.0, 3000.0),
    "error_rate": (5.0, 10.0),
}
_SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(password|passwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|
       token|credential|authorization|private[_-]?key)\b
    (\s*[:=]\s*)
    ("[^"]*"|'[^']*'|Bearer\s+[^\s,;]+|[^\s,;]+)
    """
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")

mcp = FastMCP(
    "it-incident-metrics",
    instructions=(
        "Investigate historical metric samples from the configured local dataset. "
        "The bundled dataset is synthetic and does not represent live monitoring."
    ),
)


class MetricsDataError(RuntimeError):
    """Raised when a configured metrics dataset cannot be read or decoded."""


@dataclass(frozen=True)
class _MetricSample:
    timestamp: datetime
    record: dict[str, Any]


def _parse_timestamp(value: object, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO 8601 timestamp")
    normalized = value.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValueError(
            f"{field_name} must be a valid ISO 8601 timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _sanitize_string(value: str) -> str:
    if _BEARER_TOKEN.search(value) or _SECRET_ASSIGNMENT.search(value):
        return "[REDACTED]"
    return value


def _validate_pagination(limit: int, offset: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("offset must be an integer")
    if not 0 <= offset <= MAX_OFFSET:
        raise ValueError(f"offset must be between 0 and {MAX_OFFSET}")


def _resolve_metrics_path() -> Path:
    """Resolve the configured dataset path without accepting relative traversal."""
    configured = os.environ.get(METRICS_FILE_ENV_VAR)
    if not configured:
        return DEFAULT_METRICS_FILE
    candidate = Path(configured)
    if not candidate.is_absolute():
        if ".." in candidate.parts:
            raise ValueError(
                f"{METRICS_FILE_ENV_VAR} must not contain parent-directory traversal"
            )
        candidate = DEFAULT_METRICS_FILE.parent / candidate
    resolved = candidate.resolve()
    if resolved.suffix.casefold() not in {".json", ".jsonl"}:
        raise ValueError(f"{METRICS_FILE_ENV_VAR} must reference a .json or .jsonl file")
    return resolved


class MetricsDataStore:
    """Read and validate local JSON-array or JSONL metric sample files."""

    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)
        if self.file_path.suffix.casefold() not in {".json", ".jsonl"}:
            raise ValueError("metrics file must have a .json or .jsonl extension")

    def iter_samples(self) -> Iterator[_MetricSample]:
        """Yield validated metric samples, logging and skipping malformed rows."""
        try:
            with self.file_path.open("r", encoding="utf-8-sig") as file:
                if self.file_path.suffix.casefold() == ".json":
                    try:
                        raw_records = json.load(file)
                    except json.JSONDecodeError as exc:
                        raise MetricsDataError(
                            f"Invalid JSON in metrics file at line {exc.lineno}, "
                            f"column {exc.colno}"
                        ) from exc
                    if not isinstance(raw_records, list):
                        raise MetricsDataError(
                            "JSON metrics file root must be a list of records"
                        )
                    for index, raw_record in enumerate(raw_records, start=1):
                        sample = self._parse_or_skip(raw_record, index)
                        if sample is not None:
                            yield sample
                else:
                    for line_number, line in enumerate(file, start=1):
                        if not line.strip():
                            continue
                        try:
                            raw_record = json.loads(line)
                        except json.JSONDecodeError as exc:
                            logger.warning(
                                "Skipping malformed metric record at line %d: "
                                "invalid JSON at column %d",
                                line_number,
                                exc.colno,
                            )
                            continue
                        sample = self._parse_or_skip(raw_record, line_number)
                        if sample is not None:
                            yield sample
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Configured metrics file does not exist: {self.file_path}"
            ) from exc
        except OSError as exc:
            raise MetricsDataError(
                "Could not read configured metrics file: "
                f"{exc.strerror or 'operating system error'}"
            ) from exc

    @classmethod
    def _parse_or_skip(
        cls,
        raw_record: object,
        record_number: int,
    ) -> _MetricSample | None:
        try:
            return cls._parse_record(raw_record)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Skipping malformed metric record %d: %s",
                record_number,
                exc,
            )
            return None

    @staticmethod
    def _parse_record(raw_record: object) -> _MetricSample:
        if not isinstance(raw_record, dict):
            raise ValueError("record must be a JSON object")
        for field in ("timestamp", "service", "metric_name", "value", "data_source"):
            if field not in raw_record:
                raise ValueError(f"record is missing required field {field!r}")

        timestamp = _parse_timestamp(raw_record["timestamp"], "timestamp")
        service = raw_record["service"]
        if not isinstance(service, str) or not service.strip():
            raise ValueError("service must be a non-empty string")
        metric_name = raw_record["metric_name"]
        if not isinstance(metric_name, str):
            raise TypeError("metric_name must be a string")
        metric_name = metric_name.strip().casefold()
        if metric_name not in METRIC_UNITS:
            raise ValueError(
                f"metric_name must be one of: {', '.join(METRIC_UNITS)}"
            )

        value = raw_record["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("value must be a finite number")
        try:
            numeric_value = float(value)
        except (OverflowError, ValueError) as exc:
            raise ValueError("value must be a finite number") from exc
        if not math.isfinite(numeric_value):
            raise ValueError("value must be a finite number")
        if numeric_value < 0:
            raise ValueError("value must not be negative")
        if metric_name in PERCENT_METRICS and numeric_value > 100:
            raise ValueError(f"{metric_name} must be between 0 and 100")

        data_source = raw_record["data_source"]
        if not isinstance(data_source, str) or data_source.strip().casefold() not in {
            "historical",
            "synthetic",
            "simulated",
        }:
            raise ValueError(
                "data_source must be historical, synthetic, or simulated"
            )
        unit = raw_record.get("unit", METRIC_UNITS[metric_name])
        if not isinstance(unit, str) or unit.strip().casefold() != METRIC_UNITS[metric_name]:
            raise ValueError(f"unit for {metric_name} must be {METRIC_UNITS[metric_name]!r}")

        sanitized_service = _sanitize_string(service.strip())
        record = {
            "timestamp": raw_record["timestamp"].strip(),
            "service": sanitized_service,
            "metric_name": metric_name,
            "value": numeric_value,
            "unit": METRIC_UNITS[metric_name],
            "data_source": data_source.strip().casefold(),
        }
        return _MetricSample(timestamp=timestamp, record=record)


class MetricsRepository:
    """Query validated metrics while keeping the on-disk source read-only."""

    def __init__(self, store: MetricsDataStore) -> None:
        self.store = store

    def samples(
        self,
        service: str,
        metric_name: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[_MetricSample]:
        if not isinstance(service, str) or not service.strip():
            raise ValueError("service must be a non-empty string")
        normalized_service = service.strip().casefold()
        normalized_metric = (
            _validate_metric_name(metric_name) if metric_name is not None else None
        )
        start, end = _parse_time_range(start_time, end_time)
        matching = [
            sample
            for sample in self.store.iter_samples()
            if sample.record["service"].casefold() == normalized_service
            and (
                normalized_metric is None
                or sample.record["metric_name"] == normalized_metric
            )
            and (start is None or sample.timestamp >= start)
            and (end is None or sample.timestamp <= end)
        ]
        return sorted(
            matching,
            key=lambda sample: (
                sample.timestamp,
                sample.record["metric_name"],
                sample.record["service"].casefold(),
            ),
        )

    def all_samples(self) -> list[_MetricSample]:
        return sorted(
            self.store.iter_samples(),
            key=lambda sample: (
                sample.timestamp,
                sample.record["service"].casefold(),
                sample.record["metric_name"],
            ),
        )


def _validate_metric_name(metric_name: object) -> str:
    if not isinstance(metric_name, str):
        raise TypeError("metric_name must be a string")
    normalized = metric_name.strip().casefold()
    if normalized not in METRIC_UNITS:
        raise ValueError(f"metric_name must be one of: {', '.join(METRIC_UNITS)}")
    return normalized


def _parse_time_range(
    start_time: str | None,
    end_time: str | None,
) -> tuple[datetime | None, datetime | None]:
    if (start_time is None) != (end_time is None):
        raise ValueError("start_time and end_time must be provided together")
    if start_time is None:
        return None, None
    start = _parse_timestamp(start_time, "start_time")
    end = _parse_timestamp(end_time, "end_time")
    if start > end:
        raise ValueError("start_time must be earlier than or equal to end_time")
    return start, end


def _paginate(
    samples: Iterable[_MetricSample],
    limit: int,
    offset: int,
) -> list[dict[str, Any]]:
    _validate_pagination(limit, offset)
    return [
        sample.record
        for sample in islice(iter(samples), offset, offset + limit)
    ]


def _repository() -> MetricsRepository:
    return MetricsRepository(MetricsDataStore(_resolve_metrics_path()))


def _summary(samples: list[_MetricSample]) -> dict[str, Any]:
    records = [sample.record for sample in samples]
    values = [float(record["value"]) for record in records]
    return {
        "sample_count": len(records),
        "average": statistics.fmean(values) if values else None,
        "minimum": min(values) if values else None,
        "maximum": max(values) if values else None,
        "data_sources": sorted({record["data_source"] for record in records}),
    }


@mcp.tool()
def get_metrics(
    service: str,
    metric_name: str | None = None,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Get historical metric samples for a service, optionally filtered by metric."""
    _validate_pagination(limit, offset)
    repository = _repository()
    return _paginate(repository.samples(service, metric_name), limit, offset)


@mcp.tool()
def get_metric_history(
    service: str,
    metric_name: str,
    start_time: str,
    end_time: str,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """Get a service metric's samples in an inclusive timezone-aware time range."""
    _validate_pagination(limit, offset)
    repository = _repository()
    return _paginate(
        repository.samples(service, metric_name, start_time, end_time),
        limit,
        offset,
    )


@mcp.tool()
def get_average_metric(
    service: str,
    metric_name: str,
    start_time: str,
    end_time: str,
) -> dict[str, Any]:
    """Calculate an arithmetic mean for a metric over an inclusive time range."""
    normalized_metric = _validate_metric_name(metric_name)
    repository = _repository()
    samples = repository.samples(service, normalized_metric, start_time, end_time)
    return {
        "service": service.strip(),
        "metric_name": normalized_metric,
        "unit": METRIC_UNITS[normalized_metric],
        "start_time": start_time,
        "end_time": end_time,
        **_summary(samples),
    }


@mcp.tool()
def detect_metric_anomalies(
    service: str,
    metric_name: str,
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
) -> dict[str, Any]:
    """Flag samples more than three median absolute deviations from the median.

    At least three samples are required to establish this deterministic baseline.
    """
    _validate_pagination(limit, offset)
    normalized_metric = _validate_metric_name(metric_name)
    samples = _repository().samples(service, normalized_metric)
    values = [float(sample.record["value"]) for sample in samples]
    if len(values) < 3:
        return {
            "service": service.strip(),
            "metric_name": normalized_metric,
            "method": "median_absolute_deviation_3x",
            "sample_count": len(values),
            "baseline_median": statistics.median(values) if values else None,
            "median_absolute_deviation": None,
            "anomaly_count": 0,
            "anomalies": [],
            "message": "At least 3 samples are required for anomaly detection.",
        }
    baseline = statistics.median(values)
    deviations = [abs(value - baseline) for value in values]
    median_absolute_deviation = statistics.median(deviations)
    anomalies = [
        {
            **sample.record,
            "baseline_median": baseline,
            "median_absolute_deviation": median_absolute_deviation,
        }
        for sample in samples
        if abs(float(sample.record["value"]) - baseline)
        > 3 * median_absolute_deviation
    ]
    return {
        "service": service.strip(),
        "metric_name": normalized_metric,
        "method": "median_absolute_deviation_3x",
        "sample_count": len(values),
        "baseline_median": baseline,
        "median_absolute_deviation": median_absolute_deviation,
        "anomaly_count": len(anomalies),
        "anomalies": list(islice(anomalies, offset, offset + limit)),
        "data_sources": sorted(
            {sample.record["data_source"] for sample in samples}
        ),
    }


@mcp.tool()
def compare_metrics(
    service: str,
    metric_name: str,
    comparison_service: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    comparison_start_time: str | None = None,
    comparison_end_time: str | None = None,
) -> dict[str, Any]:
    """Compare metric summaries across services, time windows, or both."""
    normalized_metric = _validate_metric_name(metric_name)
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    if comparison_service is not None and (
        not isinstance(comparison_service, str) or not comparison_service.strip()
    ):
        raise ValueError("comparison_service must be a non-empty string")

    first_window = _parse_time_range(start_time, end_time)
    second_window = _parse_time_range(comparison_start_time, comparison_end_time)
    if comparison_service is None and second_window == (None, None):
        raise ValueError(
            "provide comparison_service or a comparison time window"
        )
    if second_window != (None, None) and first_window == (None, None):
        raise ValueError(
            "start_time and end_time are required when comparing time windows"
        )
    second_service = comparison_service or service
    repository = _repository()
    first = repository.samples(
        service,
        normalized_metric,
        start_time,
        end_time,
    )
    second = repository.samples(
        second_service,
        normalized_metric,
        comparison_start_time if second_window != (None, None) else start_time,
        comparison_end_time if second_window != (None, None) else end_time,
    )
    first_summary = _summary(first)
    second_summary = _summary(second)
    first_average = first_summary["average"]
    second_average = second_summary["average"]
    return {
        "metric_name": normalized_metric,
        "unit": METRIC_UNITS[normalized_metric],
        "comparisons": [
            {
                "service": service.strip(),
                "start_time": start_time,
                "end_time": end_time,
                **first_summary,
            },
            {
                "service": second_service.strip(),
                "start_time": (
                    comparison_start_time
                    if second_window != (None, None)
                    else start_time
                ),
                "end_time": (
                    comparison_end_time
                    if second_window != (None, None)
                    else end_time
                ),
                **second_summary,
            },
        ],
        "average_difference": (
            second_average - first_average
            if first_average is not None and second_average is not None
            else None
        ),
    }


@mcp.tool()
def get_service_health(service: str) -> dict[str, Any]:
    """Summarize latest service metrics using fixed, documented health thresholds.

    CPU: warning above 80%, critical above 90%; memory: 85%/95%; disk: 90%/95%;
    latency: 1000/3000 ms; error rate: 5%/10%. Request count is informational.
    """
    if not isinstance(service, str) or not service.strip():
        raise ValueError("service must be a non-empty string")
    samples = _repository().samples(service)
    latest_by_metric: dict[str, _MetricSample] = {}
    for sample in samples:
        metric_name = sample.record["metric_name"]
        current = latest_by_metric.get(metric_name)
        if current is None or sample.timestamp > current.timestamp:
            latest_by_metric[metric_name] = sample

    metrics: dict[str, dict[str, Any]] = {}
    states: list[str] = []
    for metric_name in METRIC_UNITS:
        sample = latest_by_metric.get(metric_name)
        if sample is None:
            continue
        value = float(sample.record["value"])
        if metric_name not in HEALTH_THRESHOLDS:
            state = "not_scored"
        else:
            warning_threshold, critical_threshold = HEALTH_THRESHOLDS[metric_name]
            if value > critical_threshold:
                state = "critical"
            elif value > warning_threshold:
                state = "warning"
            else:
                state = "healthy"
            states.append(state)
        metrics[metric_name] = {
            **sample.record,
            "health": state,
        }

    if "critical" in states:
        overall = "critical"
    elif "warning" in states:
        overall = "warning"
    elif states:
        overall = "healthy"
    else:
        overall = "unknown"
    return {
        "service": service.strip(),
        "overall_health": overall,
        "metrics": metrics,
        "missing_metrics": [
            metric_name for metric_name in METRIC_UNITS if metric_name not in metrics
        ],
        "data_sources": sorted(
            {sample.record["data_source"] for sample in latest_by_metric.values()}
        ),
        "thresholds": {
            metric_name: {
                "warning_above": thresholds[0],
                "critical_above": thresholds[1],
            }
            for metric_name, thresholds in HEALTH_THRESHOLDS.items()
        },
    }


def main() -> None:
    """Run the MCP server over stdio for local MCP clients."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
