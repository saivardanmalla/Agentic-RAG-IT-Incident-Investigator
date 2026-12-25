"""MCP tools for investigating metrics through the Prometheus HTTP API."""

from __future__ import annotations

import json
import logging
import math
import os
import re
from datetime import datetime, timezone
from urllib.parse import quote, unquote, urlsplit
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

logger = logging.getLogger(__name__)

PROMETHEUS_URL_ENV_VAR = "PROMETHEUS_URL"
PROMETHEUS_TIMEOUT_ENV_VAR = "PROMETHEUS_TIMEOUT"
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 120.0
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
MAX_QUERY_LENGTH = 4096
MAX_RANGE_SECONDS = 31 * 24 * 60 * 60
MAX_RANGE_STEP_SECONDS = 24 * 60 * 60
MAX_RANGE_SAMPLES = 11_000
_PROMETHEUS_METRIC_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*\Z")
_PROMETHEUS_LABEL_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")
_PROMQL_CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NUMERIC_TIMESTAMP = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)\Z")
_STEP = re.compile(r"([1-9]\d*)(ms|s|m|h|d|w|y)\Z")
_STEP_SECONDS = {
    "ms": 0.001,
    "s": 1,
    "m": 60,
    "h": 3600,
    "d": 86400,
    "w": 604800,
    "y": 31536000,
}
_SENSITIVE_KEY = re.compile(
    r"(?:password|passwd|secret|token|api[_-]?key|credential|authorization|"
    r"private[_-]?key)",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(password|passwd|secret|api[_-]?key|access[_-]?token|refresh[_-]?token|
       token|credential|authorization|private[_-]?key)\b
    (\s*[:=]\s*)
    ("[^"]*"|'[^']*'|Bearer\s+[^\s,;]+|[^\s,;]+)
    """
)
_BEARER_TOKEN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_URL_CREDENTIALS = re.compile(r"(?i)\b(https?://)[^/@\s]+:[^/@\s]+@")

mcp = FastMCP(
    "prometheus-investigator",
    instructions=(
        "Query the configured Prometheus HTTP API for current and historical "
        "infrastructure metrics. Results redact secret-like labels and values."
    ),
)


class PrometheusConfigurationError(RuntimeError):
    """Raised when Prometheus connection configuration is missing or unsafe."""


class PrometheusUnavailableError(RuntimeError):
    """Raised when the configured Prometheus service cannot be reached."""


class PrometheusHTTPError(RuntimeError):
    """Raised when Prometheus returns a non-success HTTP status."""


class PrometheusAPIError(RuntimeError):
    """Raised when Prometheus returns an API-level error or malformed response."""


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")


def _validate_promql(query: object) -> str:
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    normalized = query.strip()
    if not normalized:
        raise ValueError("query must not be empty")
    if len(normalized) > MAX_QUERY_LENGTH:
        raise ValueError(f"query must not exceed {MAX_QUERY_LENGTH} characters")
    if _PROMQL_CONTROL_CHARACTERS.search(normalized):
        raise ValueError("query must not contain control characters")
    return normalized


def _parse_api_time(value: object, field_name: str) -> tuple[str, float]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a timestamp string")
    normalized = value.strip()
    if _NUMERIC_TIMESTAMP.fullmatch(normalized):
        seconds = float(normalized)
        if not math.isfinite(seconds):
            raise ValueError(f"{field_name} must be finite")
        return normalized, seconds

    iso_value = normalized[:-1] + "+00:00" if normalized.endswith(("Z", "z")) else normalized
    try:
        parsed = datetime.fromisoformat(iso_value)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be ISO 8601 or Unix seconds") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone")
    utc_value = parsed.astimezone(timezone.utc)
    return normalized, utc_value.timestamp()


def _validate_range(
    start: object,
    end: object,
    step: object,
) -> tuple[str, str, str]:
    start_text, start_seconds = _parse_api_time(start, "start")
    end_text, end_seconds = _parse_api_time(end, "end")
    if end_seconds <= start_seconds:
        raise ValueError("end must be later than start")
    duration = end_seconds - start_seconds
    if duration > MAX_RANGE_SECONDS:
        raise ValueError("time range must not exceed 31 days")
    if not isinstance(step, str):
        raise TypeError("step must be a Prometheus duration string")
    step_match = _STEP.fullmatch(step.strip())
    if step_match is None:
        raise ValueError("step must be a positive duration such as 15s or 5m")
    step_seconds = int(step_match.group(1)) * _STEP_SECONDS[step_match.group(2)]
    if step_seconds > MAX_RANGE_STEP_SECONDS:
        raise ValueError("step must not exceed 1 day")
    if duration / step_seconds + 1 > MAX_RANGE_SAMPLES:
        raise ValueError(
            f"range query must request no more than {MAX_RANGE_SAMPLES} samples"
        )
    return start_text, end_text, step.strip()


def _safe_string(value: str) -> str:
    value = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", value)
    if _BEARER_TOKEN.search(value) or _SECRET_ASSIGNMENT.search(value):
        return "[REDACTED]"
    return value


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _sanitize(value: Any, key: str = "") -> Any:
    if key and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(child_key): _sanitize(child_value, str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _safe_string(value)
    return value


def _prometheus_config() -> tuple[str, float]:
    configured_url = os.environ.get(PROMETHEUS_URL_ENV_VAR, "").strip()
    if not configured_url:
        raise PrometheusConfigurationError(
            f"{PROMETHEUS_URL_ENV_VAR} is not configured"
        )
    try:
        parsed = urlsplit(configured_url)
        port = parsed.port
    except ValueError as exc:
        raise PrometheusConfigurationError(
            f"{PROMETHEUS_URL_ENV_VAR} is not a valid HTTP URL"
        ) from exc
    if (
        parsed.scheme.casefold() not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or ".." in unquote(parsed.path).replace("\\", "/").split("/")
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise PrometheusConfigurationError(
            f"{PROMETHEUS_URL_ENV_VAR} must be a safe HTTP(S) base URL "
            "without credentials, query, or fragment"
        )

    timeout_value = os.environ.get(
        PROMETHEUS_TIMEOUT_ENV_VAR,
        str(DEFAULT_TIMEOUT_SECONDS),
    )
    try:
        timeout = float(timeout_value)
    except (TypeError, ValueError) as exc:
        raise PrometheusConfigurationError(
            f"{PROMETHEUS_TIMEOUT_ENV_VAR} must be a number"
        ) from exc
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise PrometheusConfigurationError(
            f"{PROMETHEUS_TIMEOUT_ENV_VAR} must be greater than 0 "
            f"and no more than {MAX_TIMEOUT_SECONDS} seconds"
        )
    return configured_url.rstrip("/"), timeout


class PrometheusAPIClient:
    """Small synchronous client for the supported Prometheus HTTP API endpoints."""

    def __init__(self) -> None:
        self.base_url, self.timeout = _prometheus_config()

    def get(self, endpoint: str, params: dict[str, Any] | None = None) -> httpx.Response:
        url = f"{self.base_url}{endpoint}"
        try:
            with httpx.Client(
                timeout=httpx.Timeout(self.timeout),
                follow_redirects=False,
            ) as client:
                response = client.get(url, params=params)
        except httpx.TimeoutException as exc:
            raise PrometheusUnavailableError(
                "Prometheus request timed out"
            ) from exc
        except httpx.RequestError as exc:
            raise PrometheusUnavailableError(
                "Could not connect to Prometheus"
            ) from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise PrometheusHTTPError(
                f"Prometheus returned HTTP {response.status_code}"
            )
        return response

    def get_api_data(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        response = self.get(endpoint, params)
        try:
            payload = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise PrometheusAPIError(
                "Prometheus returned malformed JSON"
            ) from exc
        if not isinstance(payload, dict) or payload.get("status") not in {
            "success",
            "error",
        }:
            raise PrometheusAPIError(
                "Prometheus returned a malformed API response"
            )
        if payload["status"] == "error":
            raise PrometheusAPIError("Prometheus API returned an error response")
        if "data" not in payload:
            raise PrometheusAPIError(
                "Prometheus response is missing its data field"
            )
        return payload["data"]


def _client() -> PrometheusAPIClient:
    return PrometheusAPIClient()


def _validate_data_result(data: Any, expected_type: str) -> tuple[str, list[Any]]:
    if not isinstance(data, dict):
        raise PrometheusAPIError("Prometheus returned malformed query data")
    result_type = data.get("resultType")
    result = data.get("result")
    if not isinstance(result_type, str):
        raise PrometheusAPIError("Prometheus response is missing resultType")
    if expected_type == "range" and result_type != "matrix":
        raise PrometheusAPIError("Prometheus range query returned an unexpected result")
    if result_type in {"vector", "matrix"}:
        if not isinstance(result, list):
            raise PrometheusAPIError("Prometheus query result must be a list")
        for series in result:
            if not isinstance(series, dict) or not isinstance(series.get("metric"), dict):
                raise PrometheusAPIError("Prometheus returned a malformed time series")
            value_key = "values" if result_type == "matrix" else "value"
            values = series.get(value_key)
            if result_type == "matrix":
                if not isinstance(values, list) or any(
                    not isinstance(point, list)
                    or len(point) != 2
                    or not _is_finite_number(point[0])
                    or not isinstance(point[1], str)
                    for point in values
                ):
                    raise PrometheusAPIError(
                        "Prometheus returned malformed range samples"
                    )
            elif (
                not isinstance(values, list)
                or len(values) != 2
                or not _is_finite_number(values[0])
                or not isinstance(values[1], str)
            ):
                raise PrometheusAPIError(
                    "Prometheus returned a malformed instant sample"
                )
        return result_type, result
    if result_type in {"scalar", "string"}:
        if (
            not isinstance(result, list)
            or len(result) != 2
            or not _is_finite_number(result[0])
            or not isinstance(result[1], str)
        ):
            raise PrometheusAPIError("Prometheus returned a malformed scalar result")
        return result_type, result
    raise PrometheusAPIError("Prometheus returned an unsupported result type")


def _limit_range_result(
    result: list[dict[str, Any]],
    limit: int,
) -> tuple[list[dict[str, Any]], int, bool]:
    limited: list[dict[str, Any]] = []
    sample_count = 0
    truncated = False
    for series in result:
        values = series["values"]
        remaining = limit - sample_count
        if remaining <= 0:
            truncated = True
            break
        selected = values[:remaining]
        if len(selected) < len(values):
            truncated = True
        sample_count += len(selected)
        if selected:
            limited.append({**series, "values": selected})
    return _sanitize(limited), sample_count, truncated


def _validate_metric_name(metric_name: object) -> str:
    if not isinstance(metric_name, str):
        raise TypeError("metric_name must be a string")
    normalized = metric_name.strip()
    if not _PROMETHEUS_METRIC_NAME.fullmatch(normalized):
        raise ValueError("metric_name must be a valid Prometheus metric name")
    return normalized


def _limit_list(data: Any, limit: int, field: str) -> tuple[list[Any], bool]:
    if not isinstance(data, list):
        raise PrometheusAPIError(f"Prometheus {field} response must be a list")
    return _sanitize(data[:limit]), len(data) > limit


@mcp.tool()
def query_prometheus(
    query: str,
    time: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Execute a PromQL instant query and return a bounded, sanitized result."""
    _validate_limit(limit)
    normalized_query = _validate_promql(query)
    params: dict[str, Any] = {"query": normalized_query}
    if time is not None:
        params["time"] = _parse_api_time(time, "time")[0]
    data = _client().get_api_data("/api/v1/query", params)
    result_type, result = _validate_data_result(data, "instant")
    if result_type in {"vector", "matrix"}:
        selected = result[:limit]
        truncated = len(result) > limit
    else:
        selected = result
        truncated = False
    safe_result = _sanitize(selected)
    result_count = len(selected) if result_type in {"vector", "matrix"} else 1
    return {
        "result_type": result_type,
        "result": safe_result,
        "result_count": result_count,
        "truncated": truncated,
    }


@mcp.tool()
def query_prometheus_range(
    query: str,
    start: str,
    end: str,
    step: str,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Execute a bounded PromQL range query and cap returned samples."""
    _validate_limit(limit)
    normalized_query = _validate_promql(query)
    start_text, end_text, normalized_step = _validate_range(start, end, step)
    data = _client().get_api_data(
        "/api/v1/query_range",
        {
            "query": normalized_query,
            "start": start_text,
            "end": end_text,
            "step": normalized_step,
        },
    )
    result_type, result = _validate_data_result(data, "range")
    limited, sample_count, truncated = _limit_range_result(result, limit)
    return {
        "result_type": result_type,
        "result": limited,
        "sample_count": sample_count,
        "truncated": truncated,
    }


@mcp.tool()
def get_target_health(
    state: str = "active",
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Return bounded active or dropped Prometheus scrape target health details."""
    _validate_limit(limit)
    if not isinstance(state, str):
        raise TypeError("state must be a string")
    normalized_state = state.strip().casefold()
    if normalized_state not in {"active", "dropped", "any"}:
        raise ValueError("state must be active, dropped, or any")
    data = _client().get_api_data(
        "/api/v1/targets",
        {"state": normalized_state},
    )
    if not isinstance(data, dict):
        raise PrometheusAPIError("Prometheus target response must be an object")
    active = data.get("activeTargets", [])
    dropped = data.get("droppedTargets", [])
    if not isinstance(active, list) or not isinstance(dropped, list):
        raise PrometheusAPIError("Prometheus returned malformed target lists")

    def project_target(target: Any) -> dict[str, Any]:
        if not isinstance(target, dict):
            raise PrometheusAPIError("Prometheus returned a malformed target")
        return _sanitize(
            {
                key: target[key]
                for key in (
                    "labels",
                    "discoveredLabels",
                    "scrapePool",
                    "health",
                    "lastScrape",
                    "lastScrapeDuration",
                    "lastError",
                )
                if key in target
            }
        )

    selected_active = active[:limit] if normalized_state in {"active", "any"} else []
    remaining = max(limit - len(selected_active), 0)
    selected_dropped = (
        dropped[:remaining] if normalized_state in {"dropped", "any"} else []
    )
    return {
        "active_targets": [project_target(target) for target in selected_active],
        "dropped_targets": [project_target(target) for target in selected_dropped],
        "truncated": (
            (normalized_state in {"active", "any"} and len(active) > len(selected_active))
            or (
                normalized_state in {"dropped", "any"}
                and len(dropped) > len(selected_dropped)
            )
        ),
    }


@mcp.tool()
def get_metric_metadata(
    metric_name: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Return Prometheus metric type, help text, and unit metadata."""
    _validate_limit(limit)
    params: dict[str, Any] = {"limit": limit}
    if metric_name is not None:
        params["metric"] = _validate_metric_name(metric_name)
    data = _client().get_api_data("/api/v1/metadata", params)
    if not isinstance(data, dict):
        raise PrometheusAPIError("Prometheus metadata response must be an object")
    metadata: list[dict[str, Any]] = []
    for name, entries in data.items():
        if not isinstance(name, str) or not isinstance(entries, list):
            raise PrometheusAPIError("Prometheus returned malformed metric metadata")
        for entry in entries:
            if not isinstance(entry, dict):
                raise PrometheusAPIError("Prometheus returned malformed metric metadata")
            metadata.append({**entry, "metric_name": name})
    selected, truncated = _limit_list(metadata, limit, "metadata")
    return {"metadata": selected, "result_count": len(selected), "truncated": truncated}


@mcp.tool()
def get_metric_labels(
    label_name: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """List Prometheus label names, or values for one validated label name."""
    _validate_limit(limit)
    if label_name is None:
        endpoint = "/api/v1/labels"
    else:
        if not isinstance(label_name, str):
            raise TypeError("label_name must be a string")
        normalized_label = label_name.strip()
        if not _PROMETHEUS_LABEL_NAME.fullmatch(normalized_label):
            raise ValueError("label_name must be a valid Prometheus label name")
        endpoint = f"/api/v1/label/{quote(normalized_label, safe='')}/values"
    data = _client().get_api_data(endpoint, {"limit": limit})
    if not isinstance(data, list):
        raise PrometheusAPIError("Prometheus label response must be a list")
    if any(not isinstance(value, str) for value in data):
        raise PrometheusAPIError("Prometheus label values must be strings")
    if label_name is not None and _SENSITIVE_KEY.search(label_name):
        selected = ["[REDACTED]"] * min(len(data), limit)
        truncated = len(data) > limit
    else:
        selected, truncated = _limit_list(data, limit, "label")
    return {
        "label_name": label_name,
        "values": selected,
        "result_count": len(selected),
        "truncated": truncated,
    }


@mcp.tool()
def get_prometheus_health() -> dict[str, Any]:
    """Check Prometheus readiness; unavailable is distinct from an empty query."""
    try:
        response = _client().get("/-/ready")
    except PrometheusConfigurationError as exc:
        return {
            "available": False,
            "status": "unconfigured",
            "message": str(exc),
        }
    except (PrometheusUnavailableError, PrometheusHTTPError):
        return {
            "available": False,
            "status": "unavailable",
            "message": "Prometheus readiness check failed",
        }
    return {
        "available": True,
        "status": "ready",
        "http_status": response.status_code,
    }


def main() -> None:
    """Run the Prometheus MCP server over stdio for local MCP clients."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
