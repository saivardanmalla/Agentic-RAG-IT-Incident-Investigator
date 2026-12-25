import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from backend.app.mcp.servers import prometheus_server
from backend.app.mcp.servers.prometheus_server import (
    PrometheusAPIError,
    PrometheusConfigurationError,
    PrometheusHTTPError,
    PrometheusUnavailableError,
    get_metric_labels,
    get_metric_metadata,
    get_prometheus_health,
    get_target_health,
    query_prometheus,
    query_prometheus_range,
)

_HTTPX_CLIENT = httpx.Client


@pytest.fixture
def configure_prometheus(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Callable[[httpx.Request], httpx.Response]], None]:
    monkeypatch.setenv("PROMETHEUS_URL", "http://prometheus.test")
    monkeypatch.setenv("PROMETHEUS_TIMEOUT", "2.5")

    def configure(
        handler: Callable[[httpx.Request], httpx.Response],
    ) -> None:
        def client_factory(
            *,
            timeout: httpx.Timeout,
            follow_redirects: bool,
        ) -> httpx.Client:
            return _HTTPX_CLIENT(
                transport=httpx.MockTransport(handler),
                timeout=timeout,
                follow_redirects=follow_redirects,
            )

        monkeypatch.setattr(
            prometheus_server.httpx,
            "Client",
            client_factory,
        )

    return configure


def api_response(
    data: Any,
    *,
    status: str = "success",
    status_code: int = 200,
) -> httpx.Response:
    return httpx.Response(
        status_code,
        json={"status": status, "data": data},
    )


def test_server_initialization_registers_six_tools() -> None:
    assert prometheus_server.mcp.name == "prometheus-investigator"
    assert set(prometheus_server.mcp._tool_manager._tools) == {
        "query_prometheus",
        "query_prometheus_range",
        "get_target_health",
        "get_metric_metadata",
        "get_metric_labels",
        "get_prometheus_health",
    }


def test_instant_query_sends_promql_and_returns_result(
    configure_prometheus: Callable[..., None],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return api_response(
            {
                "resultType": "vector",
                "result": [
                    {
                        "metric": {"__name__": "up", "job": "api"},
                        "value": [1760000000, "1"],
                    }
                ],
            }
        )

    configure_prometheus(handler)
    result = query_prometheus('up{job="api"}', time="2026-01-01T00:00:00Z")

    assert requests[0].url.path == "/api/v1/query"
    assert requests[0].url.params["query"] == 'up{job="api"}'
    assert requests[0].url.params["time"] == "2026-01-01T00:00:00Z"
    assert result["result_type"] == "vector"
    assert result["result"][0]["metric"]["job"] == "api"
    assert result["result_count"] == 1


def test_instant_query_limits_vector_results(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response(
            {
                "resultType": "vector",
                "result": [
                    {"metric": {"instance": f"host-{i}"}, "value": [1, "1"]}
                    for i in range(3)
                ],
            }
        )
    )

    result = query_prometheus("up", limit=2)

    assert len(result["result"]) == 2
    assert result["result_count"] == 2
    assert result["truncated"] is True


def test_instant_query_preserves_empty_result_as_success(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response({"resultType": "vector", "result": []})
    )

    result = query_prometheus("up{job='missing'}")

    assert result == {
        "result_type": "vector",
        "result": [],
        "result_count": 0,
        "truncated": False,
    }


@pytest.mark.parametrize(
    ("query", "exception"),
    [
        (" ", ValueError),
        (None, TypeError),
        ("up\n\x00", ValueError),
        ("x" * (prometheus_server.MAX_QUERY_LENGTH + 1), ValueError),
    ],
)
def test_instant_query_validates_promql(
    configure_prometheus: Callable[..., None],
    query: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        query_prometheus(query)


def test_instant_query_validates_result_limit(
    configure_prometheus: Callable[..., None],
) -> None:
    with pytest.raises(ValueError, match="limit must be between"):
        query_prometheus("up", limit=0)


def test_instant_query_rejects_prometheus_api_error(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response({}, status="error")
    )

    with pytest.raises(PrometheusAPIError, match="API returned an error"):
        query_prometheus("up")


def test_instant_query_rejects_malformed_api_response(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: httpx.Response(200, json={"status": "success"})
    )

    with pytest.raises(PrometheusAPIError, match="missing its data"):
        query_prometheus("up")


def test_instant_query_rejects_malformed_series(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response(
            {"resultType": "vector", "result": [{"value": [1, "2"]}]}
        )
    )

    with pytest.raises(PrometheusAPIError, match="malformed time series"):
        query_prometheus("up")


def test_instant_query_rejects_malformed_sample_value(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response(
            {
                "resultType": "vector",
                "result": [
                    {"metric": {"instance": "api"}, "value": [1, 2]}
                ],
            }
        )
    )

    with pytest.raises(PrometheusAPIError, match="malformed instant sample"):
        query_prometheus("up")


def test_range_query_sends_parameters_and_limits_total_samples(
    configure_prometheus: Callable[..., None],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return api_response(
            {
                "resultType": "matrix",
                "result": [
                    {
                        "metric": {"instance": "host-a"},
                        "values": [[1, "1"], [2, "2"]],
                    },
                    {
                        "metric": {"instance": "host-b"},
                        "values": [[1, "3"], [2, "4"]],
                    },
                ],
            }
        )

    configure_prometheus(handler)
    result = query_prometheus_range(
        "up",
        "2026-01-01T00:00:00Z",
        "2026-01-01T01:00:00Z",
        "1m",
        limit=3,
    )

    assert requests[0].url.path == "/api/v1/query_range"
    assert requests[0].url.params["step"] == "1m"
    assert result["sample_count"] == 3
    assert result["truncated"] is True
    assert len(result["result"][1]["values"]) == 1


@pytest.mark.parametrize(
    ("start", "end", "step", "exception"),
    [
        ("bad", "2026-01-02T00:00:00Z", "1m", ValueError),
        ("2026-01-01T00:00:00", "2026-01-02T00:00:00Z", "1m", ValueError),
        ("2026-01-02T00:00:00Z", "2026-01-01T00:00:00Z", "1m", ValueError),
        ("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "0s", ValueError),
        ("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "1m;drop", ValueError),
        ("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", 60, TypeError),
    ],
)
def test_range_query_validates_time_and_step(
    configure_prometheus: Callable[..., None],
    start: str,
    end: str,
    step: object,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        query_prometheus_range("up", start, end, step)


def test_range_query_rejects_excessive_sample_count(
    configure_prometheus: Callable[..., None],
) -> None:
    with pytest.raises(ValueError, match="no more than"):
        query_prometheus_range(
            "up",
            "2026-01-01T00:00:00Z",
            "2026-01-02T00:00:00Z",
            "1s",
        )


def test_range_query_rejects_non_matrix_response(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response({"resultType": "vector", "result": []})
    )

    with pytest.raises(PrometheusAPIError, match="unexpected result"):
        query_prometheus_range(
            "up",
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            "1m",
        )


def test_target_health_returns_safe_target_fields_and_applies_limit(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: api_response(
            {
                "activeTargets": [
                    {
                        "labels": {
                            "job": "api",
                            "token": "hidden-token",
                            "endpoint": "https://user:pass@example.invalid/metrics",
                        },
                        "scrapePool": "api",
                        "health": "up",
                        "lastError": "",
                        "scrapeUrl": "https://user:pass@example.invalid/metrics",
                    },
                    {
                        "labels": {"job": "database"},
                        "health": "down",
                    },
                ],
                "droppedTargets": [],
            }
        )
    )

    result = get_target_health(limit=1)

    assert len(result["active_targets"]) == 1
    assert result["active_targets"][0]["labels"]["token"] == "[REDACTED]"
    assert "user:pass" not in json.dumps(result)
    assert "scrapeUrl" not in result["active_targets"][0]
    assert result["truncated"] is True


def test_target_health_validates_state(
    configure_prometheus: Callable[..., None],
) -> None:
    with pytest.raises(ValueError, match="state must be"):
        get_target_health("unknown")


def test_metric_metadata_returns_bounded_results_and_redacts_secrets(
    configure_prometheus: Callable[..., None],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return api_response(
            {
                "http_requests_total": [
                    {
                        "type": "counter",
                        "help": "HTTP requests",
                        "unit": "",
                    }
                ],
                "private_metric": [
                    {
                        "type": "gauge",
                        "help": "Authorization: Bearer hidden-value",
                    }
                ],
            }
        )

    configure_prometheus(handler)
    result = get_metric_metadata("http_requests_total", limit=1)

    assert requests[0].url.path == "/api/v1/metadata"
    assert requests[0].url.params["metric"] == "http_requests_total"
    assert len(result["metadata"]) == 1
    assert result["metadata"][0]["type"] == "counter"
    assert "hidden-value" not in json.dumps(result)


def test_metric_metadata_validates_metric_name(
    configure_prometheus: Callable[..., None],
) -> None:
    with pytest.raises(ValueError, match="valid Prometheus metric name"):
        get_metric_metadata("http_requests_total or vector(1)")


def test_metric_labels_returns_names_and_values(
    configure_prometheus: Callable[..., None],
) -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/api/v1/labels":
            return api_response(["__name__", "job", "instance"])
        return api_response(["api", "worker"])

    configure_prometheus(handler)
    names = get_metric_labels(limit=2)
    values = get_metric_labels("job")

    assert names["values"] == ["__name__", "job"]
    assert names["truncated"] is True
    assert values["values"] == ["api", "worker"]
    assert seen_paths == [
        "/api/v1/labels",
        "/api/v1/label/job/values",
    ]


def test_metric_labels_redacts_sensitive_label_values(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(lambda request: api_response(["must-not-leak"]))

    result = get_metric_labels("api_token")

    assert result["values"] == ["[REDACTED]"]
    assert "must-not-leak" not in json.dumps(result)


def test_metric_labels_rejects_path_injection(
    configure_prometheus: Callable[..., None],
) -> None:
    with pytest.raises(ValueError, match="valid Prometheus label name"):
        get_metric_labels("../../query")


def test_prometheus_health_reports_ready(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: httpx.Response(200, text="Prometheus is Ready.")
    )

    assert get_prometheus_health() == {
        "available": True,
        "status": "ready",
        "http_status": 200,
    }


def test_prometheus_health_distinguishes_unavailable(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: httpx.Response(503, text="not ready")
    )

    result = get_prometheus_health()

    assert result["available"] is False
    assert result["status"] == "unavailable"
    assert "not ready" not in result["message"]


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx.ReadTimeout("secret query data"), "timed out"),
        (httpx.ConnectError("secret url data"), "Could not connect"),
    ],
)
def test_query_handles_timeout_and_connection_failures(
    configure_prometheus: Callable[..., None],
    failure: Exception,
    message: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise failure

    configure_prometheus(handler)

    with pytest.raises(PrometheusUnavailableError, match=message) as error:
        query_prometheus("up")
    assert "secret" not in str(error.value)


def test_query_handles_http_errors_without_exposing_response_body(
    configure_prometheus: Callable[..., None],
) -> None:
    configure_prometheus(
        lambda request: httpx.Response(500, text="password=private-value")
    )

    with pytest.raises(PrometheusHTTPError, match="HTTP 500") as error:
        query_prometheus("up")
    assert "private-value" not in str(error.value)


def test_unconfigured_prometheus_is_distinct_from_empty_result(
    configure_prometheus: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROMETHEUS_URL")

    with pytest.raises(PrometheusConfigurationError, match="not configured"):
        query_prometheus("up")
    assert get_prometheus_health()["status"] == "unconfigured"


@pytest.mark.parametrize(
    "url",
    [
        "ftp://prometheus.example",
        "http://user:password@prometheus.example",
        "http://prometheus.example?token=secret",
        "http://prometheus.example/a/../b",
        "http://prometheus.example/a/%2e%2e/b",
    ],
)
def test_unsafe_prometheus_base_urls_are_rejected(
    configure_prometheus: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    monkeypatch.setenv("PROMETHEUS_URL", url)

    with pytest.raises(PrometheusConfigurationError):
        query_prometheus("up")


def test_invalid_timeout_configuration_is_rejected(
    configure_prometheus: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROMETHEUS_TIMEOUT", "0")

    with pytest.raises(PrometheusConfigurationError, match="PROMETHEUS_TIMEOUT"):
        query_prometheus("up")
