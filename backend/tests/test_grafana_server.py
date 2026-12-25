import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from backend.app.mcp.servers import grafana_server
from backend.app.mcp.servers.grafana_server import (
    GrafanaAPIError,
    GrafanaAuthenticationError,
    GrafanaConfigurationError,
    GrafanaHTTPError,
    GrafanaNotFoundError,
    GrafanaPermissionError,
    GrafanaUnavailableError,
    get_alert_instances,
    get_alert_rules,
    get_dashboard,
    get_dashboard_panels,
    get_grafana_health,
    list_dashboards,
)

_HTTPX_CLIENT = httpx.Client


@pytest.fixture
def configure_grafana(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Callable[[httpx.Request], httpx.Response]], None]:
    monkeypatch.setenv("GRAFANA_URL", "https://grafana.example.test")
    monkeypatch.setenv("GRAFANA_API_TOKEN", "")
    monkeypatch.setenv("GRAFANA_TIMEOUT", "2.5")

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
            grafana_server.httpx,
            "Client",
            client_factory,
        )

    return configure


def json_response(data: Any, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=data)


def dashboard_response() -> dict[str, Any]:
    return {
        "dashboard": {
            "uid": "ops_01",
            "title": "Operations overview",
            "version": 4,
            "schemaVersion": 39,
            "tags": ["operations"],
            "timezone": "browser",
            "editable": True,
            "created": "2026-01-01T00:00:00Z",
            "createdBy": "operator",
            "panels": [],
        },
        "meta": {
            "folderUid": "folder-a",
            "folderTitle": "Infrastructure",
            "folderId": 2,
            "folderUrl": "/dashboards/folder-a",
            "slug": "operations-overview",
            "canSave": True,
            "canEdit": True,
        },
    }


def test_server_initialization_registers_six_tools() -> None:
    assert grafana_server.mcp.name == "grafana-investigator"
    assert set(grafana_server.mcp._tool_manager._tools) == {
        "list_dashboards",
        "get_dashboard",
        "get_dashboard_panels",
        "get_alert_rules",
        "get_alert_instances",
        "get_grafana_health",
    }


def test_list_dashboards_sends_pagination_and_returns_bounded_results(
    configure_grafana: Callable[..., None],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return json_response(
            [
                {"uid": "uid-1", "title": "One", "folderTitle": "Ops"},
                {"uid": "uid-2", "title": "Two"},
                {"uid": "uid-3", "title": "Three"},
            ]
        )

    configure_grafana(handler)
    result = list_dashboards(limit=2, page=3)

    assert requests[0].url.path == "/api/search"
    assert requests[0].url.params["type"] == "dash-db"
    assert requests[0].url.params["limit"] == "2"
    assert requests[0].url.params["page"] == "3"
    assert len(result["dashboards"]) == 2
    assert result["truncated"] is True


def test_list_dashboards_returns_empty_success(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(lambda request: json_response([]))

    result = list_dashboards()

    assert result["dashboards"] == []
    assert result["result_count"] == 0


@pytest.mark.parametrize(
    ("limit", "page", "exception"),
    [
        (0, 1, ValueError),
        (1001, 1, ValueError),
        (1.5, 1, TypeError),
        (1, 0, ValueError),
        (1, True, TypeError),
    ],
)
def test_dashboard_pagination_validation(
    configure_grafana: Callable[..., None],
    limit: int,
    page: int,
    exception: type[Exception],
) -> None:
    with pytest.raises(exception):
        list_dashboards(limit=limit, page=page)


def test_list_dashboards_rejects_malformed_response(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(lambda request: json_response({"dashboards": []}))

    with pytest.raises(GrafanaAPIError, match="must be a list"):
        list_dashboards()


def test_list_dashboards_redacts_sensitive_values(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: json_response(
            [
                {
                    "uid": "uid-1",
                    "title": "Operations",
                    "tags": ["Authorization: Bearer private-token"],
                }
            ]
        )
    )

    result = list_dashboards()

    assert "private-token" not in json.dumps(result)


def test_get_dashboard_returns_title_uid_folder_and_metadata(
    configure_grafana: Callable[..., None],
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return json_response(dashboard_response())

    configure_grafana(handler)
    result = get_dashboard("ops_01")

    assert requests[0].url.path == "/api/dashboards/uid/ops_01"
    assert result["uid"] == "ops_01"
    assert result["title"] == "Operations overview"
    assert result["folder"]["folderTitle"] == "Infrastructure"
    assert result["metadata"]["version"] == 4
    assert result["meta"]["canEdit"] is True


@pytest.mark.parametrize(
    "uid",
    ["", "../secrets", "a" * 41, "uid/name", "uid?token=secret"],
)
def test_dashboard_uid_validation(
    configure_grafana: Callable[..., None],
    uid: str,
) -> None:
    with pytest.raises(ValueError, match="dashboard_uid"):
        get_dashboard(uid)


def test_dashboard_uid_type_validation(
    configure_grafana: Callable[..., None],
) -> None:
    with pytest.raises(TypeError, match="dashboard_uid"):
        get_dashboard(None)


def test_missing_dashboard_is_distinct_from_unavailable_grafana(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(lambda request: httpx.Response(404))

    with pytest.raises(GrafanaNotFoundError, match="ops_01.*not found"):
        get_dashboard("ops_01")


def test_dashboard_response_shape_is_validated(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(lambda request: json_response({"dashboard": {}}))

    with pytest.raises(GrafanaAPIError, match="valid UID or title"):
        get_dashboard("ops_01")


def test_dashboard_panels_flatten_rows_and_preserve_targets(
    configure_grafana: Callable[..., None],
) -> None:
    payload = dashboard_response()
    payload["dashboard"]["panels"] = [
        {
            "id": 10,
            "type": "row",
            "title": "Resources",
            "panels": [
                {
                    "id": 11,
                    "title": "CPU",
                    "type": "timeseries",
                    "targets": [
                        {
                            "refId": "A",
                            "expr": "rate(cpu_total[5m])",
                            "api_token": "must-not-leak",
                        }
                    ],
                    "gridPos": {"x": 0, "y": 0},
                }
            ],
        },
        {
            "id": 12,
            "title": "Memory",
            "type": "stat",
            "targets": [],
        },
    ]
    configure_grafana(lambda request: json_response(payload))

    result = get_dashboard_panels("ops_01")

    assert [panel["id"] for panel in result["panels"]] == [11, 12]
    assert result["panels"][0]["targets"][0]["expr"] == "rate(cpu_total[5m])"
    assert result["panels"][0]["targets"][0]["api_token"] == "[REDACTED]"
    assert "must-not-leak" not in json.dumps(result)


def test_dashboard_panels_obey_result_limit(
    configure_grafana: Callable[..., None],
) -> None:
    payload = dashboard_response()
    payload["dashboard"]["panels"] = [
        {"id": i, "title": f"Panel {i}", "type": "stat", "targets": []}
        for i in range(3)
    ]
    configure_grafana(lambda request: json_response(payload))

    result = get_dashboard_panels("ops_01", limit=2)

    assert len(result["panels"]) == 2
    assert result["truncated"] is True


def test_alert_rules_return_names_states_and_labels(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: json_response(
            {
                "Infrastructure": {
                    "name": "Infrastructure",
                    "uid": "folder-a",
                    "groups": [
                        {
                            "name": "availability",
                            "rules": [
                                {
                                    "name": "API unavailable",
                                    "uid": "rule-1",
                                    "state": "firing",
                                    "health": "ok",
                                    "labels": {"severity": "critical"},
                                    "annotations": {"summary": "API is down"},
                                }
                            ],
                        }
                    ],
                }
            }
        )
    )

    result = get_alert_rules()

    assert result["rules"][0]["name"] == "API unavailable"
    assert result["rules"][0]["state"] == "firing"
    assert result["rules"][0]["labels"]["severity"] == "critical"
    assert result["rules"][0]["namespace"] == "Infrastructure"


def test_alert_rules_apply_result_limit(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: json_response(
            {
                "ns": {
                    "groups": [
                        {
                            "name": "g",
                            "rules": [
                                {"name": f"rule-{i}", "state": "normal"}
                                for i in range(3)
                            ],
                        }
                    ]
                }
            }
        )
    )

    result = get_alert_rules(limit=2)

    assert len(result["rules"]) == 2
    assert result["truncated"] is True


def test_alert_instances_include_state_labels_annotations_and_redact(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: json_response(
            [
                {
                    "status": {"state": "active"},
                    "labels": {
                        "alertname": "HighCPU",
                        "token": "private-token",
                    },
                    "annotations": {"summary": "CPU above threshold"},
                    "startsAt": "2026-12-25T10:00:00Z",
                    "endsAt": "0001-01-01T00:00:00Z",
                    "fingerprint": "abcdef",
                }
            ]
        )
    )

    result = get_alert_instances()

    assert result["instances"][0]["state"] == "active"
    assert result["instances"][0]["labels"]["token"] == "[REDACTED]"
    assert "private-token" not in json.dumps(result)


def test_alert_instances_apply_result_limit(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: json_response(
            [
                {"status": {"state": "active"}, "labels": {}, "annotations": {}}
                for _ in range(3)
            ]
        )
    )

    result = get_alert_instances(limit=1)

    assert result["result_count"] == 1
    assert result["truncated"] is True


def test_grafana_health_returns_selected_health_fields(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: json_response(
            {
                "database": "ok",
                "version": "11.0.0",
                "commit": "abc123",
                "api_token": "private-token",
            }
        )
    )

    result = get_grafana_health()

    assert result["available"] is True
    assert result["status"] == "ok"
    assert result["version"] == "11.0.0"
    assert "private-token" not in json.dumps(result)


@pytest.mark.parametrize(
    ("status_code", "exception"),
    [
        (401, GrafanaAuthenticationError),
        (403, GrafanaPermissionError),
        (404, GrafanaNotFoundError),
        (500, GrafanaHTTPError),
    ],
)
def test_http_errors_are_mapped_without_response_body(
    configure_grafana: Callable[..., None],
    status_code: int,
    exception: type[Exception],
) -> None:
    configure_grafana(
        lambda request: httpx.Response(
            status_code,
            text="Authorization: Bearer private-token",
        )
    )

    with pytest.raises(exception) as raised:
        list_dashboards()
    assert "private-token" not in str(raised.value)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx.ConnectError("private token in error"), "Could not connect"),
        (httpx.ReadTimeout("private token in error"), "timed out"),
    ],
)
def test_connection_and_timeout_errors_are_safe(
    configure_grafana: Callable[..., None],
    failure: Exception,
    message: str,
) -> None:
    configure_grafana(lambda request: (_ for _ in ()).throw(failure))

    with pytest.raises(GrafanaUnavailableError, match=message) as raised:
        list_dashboards()
    assert "private token" not in str(raised.value)


def test_malformed_json_is_reported_without_echoing_body(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: httpx.Response(
            200,
            content=b'{"api_token":"private-token"',
        )
    )

    with pytest.raises(GrafanaAPIError, match="malformed JSON") as raised:
        list_dashboards()
    assert "private-token" not in str(raised.value)


def test_oversized_response_is_rejected(
    configure_grafana: Callable[..., None],
) -> None:
    configure_grafana(
        lambda request: httpx.Response(
            200,
            content=b"x" * (grafana_server.MAX_RESPONSE_BYTES + 1),
        )
    )

    with pytest.raises(GrafanaAPIError, match="exceeded"):
        list_dashboards()


def test_api_token_is_sent_as_bearer_and_never_returned(
    configure_grafana: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_headers: list[httpx.Headers] = []
    monkeypatch.setenv("GRAFANA_API_TOKEN", "grafana-secret-token")

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers)
        return json_response(
            [
                {
                    "uid": "ops",
                    "title": "grafana-secret-token",
                    "token": "other-secret",
                }
            ]
        )

    configure_grafana(handler)
    result = list_dashboards()

    assert captured_headers[0]["Authorization"] == "Bearer grafana-secret-token"
    assert "grafana-secret-token" not in json.dumps(result)
    assert "other-secret" not in json.dumps(result)


def test_no_authorization_header_without_configured_token(
    configure_grafana: Callable[..., None],
) -> None:
    captured_headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers)
        return json_response([])

    configure_grafana(handler)
    list_dashboards()

    assert "Authorization" not in captured_headers[0]


def test_missing_grafana_url_is_a_configuration_error(
    configure_grafana: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GRAFANA_URL")

    with pytest.raises(GrafanaConfigurationError, match="not configured"):
        list_dashboards()


@pytest.mark.parametrize(
    "url",
    [
        "ftp://grafana.example",
        "https://user:password@grafana.example",
        "https://grafana.example?token=secret",
        "https://grafana.example/a/%2e%2e/b",
    ],
)
def test_unsafe_grafana_base_url_is_rejected(
    configure_grafana: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    monkeypatch.setenv("GRAFANA_URL", url)

    with pytest.raises(GrafanaConfigurationError):
        list_dashboards()


def test_invalid_timeout_is_rejected(
    configure_grafana: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAFANA_TIMEOUT", "nan")

    with pytest.raises(GrafanaConfigurationError, match="GRAFANA_TIMEOUT"):
        list_dashboards()


def test_invalid_api_token_format_is_rejected(
    configure_grafana: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GRAFANA_API_TOKEN", "token with spaces")

    with pytest.raises(GrafanaConfigurationError, match="invalid characters"):
        list_dashboards()
