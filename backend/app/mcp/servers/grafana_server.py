"""MCP tools for inspecting Grafana dashboards and alerting state."""

from __future__ import annotations

import json
import math
import os
import re
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx
from mcp.server.fastmcp import FastMCP

GRAFANA_URL_ENV_VAR = "GRAFANA_URL"
GRAFANA_API_TOKEN_ENV_VAR = "GRAFANA_API_TOKEN"
GRAFANA_TIMEOUT_ENV_VAR = "GRAFANA_TIMEOUT"
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_TIMEOUT_SECONDS = 120.0
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_DASHBOARD_UID = re.compile(r"[A-Za-z0-9_-]{1,40}\Z")
_SENSITIVE_KEY = re.compile(
    r"(?:password|passwd|secret|token|api[_-]?key|credential|authorization|"
    r"private[_-]?key|securejsondata)",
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
    "grafana-investigator",
    instructions=(
        "Inspect dashboards and alerting state from the configured Grafana API. "
        "Results redact secret-like values."
    ),
)


class GrafanaError(RuntimeError):
    """Base class for safe, user-facing Grafana integration errors."""


class GrafanaConfigurationError(GrafanaError):
    """Raised when Grafana URL, token, or timeout configuration is invalid."""


class GrafanaUnavailableError(GrafanaError):
    """Raised when Grafana cannot be reached."""


class GrafanaAuthenticationError(GrafanaError):
    """Raised when Grafana rejects the configured API token."""


class GrafanaPermissionError(GrafanaError):
    """Raised when the configured API token lacks required permissions."""


class GrafanaNotFoundError(GrafanaError):
    """Raised when the requested Grafana resource does not exist."""


class GrafanaHTTPError(GrafanaError):
    """Raised when Grafana returns an unsuccessful HTTP status."""


class GrafanaAPIError(GrafanaError):
    """Raised when Grafana returns malformed or oversized API data."""


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an integer")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")


def _validate_page(page: int) -> None:
    if isinstance(page, bool) or not isinstance(page, int):
        raise TypeError("page must be an integer")
    if page < 1:
        raise ValueError("page must be greater than zero")


def _validate_dashboard_uid(uid: object) -> str:
    if not isinstance(uid, str):
        raise TypeError("dashboard_uid must be a string")
    normalized = uid.strip()
    if not _DASHBOARD_UID.fullmatch(normalized):
        raise ValueError(
            "dashboard_uid must contain 1-40 letters, numbers, underscores, or hyphens"
        )
    return normalized


def _safe_string(value: str) -> str:
    value = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", value)
    configured_token = os.environ.get(GRAFANA_API_TOKEN_ENV_VAR, "").strip()
    if configured_token:
        value = value.replace(configured_token, "[REDACTED]")
    if _BEARER_TOKEN.search(value) or _SECRET_ASSIGNMENT.search(value):
        return "[REDACTED]"
    return value


def _sanitize(value: Any, key: str = "") -> Any:
    if key and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            _safe_string(str(child_key)): _sanitize(child_value, str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return _safe_string(value)
    return value


def _grafana_config() -> tuple[str, str | None, float]:
    configured_url = os.environ.get(GRAFANA_URL_ENV_VAR, "").strip()
    if not configured_url:
        raise GrafanaConfigurationError(f"{GRAFANA_URL_ENV_VAR} is not configured")
    try:
        parsed = urlsplit(configured_url)
        port = parsed.port
    except ValueError as exc:
        raise GrafanaConfigurationError(
            f"{GRAFANA_URL_ENV_VAR} is not a valid HTTP URL"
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
        raise GrafanaConfigurationError(
            f"{GRAFANA_URL_ENV_VAR} must be a safe HTTP(S) base URL "
            "without credentials, query, or fragment"
        )

    token = os.environ.get(GRAFANA_API_TOKEN_ENV_VAR, "").strip() or None
    if token and (
        len(token) > 8192
        or any(character.isspace() or ord(character) < 32 for character in token)
    ):
        raise GrafanaConfigurationError(
            f"{GRAFANA_API_TOKEN_ENV_VAR} contains invalid characters"
        )

    timeout_value = os.environ.get(
        GRAFANA_TIMEOUT_ENV_VAR,
        str(DEFAULT_TIMEOUT_SECONDS),
    )
    try:
        timeout = float(timeout_value)
    except (TypeError, ValueError) as exc:
        raise GrafanaConfigurationError(
            f"{GRAFANA_TIMEOUT_ENV_VAR} must be a number"
        ) from exc
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise GrafanaConfigurationError(
            f"{GRAFANA_TIMEOUT_ENV_VAR} must be greater than 0 "
            f"and no more than {MAX_TIMEOUT_SECONDS} seconds"
        )
    return configured_url.rstrip("/"), token, timeout


class GrafanaAPIClient:
    """Synchronous client for the supported Grafana HTTP API routes."""

    def __init__(self) -> None:
        self.base_url, self.api_token, self.timeout = _grafana_config()

    def get(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        headers = (
            {"Authorization": f"Bearer {self.api_token}"}
            if self.api_token
            else {}
        )
        try:
            with httpx.Client(
                timeout=httpx.Timeout(self.timeout),
                follow_redirects=False,
            ) as client:
                with client.stream(
                    "GET",
                    f"{self.base_url}{endpoint}",
                    params=params,
                    headers=headers,
                ) as response:
                    if response.status_code == 401:
                        raise GrafanaAuthenticationError(
                            "Grafana authentication failed (HTTP 401)"
                        )
                    if response.status_code == 403:
                        raise GrafanaPermissionError(
                            "Grafana denied access to the requested resource (HTTP 403)"
                        )
                    if response.status_code == 404:
                        raise GrafanaNotFoundError(
                            "Grafana resource was not found (HTTP 404)"
                        )
                    if response.status_code < 200 or response.status_code >= 300:
                        raise GrafanaHTTPError(
                            f"Grafana returned HTTP {response.status_code}"
                        )

                    content_length = response.headers.get("content-length")
                    if content_length is not None:
                        try:
                            if int(content_length) > MAX_RESPONSE_BYTES:
                                raise GrafanaAPIError(
                                    "Grafana response exceeded the "
                                    f"{MAX_RESPONSE_BYTES}-byte limit"
                                )
                        except ValueError:
                            pass
                    chunks: list[bytes] = []
                    total_size = 0
                    for chunk in response.iter_bytes():
                        total_size += len(chunk)
                        if total_size > MAX_RESPONSE_BYTES:
                            raise GrafanaAPIError(
                                "Grafana response exceeded the "
                                f"{MAX_RESPONSE_BYTES}-byte limit"
                            )
                        chunks.append(chunk)
                    return httpx.Response(
                        response.status_code,
                        headers=response.headers,
                        content=b"".join(chunks),
                        request=response.request,
                    )
        except httpx.TimeoutException as exc:
            raise GrafanaUnavailableError("Grafana request timed out") from exc
        except httpx.RequestError as exc:
            raise GrafanaUnavailableError("Could not connect to Grafana") from exc

    def get_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        response = self.get(endpoint, params)
        try:
            return response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            raise GrafanaAPIError("Grafana returned malformed JSON") from exc


def _client() -> GrafanaAPIClient:
    return GrafanaAPIClient()


def _dashboard_payload(uid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        payload = _client().get_json(f"/api/dashboards/uid/{uid}")
    except GrafanaNotFoundError as exc:
        raise GrafanaNotFoundError(
            f"Grafana dashboard {uid!r} was not found"
        ) from exc
    if not isinstance(payload, dict):
        raise GrafanaAPIError("Grafana dashboard response must be an object")
    dashboard = payload.get("dashboard")
    meta = payload.get("meta", {})
    if not isinstance(dashboard, dict) or not isinstance(meta, dict):
        raise GrafanaAPIError("Grafana returned malformed dashboard details")
    if (
        not isinstance(dashboard.get("uid"), str)
        or not isinstance(dashboard.get("title"), str)
    ):
        raise GrafanaAPIError(
            "Grafana dashboard details are missing a valid UID or title"
        )
    return dashboard, meta


def _project_dashboard(dashboard: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    folder = {
        key: meta[key]
        for key in ("folderUid", "folderTitle", "folderId", "folderUrl")
        if key in meta
    }
    metadata = {
        key: dashboard[key]
        for key in (
            "version",
            "schemaVersion",
            "tags",
            "timezone",
            "editable",
            "created",
            "updated",
            "createdBy",
            "updatedBy",
        )
        if key in dashboard
    }
    return _sanitize(
        {
            "uid": dashboard.get("uid"),
            "title": dashboard.get("title"),
            "folder": folder,
            "metadata": metadata,
            "meta": {
                key: meta[key]
                for key in ("slug", "canSave", "canEdit", "provisioned")
                if key in meta
            },
        }
    )


def _extract_panels(dashboard: dict[str, Any], limit: int) -> tuple[list[dict[str, Any]], bool]:
    roots = dashboard.get("panels", [])
    if not isinstance(roots, list):
        raise GrafanaAPIError("Grafana dashboard panels must be a list")
    pending = list(reversed(roots))
    panels: list[dict[str, Any]] = []
    truncated = False
    while pending:
        panel = pending.pop()
        if not isinstance(panel, dict):
            raise GrafanaAPIError("Grafana returned a malformed dashboard panel")
        nested_panels = panel.get("panels", [])
        if nested_panels:
            if not isinstance(nested_panels, list):
                raise GrafanaAPIError("Grafana panel children must be a list")
            pending.extend(reversed(nested_panels))
        if panel.get("type") == "row":
            continue
        targets = panel.get("targets", [])
        if not isinstance(targets, list):
            raise GrafanaAPIError("Grafana panel targets must be a list")
        if any(not isinstance(target, dict) for target in targets):
            raise GrafanaAPIError("Grafana panel targets must contain objects")
        if len(panels) >= limit:
            truncated = True
            continue
        panels.append(
            _sanitize(
                {
                    "id": panel.get("id"),
                    "title": panel.get("title"),
                    "type": panel.get("type"),
                    "targets": targets,
                    "description": panel.get("description"),
                    "gridPos": panel.get("gridPos"),
                    "datasource": panel.get("datasource"),
                }
            )
        )
    return panels, truncated


def _flatten_alert_rules(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        namespaces = payload
    elif isinstance(payload, dict):
        namespaces = [
            {"name": name, **namespace}
            for name, namespace in payload.items()
            if isinstance(namespace, dict)
        ]
    else:
        raise GrafanaAPIError("Grafana alert rules response must be a list or object")

    rules: list[dict[str, Any]] = []
    for namespace in namespaces:
        if not isinstance(namespace, dict):
            raise GrafanaAPIError("Grafana returned a malformed alert namespace")
        groups = namespace.get("groups", [])
        if not isinstance(groups, list):
            raise GrafanaAPIError("Grafana alert rule groups must be a list")
        for group in groups:
            if not isinstance(group, dict):
                raise GrafanaAPIError("Grafana returned a malformed alert rule group")
            group_rules = group.get("rules", [])
            if not isinstance(group_rules, list):
                raise GrafanaAPIError("Grafana alert rules must be a list")
            for rule in group_rules:
                if not isinstance(rule, dict):
                    raise GrafanaAPIError("Grafana returned a malformed alert rule")
                name = rule.get("name", rule.get("title"))
                labels = rule.get("labels", {})
                annotations = rule.get("annotations", {})
                state = rule.get("state", rule.get("health", "unknown"))
                if not isinstance(name, str) or not name:
                    raise GrafanaAPIError("Grafana alert rule is missing its name")
                if not isinstance(labels, dict) or not isinstance(annotations, dict):
                    raise GrafanaAPIError(
                        "Grafana alert rule labels and annotations must be objects"
                    )
                if not isinstance(state, str):
                    raise GrafanaAPIError("Grafana alert rule state must be a string")
                rules.append(
                    _sanitize(
                        {
                            "name": name,
                            "uid": rule.get("uid"),
                            "state": state,
                            "health": rule.get("health"),
                            "labels": labels,
                            "annotations": annotations,
                            "namespace": namespace.get("name"),
                            "folder_uid": rule.get(
                                "folderUID",
                                namespace.get("uid"),
                            ),
                            "rule_group": group.get("name"),
                            "for": rule.get("for"),
                        }
                    )
                )
    return rules


@mcp.tool()
def list_dashboards(
    limit: int = DEFAULT_LIMIT,
    page: int = 1,
) -> dict[str, Any]:
    """List a bounded page of Grafana dashboards."""
    _validate_limit(limit)
    _validate_page(page)
    payload = _client().get_json(
        "/api/search",
        {"type": "dash-db", "limit": limit, "page": page},
    )
    if not isinstance(payload, list):
        raise GrafanaAPIError("Grafana dashboard search response must be a list")
    dashboards: list[dict[str, Any]] = []
    for item in payload[:limit]:
        if not isinstance(item, dict):
            raise GrafanaAPIError("Grafana returned a malformed dashboard entry")
        dashboards.append(
            _sanitize(
                {
                    key: item[key]
                    for key in (
                        "uid",
                        "title",
                        "folderUid",
                        "folderTitle",
                        "type",
                        "tags",
                    )
                    if key in item
                }
            )
        )
        dashboard = dashboards[-1]
        if not isinstance(dashboard.get("uid"), str) or not isinstance(
            dashboard.get("title"), str
        ):
            raise GrafanaAPIError(
                "Grafana dashboard search entries require a UID and title"
            )
    return {
        "dashboards": dashboards,
        "page": page,
        "limit": limit,
        "result_count": len(dashboards),
        "truncated": len(payload) > limit,
    }


@mcp.tool()
def get_dashboard(dashboard_uid: str) -> dict[str, Any]:
    """Get dashboard identity, folder, and selected dashboard metadata by UID."""
    uid = _validate_dashboard_uid(dashboard_uid)
    dashboard, meta = _dashboard_payload(uid)
    return _project_dashboard(dashboard, meta)


@mcp.tool()
def get_dashboard_panels(
    dashboard_uid: str,
    limit: int = DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Extract bounded panel metadata and query targets from a dashboard."""
    uid = _validate_dashboard_uid(dashboard_uid)
    _validate_limit(limit)
    dashboard, meta = _dashboard_payload(uid)
    panels, truncated = _extract_panels(dashboard, limit)
    details = _project_dashboard(dashboard, meta)
    return {
        "dashboard": details,
        "panels": panels,
        "result_count": len(panels),
        "truncated": truncated,
    }


@mcp.tool()
def get_alert_rules(limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Return bounded Grafana alert rules with current state and labels."""
    _validate_limit(limit)
    payload = _client().get_json("/api/ruler/grafana/api/v1/rules")
    rules = _flatten_alert_rules(payload)
    selected = rules[:limit]
    return {
        "rules": selected,
        "result_count": len(selected),
        "truncated": len(rules) > limit,
    }


@mcp.tool()
def get_alert_instances(limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Return bounded active Grafana alert instances with state and annotations."""
    _validate_limit(limit)
    payload = _client().get_json("/api/alertmanager/grafana/api/v2/alerts")
    if not isinstance(payload, list):
        raise GrafanaAPIError("Grafana alert instances response must be a list")
    instances: list[dict[str, Any]] = []
    for alert in payload[:limit]:
        if not isinstance(alert, dict):
            raise GrafanaAPIError("Grafana returned a malformed alert instance")
        status = alert.get("status", {})
        if not isinstance(status, dict):
            raise GrafanaAPIError("Grafana alert status must be an object")
        labels = alert.get("labels", {})
        annotations = alert.get("annotations", {})
        state = status.get("state", "unknown")
        if not isinstance(labels, dict) or not isinstance(annotations, dict):
            raise GrafanaAPIError(
                "Grafana alert labels and annotations must be objects"
            )
        if not isinstance(state, str):
            raise GrafanaAPIError("Grafana alert state must be a string")
        instances.append(
            _sanitize(
                {
                    "state": state,
                    "labels": labels,
                    "annotations": annotations,
                    "startsAt": alert.get("startsAt"),
                    "endsAt": alert.get("endsAt"),
                    "fingerprint": alert.get("fingerprint"),
                }
            )
        )
    return {
        "instances": instances,
        "result_count": len(instances),
        "truncated": len(payload) > limit,
    }


@mcp.tool()
def get_grafana_health() -> dict[str, Any]:
    """Check Grafana availability using its public health endpoint."""
    try:
        payload = _client().get_json("/api/health")
    except GrafanaConfigurationError as exc:
        return {
            "available": False,
            "status": "unconfigured",
            "message": str(exc),
        }
    except GrafanaAuthenticationError:
        return {
            "available": False,
            "status": "authentication_failed",
            "message": "Grafana rejected the configured API token",
        }
    except GrafanaPermissionError:
        return {
            "available": False,
            "status": "permission_denied",
            "message": "Grafana denied the health check",
        }
    except GrafanaError:
        return {
            "available": False,
            "status": "unavailable",
            "message": "Grafana health check failed",
        }
    if not isinstance(payload, dict):
        raise GrafanaAPIError("Grafana health response must be an object")
    return _sanitize(
        {
            "available": True,
            "status": "ok",
            "database": payload.get("database"),
            "version": payload.get("version"),
            "commit": payload.get("commit"),
        }
    )


def main() -> None:
    """Run the Grafana MCP server over stdio for local MCP clients."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
