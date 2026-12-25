"""Tests for FastAPI endpoints and MCP client lifecycle."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.mcp.host.client import MCPServerStatus
from backend.app.mcp.host.exceptions import (
    MCPServerUnavailableError,
    MCPToolExecutionError,
    MCPToolTimeoutError,
    UnknownServerError,
    UnknownToolError,
)


@pytest.fixture
def mock_manager(monkeypatch):
    """Create a mocked MCP client manager."""

    manager = MagicMock()

    server_statuses = {
        "logs": MCPServerStatus(connected=True),
        "metrics": MCPServerStatus(connected=True),
        "prometheus": MCPServerStatus(
            connected=False,
            error_type="RuntimeError",
        ),
        "grafana": MCPServerStatus(connected=True),
    }

    manager.connect_all = AsyncMock(return_value=server_statuses)
    manager.close = AsyncMock()

    manager.connected_servers = ("logs", "metrics", "grafana")
    manager.connection_status = server_statuses

    tool = MagicMock()
    tool.as_dict.return_value = {
        "server_name": "logs",
        "name": "search_logs",
        "description": "Search application logs",
        "input_schema": {"type": "object"},
    }

    manager.list_available_tools.return_value = [tool]

    manager.call_tool = AsyncMock(
        return_value=SimpleNamespace(
            server_name="logs",
            tool_name="search_logs",
            content=[
                {"type": "text", "text": "Found logs"}
            ],
            structured_content={"matches": 1},
        )
    )

    monkeypatch.setattr(
        main,
        "MCPClientManager",
        lambda: manager,
    )

    return manager


def test_root_endpoint(mock_manager):
    """Test the root API endpoint."""

    with TestClient(main.app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(mock_manager):
    """Test the health API endpoint."""

    with TestClient(main.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_mcp_status_endpoint(mock_manager):
    """Test MCP server connection status endpoint."""

    with TestClient(main.app) as client:
        response = client.get("/mcp/status")

    assert response.status_code == 200

    data = response.json()

    assert data["total_servers"] == 4
    assert data["connected_count"] == 3
    assert data["connected_servers"] == [
        "logs",
        "metrics",
        "grafana",
    ]

    assert data["servers"]["prometheus"]["connected"] is False
    assert data["servers"]["prometheus"]["error_type"] == "RuntimeError"


def test_mcp_tools_endpoint(mock_manager):
    """Test MCP discovered tools endpoint."""

    with TestClient(main.app) as client:
        response = client.get("/mcp/tools")

    assert response.status_code == 200

    data = response.json()

    assert data["total_tools"] == 1
    assert data["tools"][0]["name"] == "search_logs"
    assert data["tools"][0]["server_name"] == "logs"


def test_mcp_connect_all_called_on_startup(mock_manager):
    """Verify MCP servers connect during application startup."""

    with TestClient(main.app):
        mock_manager.connect_all.assert_awaited_once()


def test_mcp_manager_closed_on_shutdown(mock_manager):
    """Verify MCP manager closes during application shutdown."""

    with TestClient(main.app):
        pass

    mock_manager.close.assert_awaited_once()


def test_mcp_manager_closed_when_startup_fails(mock_manager):
    """Verify MCP manager closes even if startup fails."""

    mock_manager.connect_all.side_effect = RuntimeError(
        "Startup failure"
    )

    with pytest.raises(RuntimeError, match="Startup failure"):
        with TestClient(main.app):
            pass

    mock_manager.close.assert_awaited_once()


def test_mcp_execute_success(mock_manager):
    """Test successful MCP tool execution."""

    payload = {
        "server_name": "logs",
        "tool_name": "search_logs",
        "arguments": {"query": "database error"},
    }

    with TestClient(main.app) as client:
        response = client.post("/mcp/execute", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "success"
    assert data["server_name"] == "logs"
    assert data["tool_name"] == "search_logs"
    assert data["content"][0]["text"] == "Found logs"
    assert data["structured_content"] == {"matches": 1}

    mock_manager.call_tool.assert_awaited_once_with(
        server_name="logs",
        tool_name="search_logs",
        arguments={"query": "database error"},
    )


@pytest.mark.parametrize(
    "exception",
    [
        UnknownServerError("Unknown server"),
        UnknownToolError("Unknown tool"),
    ],
)
def test_mcp_execute_not_found(mock_manager, exception):
    """Test unknown server and tool return HTTP 404."""

    mock_manager.call_tool.side_effect = exception

    payload = {
        "server_name": "logs",
        "tool_name": "search_logs",
        "arguments": {},
    }

    with TestClient(main.app) as client:
        response = client.post("/mcp/execute", json=payload)

    assert response.status_code == 404


def test_mcp_execute_server_unavailable(mock_manager):
    """Test unavailable MCP server returns HTTP 503."""

    mock_manager.call_tool.side_effect = MCPServerUnavailableError(
        "Server unavailable"
    )

    payload = {
        "server_name": "logs",
        "tool_name": "search_logs",
        "arguments": {},
    }

    with TestClient(main.app) as client:
        response = client.post("/mcp/execute", json=payload)

    assert response.status_code == 503


def test_mcp_execute_timeout(mock_manager):
    """Test MCP tool timeout returns HTTP 504."""

    mock_manager.call_tool.side_effect = MCPToolTimeoutError(
        "Tool execution timed out"
    )

    payload = {
        "server_name": "logs",
        "tool_name": "search_logs",
        "arguments": {},
    }

    with TestClient(main.app) as client:
        response = client.post("/mcp/execute", json=payload)

    assert response.status_code == 504


def test_mcp_execute_failure(mock_manager):
    """Test MCP tool execution failure returns HTTP 502."""

    mock_manager.call_tool.side_effect = MCPToolExecutionError(
        "Tool execution failed"
    )

    payload = {
        "server_name": "logs",
        "tool_name": "search_logs",
        "arguments": {},
    }

    with TestClient(main.app) as client:
        response = client.post("/mcp/execute", json=payload)

    assert response.status_code == 502


def test_mcp_execute_invalid_request(mock_manager):
    """Test invalid MCP execution request returns HTTP 422."""

    payload = {
        "server_name": "logs",
        "arguments": {},
    }

    with TestClient(main.app) as client:
        response = client.post("/mcp/execute", json=payload)

    assert response.status_code == 422