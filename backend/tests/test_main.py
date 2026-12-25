
"""Tests for FastAPI endpoints and MCP client lifecycle."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.mcp.host.client import MCPServerStatus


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
