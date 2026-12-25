from __future__ import annotations

import asyncio
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from mcp.types import CallToolResult, ListToolsResult, TextContent, Tool

from backend.app.mcp.host import client as client_module
from backend.app.mcp.host.client import (
    DEFAULT_SERVER_SPECS,
    MCPClientManager,
    MCPServerSpec,
    MCPServerStatus,
)
from backend.app.mcp.host.exceptions import (
    DuplicateToolRegistrationError,
    MCPManagerClosedError,
    MCPServerUnavailableError,
    MCPToolExecutionError,
    MCPToolTimeoutError,
    UnknownServerError,
    UnknownToolError,
)
from backend.app.mcp.host.registry import ToolRegistry


class _NullSocket:
    def setblocking(self, _blocking: bool) -> None:
        pass

    def fileno(self) -> int:
        return -1

    def close(self) -> None:
        pass

    def send(self, data: bytes) -> int:
        return len(data)


if hasattr(asyncio, "ProactorEventLoop"):
    class _NoLoopbackProactorEventLoop(asyncio.ProactorEventLoop):
        def _make_self_pipe(self) -> None:
            self._ssock = _NullSocket()
            self._csock = _NullSocket()
            self._internal_fds += 1

        def _loop_self_reading(self, _future: Any = None) -> None:
            return

        def _write_to_self(self) -> None:
            return


    _TEST_LOOP_FACTORY = _NoLoopbackProactorEventLoop
else:
    _TEST_LOOP_FACTORY = asyncio.SelectorEventLoop


def make_tool(name: str, description: str = "Test tool") -> Tool:
    return Tool(
        name=name,
        description=description,
        inputSchema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
        },
    )


class FakeHarness:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        project_root: Path,
    ) -> None:
        self.opened_parameters: list[Any] = []
        self.opened_stderr: list[Any] = []
        self.transport_exits: list[str] = []
        self.session_enters: list[str] = []
        self.session_exits: list[str] = []
        self.initialized: list[str] = []
        self.calls: list[tuple[str, str, dict[str, Any], Any]] = []
        self.fail_stdio: set[str] = set()
        self.fail_initialize: set[str] = set()
        self.fail_list_tools: set[str] = set()
        self.list_pages: dict[str, list[list[Tool]]] = {}
        self.call_outcomes: dict[tuple[str, str], Any] = {}
        self.project_root = project_root
        self.monkeypatch = monkeypatch

        @asynccontextmanager
        async def fake_stdio(parameters: Any, errlog: Any):
            module = parameters.args[1]
            self.opened_parameters.append(parameters)
            self.opened_stderr.append(errlog)
            if module in self.fail_stdio:
                raise RuntimeError("stderr contains a private token")
            try:
                yield module, module
            finally:
                self.transport_exits.append(module)

        class FakeSession:
            def __init__(inner_self, module: str, _write_stream: str) -> None:
                inner_self.module = module
                inner_self.name = module.rsplit(".", 1)[-1].replace("_server", "")

            async def __aenter__(inner_self) -> FakeSession:
                self.session_enters.append(inner_self.name)
                return inner_self

            async def __aexit__(
                inner_self,
                exc_type: Any,
                exc: Any,
                traceback: Any,
            ) -> None:
                self.session_exits.append(inner_self.name)

            async def initialize(inner_self) -> None:
                self.initialized.append(inner_self.name)
                if inner_self.module in self.fail_initialize:
                    raise RuntimeError("API token must not escape")

            async def list_tools(
                inner_self,
                cursor: str | None = None,
            ) -> ListToolsResult:
                if inner_self.module in self.fail_list_tools:
                    raise RuntimeError("private API token")
                pages = self.list_pages.get(
                    inner_self.name,
                    [[make_tool("echo")]],
                )
                page_number = 0 if cursor is None else int(cursor)
                next_cursor = (
                    str(page_number + 1)
                    if page_number + 1 < len(pages)
                    else None
                )
                return ListToolsResult(
                    tools=pages[page_number],
                    nextCursor=next_cursor,
                )

            async def call_tool(
                inner_self,
                name: str,
                arguments: dict[str, Any] | None = None,
                read_timeout_seconds: Any = None,
            ) -> CallToolResult:
                self.calls.append(
                    (
                        inner_self.name,
                        name,
                        arguments or {},
                        read_timeout_seconds,
                    )
                )
                outcome = self.call_outcomes.get(
                    (inner_self.name, name),
                    CallToolResult(
                        content=[TextContent(type="text", text='{"ok":true}')],
                        structuredContent={"ok": True},
                    ),
                )
                if isinstance(outcome, tuple) and outcome[0] == "delay":
                    await asyncio.sleep(outcome[1])
                    outcome = outcome[2]
                if isinstance(outcome, BaseException):
                    raise outcome
                return outcome

        def fake_session_factory(
            read_stream: str,
            write_stream: str,
        ) -> FakeSession:
            return FakeSession(read_stream, write_stream)

        monkeypatch.setattr(client_module, "stdio_client", fake_stdio)
        monkeypatch.setattr(client_module, "ClientSession", fake_session_factory)

    def manager(self, **kwargs: Any) -> MCPClientManager:
        return MCPClientManager(project_root=self.project_root, **kwargs)


@pytest.fixture
def harness(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> FakeHarness:
    return FakeHarness(monkeypatch, tmp_path)


@pytest.fixture
def anyio_backend() -> tuple[str, dict[str, Any]]:
    # Stdio and MCP sessions are mocked, so these tests need no loopback socket.
    return "asyncio", {"loop_factory": _TEST_LOOP_FACTORY}


def test_default_server_configuration_uses_real_module_entry_points(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()
    default_manager = MCPClientManager()

    assert manager.python_executable == sys.executable
    assert manager.project_root == harness.project_root
    assert default_manager.project_root == Path(__file__).resolve().parents[2]
    assert [
        (spec.name, spec.module) for spec in DEFAULT_SERVER_SPECS
    ] == [
        ("logs", "backend.app.mcp.servers.logs_server"),
        ("metrics", "backend.app.mcp.servers.metrics_server"),
        ("prometheus", "backend.app.mcp.servers.prometheus_server"),
        ("grafana", "backend.app.mcp.servers.grafana_server"),
    ]
    assert len(manager.server_specs) == 4


def test_server_parameters_use_project_python_root_and_inherited_environment(
    harness: FakeHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv_path = harness.project_root / ".env"
    dotenv_path.write_text(
        "DOTENV_ONLY=value-from-file\nGRAFANA_API_TOKEN=file-token\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GRAFANA_API_TOKEN", "process-token")
    monkeypatch.setenv("MCP_LOG_FILE", "D:\\logs\\test.jsonl")
    monkeypatch.setenv("MCP_METRICS_FILE", "D:\\metrics\\test.json")
    manager = harness.manager(environment={"EXTRA_SETTING": "available"})
    parameters = manager._server_parameters(manager.server_specs["logs"])

    assert parameters.command == sys.executable
    assert parameters.args == [
        "-m",
        "backend.app.mcp.servers.logs_server",
    ]
    assert parameters.cwd == harness.project_root
    assert parameters.env["DOTENV_ONLY"] == "value-from-file"
    assert parameters.env["GRAFANA_API_TOKEN"] == "process-token"
    assert parameters.env["MCP_LOG_FILE"] == "D:\\logs\\test.jsonl"
    assert parameters.env["MCP_METRICS_FILE"] == "D:\\metrics\\test.json"
    assert parameters.env["EXTRA_SETTING"] == "available"
    assert parameters.env["PYTHONPATH"].split(";")[0] == str(harness.project_root)


@pytest.mark.anyio
async def test_connect_all_initializes_sessions_and_discovers_paginated_tools(
    harness: FakeHarness,
) -> None:
    harness.list_pages["logs"] = [
        [make_tool("first")],
        [make_tool("second", "second page")],
    ]
    manager = harness.manager()

    statuses = await manager.connect_all()

    assert statuses == {
        "logs": MCPServerStatus(connected=True),
        "metrics": MCPServerStatus(connected=True),
        "prometheus": MCPServerStatus(connected=True),
        "grafana": MCPServerStatus(connected=True),
    }
    assert set(harness.initialized) == {"logs", "metrics", "prometheus", "grafana"}
    assert len(manager.list_available_tools("logs")) == 2
    assert len(manager.list_available_tools()) == 5
    assert all(not stream.closed for stream in harness.opened_stderr)
    await manager.close()
    assert all(stream.closed for stream in harness.opened_stderr)


@pytest.mark.anyio
async def test_connect_all_is_safe_to_repeat_without_duplicate_registrations(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()

    first = await manager.connect_all()
    second = await manager.connect_all()

    assert first == second
    assert len(harness.opened_parameters) == 4
    assert len(manager.list_available_tools()) == 4
    await manager.close()


def test_registry_scopes_tools_and_returns_detached_metadata() -> None:
    registry = ToolRegistry({"logs", "metrics"})
    registry.register_tools("logs", [make_tool("search")])
    registration = registry.get_tool("logs", "search")
    registration.input_schema["properties"]["value"]["type"] = "integer"

    assert registry.get_tool("logs", "search").input_schema["properties"][
        "value"
    ]["type"] == "string"
    assert [item.name for item in registry.list_tools()] == ["search"]


def test_registry_rejects_duplicate_registration_atomically() -> None:
    registry = ToolRegistry({"logs"})
    registry.register_tools("logs", [make_tool("existing")])

    with pytest.raises(DuplicateToolRegistrationError):
        registry.register_tools(
            "logs",
            [make_tool("new"), make_tool("existing")],
        )

    assert [item.name for item in registry.list_tools()] == ["existing"]


def test_registry_allows_same_tool_name_for_different_servers() -> None:
    registry = ToolRegistry({"logs", "metrics"})
    registry.register_tools("logs", [make_tool("health")])
    registry.register_tools("metrics", [make_tool("health")])

    assert len(registry.list_tools()) == 2
    assert registry.get_tool("logs", "health").server_name == "logs"
    assert registry.get_tool("metrics", "health").server_name == "metrics"


@pytest.mark.anyio
async def test_call_tool_returns_consistent_structured_sanitized_result(
    harness: FakeHarness,
) -> None:
    manager = harness.manager(environment={"GRAFANA_API_TOKEN": "secret-api-token"})
    await manager.connect_all()
    harness.call_outcomes[("logs", "echo")] = CallToolResult(
        content=[
            TextContent(
                type="text",
                text='{"authorization":"Bearer secret-api-token","ok":true}',
            )
        ],
        structuredContent={
            "ok": True,
            "api_token": "secret-api-token",
            "message": "credential=secret-api-token extra-text",
        },
    )

    result = await manager.call_tool("logs", "echo", {"value": "hello"})

    assert result.as_dict() == {
        "server_name": "logs",
        "tool_name": "echo",
        "content": [
            {
                "type": "text",
                "text": '{"authorization":"Bearer [REDACTED]","ok":true}',
            }
        ],
        "structured_content": {
            "ok": True,
            "api_token": "[REDACTED]",
            "message": "[REDACTED]",
        },
        "is_error": False,
    }
    assert harness.calls[0][2] == {"value": "hello"}
    assert harness.calls[0][3] == timedelta(seconds=manager.tool_timeout)
    assert "secret-api-token" not in repr(result)
    await manager.close()


@pytest.mark.anyio
async def test_call_tool_reports_unknown_server_and_unknown_tool(
    harness: FakeHarness,
) -> None:
    manager = harness.manager(environment={"GRAFANA_API_TOKEN": "private-token"})
    await manager.connect_all()

    with pytest.raises(UnknownServerError) as unknown_server:
        await manager.call_tool("private-token", "echo")
    with pytest.raises(UnknownToolError) as unknown_tool:
        await manager.call_tool("logs", "private-token")
    assert "private-token" not in str(unknown_server.value)
    assert "private-token" not in str(unknown_tool.value)

    await manager.close()


@pytest.mark.anyio
async def test_call_tool_rejects_unavailable_server(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()

    with pytest.raises(MCPServerUnavailableError):
        await manager.call_tool("logs", "echo")

    await manager.close()


@pytest.mark.anyio
async def test_individual_server_connection_failure_does_not_block_others(
    harness: FakeHarness,
) -> None:
    harness.fail_stdio.add("backend.app.mcp.servers.metrics_server")
    manager = harness.manager()

    statuses = await manager.connect_all()

    assert statuses["logs"].connected is True
    assert statuses["metrics"].connected is False
    assert statuses["metrics"].error_type == "RuntimeError"
    assert set(manager.connected_servers) == {"logs", "prometheus", "grafana"}
    assert [tool.server_name for tool in manager.list_available_tools()] == [
        "grafana",
        "logs",
        "prometheus",
    ]
    await manager.close()


@pytest.mark.anyio
async def test_failed_initialization_closes_session_and_stdio_transport(
    harness: FakeHarness,
) -> None:
    harness.fail_initialize.add("backend.app.mcp.servers.metrics_server")
    manager = harness.manager()

    statuses = await manager.connect_all()

    assert statuses["metrics"].connected is False
    assert "metrics" in harness.session_exits
    assert "backend.app.mcp.servers.metrics_server" in harness.transport_exits
    assert harness.opened_stderr[1].closed
    assert not harness.opened_stderr[0].closed
    await manager.close()


@pytest.mark.anyio
async def test_tool_execution_failure_does_not_expose_exception_details(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()
    await manager.connect_all()
    harness.call_outcomes[("logs", "echo")] = RuntimeError(
        "grafana token is highly-sensitive"
    )

    with pytest.raises(MCPToolExecutionError) as raised:
        await manager.call_tool("logs", "echo")

    assert "highly-sensitive" not in str(raised.value)
    assert "token is" not in str(raised.value)
    await manager.close()


@pytest.mark.anyio
async def test_mcp_error_result_is_not_returned_to_caller(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()
    await manager.connect_all()
    harness.call_outcomes[("logs", "echo")] = CallToolResult(
        content=[TextContent(type="text", text="password=private-value")],
        isError=True,
    )

    with pytest.raises(MCPToolExecutionError, match="returned an error") as raised:
        await manager.call_tool("logs", "echo")

    assert "private-value" not in str(raised.value)
    await manager.close()


@pytest.mark.anyio
async def test_tool_timeout_is_reported_and_cancellation_is_clean(
    harness: FakeHarness,
) -> None:
    manager = harness.manager(tool_timeout=0.01)
    await manager.connect_all()
    harness.call_outcomes[("logs", "echo")] = (
        "delay",
        0.1,
        CallToolResult(content=[TextContent(type="text", text="late")]),
    )

    with pytest.raises(MCPToolTimeoutError, match="timed out"):
        await manager.call_tool("logs", "echo")

    assert len(manager.connected_servers) == 4
    await manager.close()


@pytest.mark.anyio
async def test_connect_timeout_marks_only_slow_server_unavailable(
    harness: FakeHarness,
) -> None:
    manager = harness.manager(connection_timeout=0.01)

    # Replace the session factory with one whose initialize call exceeds the limit.
    class DelayedSession:
        def __init__(self, module: str, _write: str) -> None:
            self.module = module
            self.name = module.rsplit(".", 1)[-1].replace("_server", "")

        async def __aenter__(self) -> DelayedSession:
            harness.session_enters.append(self.name)
            return self

        async def __aexit__(self, *args: Any) -> None:
            harness.session_exits.append(self.name)

        async def initialize(self) -> None:
            if self.name == "metrics":
                await asyncio.sleep(0.1)

        async def list_tools(self, cursor: str | None = None) -> ListToolsResult:
            return ListToolsResult(tools=[make_tool("echo")])

    harness.monkeypatch.setattr(client_module, "ClientSession", DelayedSession)

    statuses = await manager.connect_all()

    assert statuses["logs"].connected is True
    assert statuses["metrics"].connected is False
    assert statuses["metrics"].error_type == "TimeoutError"
    assert "metrics" in harness.session_exits
    await manager.close()


@pytest.mark.anyio
async def test_clean_shutdown_is_idempotent_and_clears_tools(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()
    await manager.connect_all()

    await manager.close()
    first_exit_counts = (
        len(harness.transport_exits),
        len(harness.session_exits),
    )
    await manager.close()

    assert first_exit_counts == (4, 4)
    assert (
        len(harness.transport_exits),
        len(harness.session_exits),
    ) == first_exit_counts
    assert manager.connected_servers == ()
    with pytest.raises(MCPManagerClosedError):
        manager.list_available_tools()
    with pytest.raises(MCPManagerClosedError):
        await manager.call_tool("logs", "echo")


@pytest.mark.anyio
async def test_manager_async_context_connects_and_closes(
    harness: FakeHarness,
) -> None:
    manager = harness.manager()

    async with manager as entered_manager:
        assert entered_manager is manager
        assert len(manager.connected_servers) == 4

    assert manager.connected_servers == ()
    assert len(harness.transport_exits) == 4
