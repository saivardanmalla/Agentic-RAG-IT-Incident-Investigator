"""Asynchronous manager for the project's stdio MCP servers."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import os
import re
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, TextIO

from dotenv import dotenv_values
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from backend.app.mcp.host.exceptions import (
    MCPManagerClosedError,
    MCPServerUnavailableError,
    MCPToolExecutionError,
    MCPToolTimeoutError,
    UnknownServerError,
)
from backend.app.mcp.host.registry import ToolRegistration, ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_CONNECTION_TIMEOUT_SECONDS = 15.0
DEFAULT_TOOL_TIMEOUT_SECONDS = 30.0
MAX_OPERATION_TIMEOUT_SECONDS = 300.0
MAX_TOOL_RESPONSE_BYTES = 10 * 1024 * 1024
MAX_TOOL_LIST_PAGES = 100
_SENSITIVE_ENV_NAME = re.compile(
    r"(?:TOKEN|SECRET|PASSWORD|CREDENTIAL|API[_-]?KEY|PRIVATE[_-]?KEY|AUTHORIZATION)",
    re.IGNORECASE,
)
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


@dataclass(frozen=True)
class MCPServerSpec:
    """Python module entry point for one stdio MCP server."""

    name: str
    module: str


DEFAULT_SERVER_SPECS = (
    MCPServerSpec("logs", "backend.app.mcp.servers.logs_server"),
    MCPServerSpec("metrics", "backend.app.mcp.servers.metrics_server"),
    MCPServerSpec("prometheus", "backend.app.mcp.servers.prometheus_server"),
    MCPServerSpec("grafana", "backend.app.mcp.servers.grafana_server"),
)


@dataclass(frozen=True)
class MCPServerStatus:
    """Safe connection state for one configured MCP server."""

    connected: bool
    error_type: str | None = None


@dataclass(frozen=True)
class MCPToolCallResult:
    """Consistent, sanitized result wrapper for a successful MCP tool call."""

    server_name: str
    tool_name: str
    content: list[Any]
    structured_content: dict[str, Any] | None
    is_error: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Return a detached result payload."""
        return {
            "server_name": self.server_name,
            "tool_name": self.tool_name,
            "content": copy.deepcopy(self.content),
            "structured_content": copy.deepcopy(self.structured_content),
            "is_error": self.is_error,
        }


def _validate_timeout(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    try:
        timeout = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(timeout) or not 0 < timeout <= MAX_OPERATION_TIMEOUT_SECONDS:
        raise ValueError(
            f"{name} must be greater than 0 and no more than "
            f"{MAX_OPERATION_TIMEOUT_SECONDS} seconds"
        )
    return timeout


def _stderr_sink() -> TextIO:
    """Open a discard sink so child stderr cannot leak secrets to host logs."""
    return open(os.devnull, "w", encoding="utf-8")


def _safe_string(value: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        value = value.replace(secret, "[REDACTED]")
    value = _URL_CREDENTIALS.sub(r"\1[REDACTED]@", value)
    if _BEARER_TOKEN.search(value) or _SECRET_ASSIGNMENT.search(value):
        return "[REDACTED]"
    return value


def _sanitize_result(value: Any, secrets: tuple[str, ...], key: str = "") -> Any:
    if key and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            _safe_string(str(child_key), secrets): _sanitize_result(
                child_value,
                secrets,
                str(child_key),
            )
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_result(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_result(item, secrets) for item in value]
    if isinstance(value, str):
        return _safe_string(value, secrets)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError("MCP tool result contains a non-JSON value")


def _secret_values(environment: dict[str, str]) -> tuple[str, ...]:
    values = {
        value
        for key, value in environment.items()
        if _SENSITIVE_ENV_NAME.search(key) and value
    }
    return tuple(sorted(values, key=len, reverse=True))


class MCPClientManager:
    """Launch, discover, call, and cleanly close configured stdio MCP servers."""

    def __init__(
        self,
        server_specs: tuple[MCPServerSpec, ...] = DEFAULT_SERVER_SPECS,
        *,
        python_executable: str | Path | None = None,
        project_root: str | Path | None = None,
        connection_timeout: float = DEFAULT_CONNECTION_TIMEOUT_SECONDS,
        tool_timeout: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
        environment: dict[str, str] | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        specs = tuple(server_specs)
        if not specs:
            raise ValueError("at least one MCP server must be configured")
        if any(not isinstance(spec, MCPServerSpec) for spec in specs):
            raise TypeError("server_specs must contain MCPServerSpec values")
        if any(
            not isinstance(spec.name, str)
            or not spec.name.strip()
            or not isinstance(spec.module, str)
            or not spec.module.strip()
            for spec in specs
        ):
            raise ValueError("MCP server names and module paths must not be empty")
        names = [spec.name for spec in specs]
        if len(set(names)) != len(names):
            raise ValueError("MCP server names must be unique")

        self.server_specs = {spec.name: spec for spec in specs}
        self.python_executable = str(python_executable or sys.executable)
        self.project_root = Path(
            project_root or Path(__file__).resolve().parents[4]
        ).resolve()
        if not self.project_root.is_dir():
            raise ValueError("project_root must be an existing directory")
        self.connection_timeout = _validate_timeout(
            connection_timeout,
            "connection_timeout",
        )
        self.tool_timeout = _validate_timeout(tool_timeout, "tool_timeout")
        self._environment_overrides = dict(environment or {})
        if any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in self._environment_overrides.items()
        ):
            raise TypeError("environment overrides must contain string keys and values")
        self.registry = registry or ToolRegistry(set(self.server_specs))
        self.registry.set_servers(set(self.server_specs))
        self._sessions: dict[str, ClientSession] = {}
        self._stack = AsyncExitStack()
        self._closed = False
        self._statuses = {
            name: MCPServerStatus(connected=False)
            for name in self.server_specs
        }
        self._child_env = self._build_child_environment()
        self._secrets = _secret_values(self._child_env)

    def _build_child_environment(self) -> dict[str, str]:
        env: dict[str, str] = {}
        dotenv_path = self.project_root / ".env"
        if dotenv_path.is_file():
            env.update(
                {
                    key: value
                    for key, value in dotenv_values(dotenv_path).items()
                    if key is not None and value is not None
                }
            )
        env.update(os.environ)
        env.update(self._environment_overrides)
        current_pythonpath = env.get("PYTHONPATH", "")
        root = str(self.project_root)
        paths = [root]
        if current_pythonpath:
            paths.extend(current_pythonpath.split(os.pathsep))
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
        return env

    def _server_parameters(self, spec: MCPServerSpec) -> StdioServerParameters:
        return StdioServerParameters(
            command=self.python_executable,
            args=["-m", spec.module],
            env=self._child_env.copy(),
            cwd=self.project_root,
        )

    async def connect_all(self) -> dict[str, MCPServerStatus]:
        """Connect to every configured server without failing the whole batch."""
        self._ensure_open()
        for name in self.server_specs:
            if name in self._sessions:
                self._statuses[name] = MCPServerStatus(connected=True)
                continue
            await self.connect_server(name)
        return self.connection_status

    async def connect_server(self, server_name: str) -> MCPServerStatus:
        """Connect to one server, returning a safe status if it fails."""
        self._ensure_open()
        if not isinstance(server_name, str) or not server_name.strip():
            raise TypeError("server_name must be a non-empty string")
        try:
            spec = self.server_specs[server_name]
        except KeyError as exc:
            raise UnknownServerError("MCP server is not configured") from exc
        if server_name in self._sessions:
            return MCPServerStatus(connected=True)

        server_stack = AsyncExitStack()
        try:
            stderr = _stderr_sink()
            server_stack.callback(stderr.close)
            streams = await asyncio.wait_for(
                server_stack.enter_async_context(
                    stdio_client(
                        self._server_parameters(spec),
                        errlog=stderr,
                    )
                ),
                timeout=self.connection_timeout,
            )
            session = ClientSession(*streams)
            await asyncio.wait_for(
                server_stack.enter_async_context(session),
                timeout=self.connection_timeout,
            )
            await asyncio.wait_for(
                session.initialize(),
                timeout=self.connection_timeout,
            )
            tools = await self._discover_tools(session)
            self.registry.register_tools(server_name, tools)
            self._sessions[server_name] = session
            self._stack.push_async_callback(server_stack.aclose)
            status = MCPServerStatus(connected=True)
            self._statuses[server_name] = status
            logger.info(
                "MCP server %s connected with %d tools",
                _safe_string(server_name, self._secrets),
                len(tools),
            )
            return status
        except asyncio.CancelledError:
            await server_stack.aclose()
            raise
        except Exception as exc:
            try:
                await server_stack.aclose()
            except Exception as close_error:
                logger.warning(
                    "MCP server %s cleanup failed (%s)",
                    _safe_string(server_name, self._secrets),
                    type(close_error).__name__,
                )
            status = MCPServerStatus(
                connected=False,
                error_type=type(exc).__name__,
            )
            self._statuses[server_name] = status
            logger.warning(
                "MCP server %s connection failed (%s)",
                _safe_string(server_name, self._secrets),
                type(exc).__name__,
            )
            return status

    async def _discover_tools(self, session: ClientSession) -> list[Any]:
        tools: list[Any] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(MAX_TOOL_LIST_PAGES):
            result = await asyncio.wait_for(
                session.list_tools(cursor=cursor),
                timeout=self.connection_timeout,
            )
            tools.extend(result.tools)
            cursor = result.nextCursor
            if cursor is None:
                return tools
            if cursor in seen_cursors:
                raise ValueError("MCP tool discovery returned a repeated cursor")
            seen_cursors.add(cursor)
        raise ValueError("MCP tool discovery exceeded the page limit")

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolCallResult:
        """Call a discovered tool and return a bounded, sanitized result."""
        self._ensure_open()
        if not isinstance(server_name, str) or not server_name.strip():
            raise TypeError("server_name must be a non-empty string")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise TypeError("tool_name must be a non-empty string")
        if server_name not in self.server_specs:
            raise UnknownServerError("MCP server is not configured")
        session = self._sessions.get(server_name)
        if session is None:
            raise MCPServerUnavailableError("Configured MCP server is not connected")
        registration = self.registry.get_tool(server_name, tool_name)
        if arguments is not None and not isinstance(arguments, dict):
            raise TypeError("tool arguments must be a dictionary")
        safe_arguments = copy.deepcopy(arguments or {})
        try:
            result = await asyncio.wait_for(
                session.call_tool(
                    registration.name,
                    safe_arguments,
                    read_timeout_seconds=timedelta(seconds=self.tool_timeout),
                ),
                timeout=self.tool_timeout,
            )
        except asyncio.TimeoutError as exc:
            logger.warning(
                "MCP tool %s.%s timed out",
                _safe_string(server_name, self._secrets),
                _safe_string(tool_name, self._secrets),
            )
            raise MCPToolTimeoutError(
                "MCP tool call timed out"
            ) from exc
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "MCP tool %s.%s failed (%s)",
                _safe_string(server_name, self._secrets),
                _safe_string(tool_name, self._secrets),
                type(exc).__name__,
            )
            raise MCPToolExecutionError(
                f"MCP tool execution failed ({type(exc).__name__})"
            ) from exc

        if not hasattr(result, "content") or not isinstance(result.content, list):
            raise MCPToolExecutionError("MCP tool returned a malformed result")
        if getattr(result, "isError", False):
            raise MCPToolExecutionError(
                "MCP tool returned an error"
            )
        try:
            content = [
                _sanitize_result(
                    self._content_block_to_dict(block),
                    self._secrets,
                )
                for block in result.content
            ]
            structured = getattr(result, "structuredContent", None)
            if structured is not None and not isinstance(structured, dict):
                raise TypeError("structured tool content must be an object")
            safe_structured = (
                _sanitize_result(structured, self._secrets)
                if structured is not None
                else None
            )
            encoded = json.dumps(
                {"content": content, "structured_content": safe_structured},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            if len(encoded) > MAX_TOOL_RESPONSE_BYTES:
                raise ValueError("MCP tool response exceeded the size limit")
        except (TypeError, ValueError) as exc:
            raise MCPToolExecutionError(
                "MCP tool returned an invalid result"
            ) from exc

        return MCPToolCallResult(
            server_name=server_name,
            tool_name=tool_name,
            content=content,
            structured_content=safe_structured,
        )

    @staticmethod
    def _content_block_to_dict(block: Any) -> Any:
        if hasattr(block, "model_dump"):
            return block.model_dump(
                mode="json",
                by_alias=True,
                exclude_none=True,
            )
        if isinstance(block, dict):
            return block
        return {
            "type": getattr(block, "type", type(block).__name__),
            "text": getattr(block, "text", ""),
        }

    @property
    def connection_status(self) -> dict[str, MCPServerStatus]:
        """Return an immutable-style copy of the last connection results."""
        return dict(self._statuses)

    @property
    def connected_servers(self) -> tuple[str, ...]:
        """Return connected server names in configured order."""
        return tuple(
            name for name in self.server_specs if name in self._sessions
        )

    def list_available_tools(
        self,
        server_name: str | None = None,
    ) -> list[ToolRegistration]:
        """List discovered tool metadata for all servers or one server."""
        self._ensure_open()
        return self.registry.list_tools(server_name)

    async def close(self) -> None:
        """Close all sessions and subprocess transports; safe to call repeatedly."""
        if self._closed:
            return
        self._closed = True
        try:
            await self._stack.aclose()
        finally:
            self._sessions.clear()
            self.registry.clear()
            self._statuses = {
                name: MCPServerStatus(connected=False)
                for name in self.server_specs
            }

    async def __aenter__(self) -> MCPClientManager:
        await self.connect_all()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise MCPManagerClosedError("MCP client manager is closed")
