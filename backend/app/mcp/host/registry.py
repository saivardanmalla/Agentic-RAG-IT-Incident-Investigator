"""Server-scoped registry for tools discovered through MCP sessions."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Any

from backend.app.mcp.host.exceptions import (
    DuplicateToolRegistrationError,
    UnknownServerError,
    UnknownToolError,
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
_SCHEMA_SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(password|passwd|secret|api[\s_-]?key|access[\s_-]?token|
       refresh[\s_-]?token|token|credential|authorization|private[\s_-]?key)\b
    \s*(?::|=|\bis\b)\s*
    ("[^"]*"|'[^']*'|Bearer\s+[^\s,;]+|[^\s,;]+)
    """
)
_SENSITIVE_PROPERTY = re.compile(
    r"(?:password|passwd|secret|api[_-]?key|credential|authorization|"
    r"private[_-]?key|(?:api|access|refresh|auth|bearer|session|client|"
    r"oauth|id|user)[_-]?token|(?:^|[_-])token$)",
    re.IGNORECASE,
)
_SAMPLE_KEY = frozenset({"default", "example", "examples"})
_REDACTED = "[REDACTED]"


def sanitize_metadata(value: Any, key: str = "") -> Any:
    """Return a copied metadata value with obvious credentials redacted."""
    if key and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {
            str(child_key): sanitize_metadata(child_value, str(child_key))
            for child_key, child_value in value.items()
        }
    if isinstance(value, list):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, str):
        if _BEARER_TOKEN.search(value) or _SECRET_ASSIGNMENT.search(value):
            return "[REDACTED]"
    return copy.deepcopy(value)


def _sanitize_schema_text(value: str) -> str:
    if (
        _BEARER_TOKEN.search(value)
        or _SCHEMA_SECRET_ASSIGNMENT.search(value)
    ):
        return _REDACTED
    return value


def _sanitize_schema_sample(value: Any, sensitive_context: bool = False) -> Any:
    if isinstance(value, dict):
        return {
            key: _sanitize_schema_sample(
                item,
                sensitive_context
                or bool(_SENSITIVE_PROPERTY.search(str(key))),
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _sanitize_schema_sample(item, sensitive_context)
            for item in value
        ]
    if isinstance(value, str):
        if sensitive_context:
            return _REDACTED
        return _sanitize_schema_text(value)
    return copy.deepcopy(value)


def sanitize_input_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Copy a JSON Schema while redacting sensitive samples and descriptions."""

    def sanitize_node(value: Any, sensitive_context: bool = False) -> Any:
        if isinstance(value, dict):
            sanitized: dict[Any, Any] = {}
            for key, item in value.items():
                if key == "properties" and isinstance(item, dict):
                    sanitized[key] = {
                        property_name: sanitize_node(
                            property_schema,
                            sensitive_context
                            or bool(
                                _SENSITIVE_PROPERTY.search(str(property_name))
                            ),
                        )
                        for property_name, property_schema in item.items()
                    }
                elif key in _SAMPLE_KEY:
                    sanitized[key] = _sanitize_schema_sample(
                        item, sensitive_context
                    )
                elif key == "description" and isinstance(item, str):
                    sanitized[key] = _sanitize_schema_text(item)
                else:
                    sanitized[key] = sanitize_node(item, sensitive_context)
            return sanitized
        if isinstance(value, list):
            return [sanitize_node(item, sensitive_context) for item in value]
        return copy.deepcopy(value)

    return sanitize_node(schema)


@dataclass(frozen=True)
class ToolRegistration:
    """A discovered MCP tool and its server-scoped metadata."""

    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        """Return a detached, JSON-compatible representation."""
        return {
            "server_name": self.server_name,
            "name": self.name,
            "description": sanitize_metadata(self.description),
            "input_schema": sanitize_input_schema(self.input_schema),
        }


class ToolRegistry:
    """Store MCP tools by (server name, tool name) with duplicate protection."""

    def __init__(self, server_names: set[str] | None = None) -> None:
        self._server_names = set(server_names or ())
        self._tools: dict[tuple[str, str], ToolRegistration] = {}

    def set_servers(self, server_names: set[str]) -> None:
        """Set the valid server namespace while retaining registered tools."""
        self._server_names = set(server_names)

    def register_tools(self, server_name: str, tools: list[Any]) -> None:
        """Atomically register a server's discovered tools."""
        if not isinstance(server_name, str) or not server_name.strip():
            raise TypeError("server_name must be a non-empty string")
        if server_name not in self._server_names:
            raise UnknownServerError("MCP server is not configured")
        pending: list[ToolRegistration] = []
        seen: set[tuple[str, str]] = set()
        for tool in tools:
            name = getattr(tool, "name", None)
            if not isinstance(name, str) or not name.strip():
                raise ValueError("discovered MCP tools must have a non-empty name")
            key = (server_name, name)
            if key in self._tools or key in seen:
                raise DuplicateToolRegistrationError(
                    "MCP tool is already registered for this server"
                )
            description = getattr(tool, "description", None)
            input_schema = getattr(tool, "inputSchema", None)
            if not isinstance(input_schema, dict):
                raise ValueError("MCP tool has an invalid input schema")
            if description is not None and not isinstance(description, str):
                raise ValueError("MCP tool has an invalid description")
            pending.append(
                ToolRegistration(
                    server_name=server_name,
                    name=name,
                    description=sanitize_metadata(description or ""),
                    input_schema=sanitize_input_schema(input_schema),
                )
            )
            seen.add(key)
        for registration in pending:
            self._tools[(server_name, registration.name)] = registration

    def get_tool(self, server_name: str, tool_name: str) -> ToolRegistration:
        """Get a registered tool or raise a typed lookup error."""
        if not isinstance(server_name, str) or not server_name.strip():
            raise TypeError("server_name must be a non-empty string")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise TypeError("tool_name must be a non-empty string")
        if server_name not in self._server_names:
            raise UnknownServerError("MCP server is not configured")
        try:
            registration = self._tools[(server_name, tool_name)]
        except KeyError as exc:
            raise UnknownToolError(
                "MCP tool is not registered for this server"
            ) from exc
        return ToolRegistration(
            server_name=registration.server_name,
            name=registration.name,
            description=registration.description,
            input_schema=copy.deepcopy(registration.input_schema),
        )

    def list_tools(self, server_name: str | None = None) -> list[ToolRegistration]:
        """List discovered tools in deterministic server/name order."""
        if server_name is not None and (
            not isinstance(server_name, str) or not server_name.strip()
        ):
            raise TypeError("server_name must be a non-empty string")
        if server_name is not None and server_name not in self._server_names:
            raise UnknownServerError("MCP server is not configured")
        registrations = [
            registration
            for (registered_server, _), registration in self._tools.items()
            if server_name is None or registered_server == server_name
        ]
        return [
            ToolRegistration(
                server_name=item.server_name,
                name=item.name,
                description=item.description,
                input_schema=copy.deepcopy(item.input_schema),
            )
            for item in sorted(
                registrations,
                key=lambda registration: (
                    registration.server_name,
                    registration.name,
                ),
            )
        ]

    def clear(self) -> None:
        """Remove all registered tools."""
        self._tools.clear()
