from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from backend.app.mcp.host.registry import ToolRegistry


def _tool(schema: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        name="submit",
        description="Submit incident details",
        inputSchema=schema,
    )


def _schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "password": {
                "type": "string",
                "description": "Password is exposed-value",
                "default": "plain-password-value",
                "examples": ["another-password-value"],
            },
            "api_token": {
                "type": "string",
                "description": "Use Bearer abc.def.ghi",
                "default": "api-token-value",
                "examples": ["api-token-example"],
            },
            "token_count": {
                "type": "integer",
                "default": 3,
                "minimum": 1,
                "maximum": 10,
            },
            "profile": {
                "type": "object",
                "required": ["display_name", "client_secret"],
                "properties": {
                    "display_name": {
                        "type": "string",
                        "description": "Public display name",
                        "minLength": 1,
                    },
                    "client_secret": {
                        "type": "string",
                        "default": "nested-secret-value",
                    },
                },
                "examples": [
                    {
                        "display_name": "Example user",
                        "client_secret": "nested-example-secret",
                    }
                ],
            },
            "authorization_header": {
                "type": "string",
                "default": "Authorization: Bearer hidden-value",
            },
        },
        "required": ["password", "api_token", "token_count", "profile"],
        "additionalProperties": False,
    }


def test_registry_sanitizes_sensitive_samples_and_descriptions() -> None:
    registry = ToolRegistry({"logs"})
    registry.register_tools("logs", [_tool(_schema())])

    schema = registry.get_tool("logs", "submit").input_schema
    properties = schema["properties"]

    assert properties["password"]["default"] == "[REDACTED]"
    assert properties["password"]["examples"] == ["[REDACTED]"]
    assert properties["password"]["description"] == "[REDACTED]"
    assert properties["api_token"]["default"] == "[REDACTED]"
    assert properties["api_token"]["examples"] == ["[REDACTED]"]
    assert properties["api_token"]["description"] == "[REDACTED]"
    assert properties["profile"]["properties"]["client_secret"]["default"] == (
        "[REDACTED]"
    )
    assert properties["profile"]["examples"][0]["client_secret"] == (
        "[REDACTED]"
    )
    assert properties["authorization_header"]["default"] == "[REDACTED]"


def test_schema_structure_and_legitimate_credential_named_properties_survive() -> None:
    registry = ToolRegistry({"logs"})
    registry.register_tools("logs", [_tool(_schema())])

    schema = registry.get_tool("logs", "submit").input_schema
    properties = schema["properties"]

    assert schema["type"] == "object"
    assert list(properties) == [
        "password",
        "api_token",
        "token_count",
        "profile",
        "authorization_header",
    ]
    assert schema["required"] == [
        "password",
        "api_token",
        "token_count",
        "profile",
    ]
    assert properties["password"]["type"] == "string"
    assert properties["token_count"] == {
        "type": "integer",
        "default": 3,
        "minimum": 1,
        "maximum": 10,
    }
    assert properties["profile"]["required"] == [
        "display_name",
        "client_secret",
    ]
    assert (
        properties["profile"]["properties"]["display_name"]["minLength"]
        == 1
    )
    assert properties["profile"]["properties"]["display_name"]["description"] == (
        "Public display name"
    )
    assert schema["additionalProperties"] is False


def test_get_list_and_as_dict_return_safe_detached_metadata() -> None:
    registry = ToolRegistry({"logs"})
    registry.register_tools("logs", [_tool(_schema())])

    fetched = registry.get_tool("logs", "submit")
    as_dict = fetched.as_dict()
    listed = registry.list_tools()[0]
    as_dict["input_schema"]["properties"]["api_token"]["default"] = "mutated"
    listed.input_schema["properties"]["password"]["default"] = "mutated"
    fetched.input_schema["properties"]["profile"]["properties"][
        "client_secret"
    ]["default"] = "mutated"

    current = registry.get_tool("logs", "submit")
    assert current.input_schema["properties"]["api_token"]["default"] == (
        "[REDACTED]"
    )
    assert current.input_schema["properties"]["password"]["default"] == (
        "[REDACTED]"
    )
    assert current.input_schema["properties"]["profile"]["properties"][
        "client_secret"
    ]["default"] == "[REDACTED]"
