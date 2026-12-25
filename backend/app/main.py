
"""FastAPI application and MCP client lifecycle management."""

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.mcp.host.client import MCPClientManager
from backend.app.mcp.host.exceptions import (
    MCPManagerClosedError,
    MCPServerUnavailableError,
    MCPToolExecutionError,
    MCPToolTimeoutError,
    UnknownServerError,
    UnknownToolError,
)

logger = logging.getLogger(__name__)


class MCPToolExecutionRequest(BaseModel):
    """Request model for executing an MCP tool."""

    server_name: str = Field(min_length=1, max_length=100)
    tool_name: str = Field(min_length=1, max_length=200)
    arguments: dict[str, Any] = Field(default_factory=dict)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage MCP server connections during application lifespan."""

    manager = MCPClientManager()
    app.state.mcp_manager = manager

    try:
        statuses = await manager.connect_all()

        connected = sum(
            status.connected for status in statuses.values()
        )

        logger.info(
            "MCP startup completed: %d/%d servers connected",
            connected,
            len(statuses),
        )

        yield

    finally:
        await manager.close()
        logger.info("MCP client manager shut down successfully")


app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    description="AI-powered IT Incident Investigation Platform",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    return {
        "message": "Agentic RAG IT Incident Investigator API",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "environment": settings.APP_ENV,
    }


@app.get("/mcp/status")
async def mcp_status():
    """Return safe connection information for configured MCP servers."""

    manager: MCPClientManager = app.state.mcp_manager
    statuses = manager.connection_status

    return {
        "connected_servers": list(manager.connected_servers),
        "total_servers": len(statuses),
        "connected_count": len(manager.connected_servers),
        "servers": {
            name: {
                "connected": status.connected,
                "error_type": status.error_type,
            }
            for name, status in statuses.items()
        },
    }


@app.get("/mcp/tools")
async def mcp_tools():
    """Return discovered MCP tool metadata."""

    manager: MCPClientManager = app.state.mcp_manager
    tools = manager.list_available_tools()

    return {
        "total_tools": len(tools),
        "tools": [tool.as_dict() for tool in tools],
    }


@app.post("/mcp/execute")
async def execute_mcp_tool(request: MCPToolExecutionRequest):
    """Execute a discovered MCP tool through the centralized manager."""

    manager: MCPClientManager = app.state.mcp_manager

    try:
        result = await manager.call_tool(
            server_name=request.server_name,
            tool_name=request.tool_name,
            arguments=request.arguments,
        )

        return {
            "status": "success",
            "server_name": result.server_name,
            "tool_name": result.tool_name,
            "content": result.content,
            "structured_content": result.structured_content,
        }

    except (UnknownServerError, UnknownToolError) as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except (
        MCPServerUnavailableError,
        MCPManagerClosedError,
    ) as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except MCPToolTimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail=str(exc),
        ) from exc

    except MCPToolExecutionError as exc:
        raise HTTPException(
            status_code=502,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected MCP API execution error")

        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        ) from exc
