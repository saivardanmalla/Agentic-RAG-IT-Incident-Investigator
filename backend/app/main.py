
"""FastAPI application and MCP client lifecycle management."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.core.config import settings
from backend.app.mcp.host.client import MCPClientManager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage MCP server connections during application lifespan."""
    manager = MCPClientManager()
    app.state.mcp_manager = manager

    try:
        statuses = await manager.connect_all()

        connected = sum(status.connected for status in statuses.values())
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
