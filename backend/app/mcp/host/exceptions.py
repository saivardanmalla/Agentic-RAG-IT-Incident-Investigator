"""Safe exceptions for the centralized MCP client."""


class MCPClientError(RuntimeError):
    """Base error for MCP client and registry operations."""


class MCPManagerClosedError(MCPClientError):
    """Raised when an operation is attempted after manager shutdown."""


class UnknownServerError(MCPClientError):
    """Raised when a server name is not configured."""


class MCPServerUnavailableError(MCPClientError):
    """Raised when a configured server is not connected."""


class UnknownToolError(MCPClientError):
    """Raised when a tool is not registered for a server."""


class DuplicateToolRegistrationError(MCPClientError):
    """Raised when a server attempts to register a duplicate tool."""


class MCPToolExecutionError(MCPClientError):
    """Raised when a tool fails without exposing its raw error content."""


class MCPToolTimeoutError(MCPToolExecutionError):
    """Raised when a tool call exceeds its configured timeout."""
