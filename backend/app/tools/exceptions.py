class ToolError(Exception):
    """Base exception for tool-related failures."""


class ToolNotFoundError(ToolError):
    """Raised when a requested tool is not registered."""


class DuplicateToolError(ToolError):
    """Raised when a tool name is already registered."""


class ToolPermissionError(ToolError):
    """Raised when a tool operation is not permitted."""


class ToolValidationError(ToolError):
    """Raised when tool arguments fail validation."""


class ToolExecutionError(ToolError):
    """Raised when tool execution fails."""


class ToolTimeoutError(ToolExecutionError):
    """Raised when tool execution exceeds its timeout."""