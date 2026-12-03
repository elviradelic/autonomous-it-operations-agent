from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.system import (
    CurrentTimeTool,
    SystemInfoTool,
)


DEFAULT_ALLOWED_TOOLS = frozenset({
    "get_system_info",
    "get_current_time",
})


def create_tool_registry() -> ToolRegistry:
    """Create the default registry of agent tools."""

    registry = ToolRegistry()

    registry.register(SystemInfoTool())
    registry.register(CurrentTimeTool())

    return registry


def create_tool_executor(
    registry: ToolRegistry | None = None,
) -> ToolExecutor:
    """Create an executor with explicit tool permissions."""

    if registry is None:
        registry = create_tool_registry()

    return ToolExecutor(
        registry=registry,
        timeout_seconds=10.0,
        allowed_tools=set(DEFAULT_ALLOWED_TOOLS),
    )