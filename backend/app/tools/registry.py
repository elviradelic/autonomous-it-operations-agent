from typing import Any

from app.tools.base import BaseTool
from app.tools.exceptions import (
    DuplicateToolError,
    ToolNotFoundError,
)
from app.tools.schemas import (
    ToolDefinition,
    ToolPermission,
)


class ToolRegistry:
    """Central registry of available agent tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a validated tool."""

        definition = tool.get_definition()

        if definition.name in self._tools:
            raise DuplicateToolError(
                f"Tool '{definition.name}' is already registered."
            )

        self._tools[definition.name] = tool

    def get(self, name: str) -> BaseTool:
        """Retrieve a registered tool by name."""

        if name not in self._tools:
            raise ToolNotFoundError(
                f"Tool '{name}' is not registered."
            )

        return self._tools[name]

    def contains(self, name: str) -> bool:
        """Check whether a tool is registered."""
        return name in self._tools

    def list_tools(self) -> list[ToolDefinition]:
        """Return registered tool definitions."""

        return [
            tool.get_definition()
            for tool in self._tools.values()
        ]

    def get_function_schemas(
        self,
        allowed_permissions: frozenset[ToolPermission] = frozenset(
            {ToolPermission.READ_ONLY}
        ),
    ) -> list[dict[str, Any]]:
        """Return function schemas for permitted tools."""

        return [
            definition.to_function_schema()
            for definition in self.list_tools()
            if definition.permission in allowed_permissions
        ]

    def __len__(self) -> int:
        return len(self._tools)