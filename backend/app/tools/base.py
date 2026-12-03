from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from app.tools.schemas import (
    ToolDefinition,
    ToolPermission,
)


class BaseTool(ABC):

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique tool name."""
        raise NotImplementedError

    @property
    @abstractmethod
    def description(self) -> str:
        """Return the tool description."""
        raise NotImplementedError

    @property
    @abstractmethod
    def input_schema(self) -> type[BaseModel]:
        """Return the argument validation schema."""
        raise NotImplementedError

    @property
    def permission(self) -> ToolPermission:
        """Return the required tool permission."""
        return ToolPermission.READ_ONLY

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            parameters=self.input_schema.model_json_schema(),
            permission=self.permission,
        )

    @abstractmethod
    async def execute(
        self,
        arguments: BaseModel,
    ) -> dict[str, Any]:
        """Execute the tool with validated arguments."""
        raise NotImplementedError