from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ToolPermission(str, Enum):
    READ_ONLY = "read_only"
    WRITE = "write"


class ToolDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_]*$",
    )

    description: str = Field(min_length=1)
    parameters: dict[str, Any]

    permission: ToolPermission = ToolPermission.READ_ONLY

    def to_function_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-z][a-z0-9_]*$",
    )

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )


class ToolResult(BaseModel):
    tool_name: str
    success: bool

    output: dict[str, Any] | None = None
    error: str | None = None

    duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )