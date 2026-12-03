from typing import Literal

from pydantic import BaseModel, Field

from app.tools.schemas import ToolResult


class AgentRequest(BaseModel):
    prompt: str = Field(
        min_length=1,
        max_length=2000,
    )


class AgentFinalAnswer(BaseModel):
    answer: str = Field(min_length=1)

    model_config = {"extra": "forbid"}


class AgentResponse(BaseModel):
    status: Literal[
        "completed",
        "limit_reached",
        "failed",
    ]

    answer: str

    tool_results: list[ToolResult] = Field(
        default_factory=list
    )

    iterations: int = Field(default=0, ge=0)

    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)

    duration_seconds: float = Field(
        default=0.0,
        ge=0.0,
    )