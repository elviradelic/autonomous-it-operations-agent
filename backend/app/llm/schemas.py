from typing import Any, Literal

from pydantic import BaseModel, Field

from app.tools.schemas import ToolCall


class LLMToolCall(ToolCall):
    call_id: str | None = None


class LLMMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""

    tool_calls: list[LLMToolCall] = Field(
        default_factory=list
    )

    tool_name: str | None = None

    def model_post_init(self, __context: Any) -> None:
        if not self.content.strip() and not self.tool_calls:
            raise ValueError(
                "A message must contain content or tool calls."
            )


class LLMRequest(BaseModel):
    messages: list[LLMMessage] = Field(min_length=1)

    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    max_tokens: int = Field(
        default=512,
        ge=1,
        le=4096,
    )

    json_schema: dict | None = None

    tools: list[dict[str, Any]] = Field(
        default_factory=list
    )


class LLMResponse(BaseModel):
    model: str
    provider: str
    content: str

    completed: bool
    finish_reason: str | None = None

    tool_calls: list[LLMToolCall] = Field(
        default_factory=list
    )

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    latency_seconds: float = Field(default=0.0, ge=0)
    tokens_per_second: float = Field(default=0.0, ge=0)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class DiagnosticResponse(BaseModel):
    incident_summary: str = Field(min_length=1)

    severity: Literal[
        "low", "medium", "high", "critical"
    ]

    suspected_causes: list[str] = Field(
        min_length=1,
        max_length=3,
    )

    evidence: list[str] = Field(min_length=1)

    recommended_actions: list[str] = Field(
        min_length=1,
        max_length=3,
    )

    confidence: float = Field(
    ge=0.0,
    le=1.0,
    description=(
        "Confidence score expressed as a decimal "
        "between 0.0 and 1.0. "
        "For example, 95 percent confidence "
        "must be represented as 0.95, not 95."
    ),
    examples=[0.75, 0.85, 0.95],
    )

    requires_approval: bool

    model_config = {"extra": "forbid"}