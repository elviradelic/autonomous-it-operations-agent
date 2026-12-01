from typing import Literal

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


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


class LLMResponse(BaseModel):
    model: str
    provider: str
    content: str

    completed: bool
    finish_reason: str | None = None

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)

    latency_seconds: float = Field(default=0.0, ge=0)
    tokens_per_second: float = Field(default=0.0, ge=0)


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
    )

    requires_approval: bool

    model_config = {"extra": "forbid"}