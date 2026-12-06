from typing import Literal, TypedDict

from app.agents.schemas import AgentRequest
from app.llm.schemas import LLMMessage, LLMToolCall
from app.tools.schemas import ToolResult


AgentStatus = Literal[
    "running",
    "completed",
    "limit_reached",
    "failed",
]


class AgentState(TypedDict):
    """Shared state for the LangGraph agent workflow."""

    prompt: str
    messages: list[LLMMessage]

    pending_tool_calls: list[LLMToolCall]
    tool_results: list[ToolResult]

    iterations: int
    max_iterations: int
    max_tool_calls: int

    total_input_tokens: int
    total_output_tokens: int

    status: AgentStatus
    answer: str
    error: str | None


def create_initial_state(
    request: AgentRequest,
    max_iterations: int = 3,
    max_tool_calls: int = 4,
) -> AgentState:
    """Initialize isolated state for a new agent execution."""

    if max_iterations < 1:
        raise ValueError(
            "Maximum iterations must be positive."
        )

    if max_tool_calls < 1:
        raise ValueError(
            "Maximum tool calls must be positive."
        )

    return AgentState(
        prompt=request.prompt,
        messages=[
            LLMMessage(
                role="system",
                content=(
                    "You are an IT operations agent. "
                    "Use the available tools to retrieve "
                    "actual information. "
                    "Do not guess system information."
                ),
            ),
            LLMMessage(
                role="user",
                content=request.prompt,
            ),
        ],
        pending_tool_calls=[],
        tool_results=[],
        iterations=0,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
        total_input_tokens=0,
        total_output_tokens=0,
        status="running",
        answer="",
        error=None,
    )