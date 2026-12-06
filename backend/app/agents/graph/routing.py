from typing import Literal

from app.agents.graph.state import AgentState


DecisionRoute = Literal[
    "execute_tools",
    "final_answer",
    "end",
]

ExecutionRoute = Literal[
    "decision",
    "final_answer",
    "end",
]


def route_after_decision(
    state: AgentState,
) -> DecisionRoute:
    """Determine the next node after LLM tool selection."""

    if state["status"] != "running":
        return "end"

    if state["pending_tool_calls"]:
        return "execute_tools"

    return "final_answer"


def route_after_tool_execution(
    state: AgentState,
) -> ExecutionRoute:
    """Determine whether to continue or finalize execution."""

    if state["status"] != "running":
        return "end"

    if state["iterations"] >= state["max_iterations"]:
        return "final_answer"

    if len(state["tool_results"]) >= state["max_tool_calls"]:
        return "final_answer"

    return "decision"