import pytest

from app.agents.graph.routing import (
    route_after_decision,
    route_after_tool_execution,
)
from app.agents.graph.state import create_initial_state
from app.agents.schemas import AgentRequest
from app.llm.schemas import LLMToolCall
from app.tools.schemas import ToolResult


@pytest.fixture
def state():
    return create_initial_state(
        AgentRequest(
            prompt="Investigate system health."
        )
    )


def test_decision_routes_to_tool_execution(state):
    state["pending_tool_calls"] = [
        LLMToolCall(
            name="get_system_info",
            arguments={},
        )
    ]

    assert (
        route_after_decision(state)
        == "execute_tools"
    )


def test_decision_routes_to_final_answer(state):
    assert (
        route_after_decision(state)
        == "final_answer"
    )


@pytest.mark.parametrize(
    "status",
    ["completed", "failed", "limit_reached"],
)
def test_decision_terminal_status(state, status):
    state["status"] = status

    state["pending_tool_calls"] = [
        LLMToolCall(name="get_system_info")
    ]

    assert route_after_decision(state) == "end"


def test_execution_routes_back_to_decision(state):
    state["iterations"] = 1

    state["tool_results"] = [
        ToolResult(
            tool_name="get_system_info",
            success=True,
            output={"operating_system": "Windows"},
        )
    ]

    assert (
        route_after_tool_execution(state)
        == "decision"
    )


def test_execution_iteration_limit(state):
    state["iterations"] = state["max_iterations"]

    assert (
        route_after_tool_execution(state)
        == "final_answer"
    )


def test_execution_tool_call_limit(state):
    state["max_tool_calls"] = 1

    state["tool_results"] = [
        ToolResult(
            tool_name="get_system_info",
            success=True,
            output={"operating_system": "Windows"},
        )
    ]

    assert (
        route_after_tool_execution(state)
        == "final_answer"
    )


def test_failed_tool_attempt_counts_toward_limit(state):
    state["max_tool_calls"] = 1

    state["tool_results"] = [
        ToolResult(
            tool_name="unknown_tool",
            success=False,
            error="Tool is not registered.",
        )
    ]

    assert (
        route_after_tool_execution(state)
        == "final_answer"
    )


@pytest.mark.parametrize(
    "status",
    ["completed", "failed", "limit_reached"],
)
def test_execution_terminal_status(state, status):
    state["status"] = status

    assert (
        route_after_tool_execution(state)
        == "end"
    )


def test_routing_does_not_mutate_state(state):
    original_state = {
        **state,
        "messages": list(state["messages"]),
        "pending_tool_calls": list(
            state["pending_tool_calls"]
        ),
        "tool_results": list(state["tool_results"]),
    }

    route_after_decision(state)
    route_after_tool_execution(state)

    assert state == original_state