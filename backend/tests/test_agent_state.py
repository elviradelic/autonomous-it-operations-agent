import pytest

from app.agents.graph.state import create_initial_state
from app.agents.schemas import AgentRequest


@pytest.fixture
def agent_request():
    return AgentRequest(
        prompt="Investigate system health."
    )


def test_initial_state(agent_request):
    state = create_initial_state(agent_request)

    assert state["prompt"] == agent_request.prompt
    assert state["status"] == "running"
    assert state["iterations"] == 0
    assert state["pending_tool_calls"] == []
    assert state["tool_results"] == []
    assert state["total_input_tokens"] == 0
    assert state["total_output_tokens"] == 0
    assert state["answer"] == ""
    assert state["error"] is None


def test_initial_messages(agent_request):
    state = create_initial_state(agent_request)

    assert len(state["messages"]) == 2
    assert state["messages"][0].role == "system"
    assert state["messages"][1].role == "user"

    assert (
        state["messages"][1].content
        == agent_request.prompt
    )


def test_custom_execution_limits(agent_request):
    state = create_initial_state(
        agent_request,
        max_iterations=5,
        max_tool_calls=8,
    )

    assert state["max_iterations"] == 5
    assert state["max_tool_calls"] == 8


@pytest.mark.parametrize(
    "iterations, tool_calls",
    [
        (0, 4),
        (-1, 4),
        (3, 0),
        (3, -1),
    ],
)
def test_invalid_execution_limits(
    agent_request,
    iterations,
    tool_calls,
):
    with pytest.raises(ValueError):
        create_initial_state(
            agent_request,
            max_iterations=iterations,
            max_tool_calls=tool_calls,
        )


def test_state_isolation(agent_request):
    first = create_initial_state(agent_request)
    second = create_initial_state(agent_request)

    first["messages"].clear()
    first["iterations"] = 5

    assert len(second["messages"]) == 2
    assert second["iterations"] == 0

    assert (
        first["tool_results"]
        is not second["tool_results"]
    )

    assert (
        first["pending_tool_calls"]
        is not second["pending_tool_calls"]
    )