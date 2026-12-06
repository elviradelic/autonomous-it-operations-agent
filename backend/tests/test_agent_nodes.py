import asyncio
from unittest.mock import AsyncMock

import pytest

from app.agents.graph.nodes import AgentNodes
from app.agents.graph.state import create_initial_state
from app.agents.schemas import AgentRequest
from app.llm.exceptions import (
    LLMConnectionError,
    LLMIncompleteResponseError,
)
from app.llm.ollama_provider import OllamaProvider
from app.llm.schemas import (
    LLMResponse,
    LLMToolCall,
)
from app.tools.factory import create_tool_executor
from app.tools.schemas import ToolResult


def make_response(
    content="",
    tool_calls=None,
):
    return LLMResponse(
        model="qwen3:4b",
        provider="ollama",
        content=content,
        completed=True,
        finish_reason="stop",
        tool_calls=tool_calls or [],
        input_tokens=100,
        output_tokens=50,
    )


@pytest.fixture
def state():
    return create_initial_state(
        AgentRequest(
            prompt="Identify the operating system."
        )
    )


@pytest.fixture
def provider():
    return OllamaProvider()


@pytest.fixture
def nodes(provider):
    return AgentNodes(
        provider=provider,
        executor=create_tool_executor(),
    )


def test_decision_node_selects_tool(
    monkeypatch,
    provider,
    nodes,
    state,
):
    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                tool_calls=[
                    LLMToolCall(
                        name="get_system_info"
                    )
                ]
            )
        ),
    )

    updates = asyncio.run(
        nodes.decision_node(state)
    )

    assert updates["iterations"] == 1

    assert (
        updates["pending_tool_calls"][0].name
        == "get_system_info"
    )

    assert updates["total_input_tokens"] == 100
    assert updates["total_output_tokens"] == 50

    assert state["iterations"] == 0
    assert state["pending_tool_calls"] == []


def test_decision_node_without_tools(
    monkeypatch,
    provider,
    nodes,
    state,
):
    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                content="No additional tools required."
            )
        ),
    )

    updates = asyncio.run(
        nodes.decision_node(state)
    )

    assert updates["pending_tool_calls"] == []
    assert updates["iterations"] == 1


def test_decision_node_retry(
    monkeypatch,
    provider,
    nodes,
    state,
):
    mock_generate = AsyncMock(
        side_effect=[
            LLMIncompleteResponseError(
                "Incomplete response."
            ),
            make_response(
                tool_calls=[
                    LLMToolCall(
                        name="get_system_info"
                    )
                ]
            ),
        ]
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    updates = asyncio.run(
        nodes.decision_node(state)
    )

    assert mock_generate.await_count == 2
    assert len(updates["pending_tool_calls"]) == 1

    requests = [
        call.args[0]
        for call in mock_generate.await_args_list
    ]

    assert requests[0].max_tokens == 512
    assert requests[1].max_tokens == 1024


def test_decision_node_provider_failure(
    monkeypatch,
    provider,
    nodes,
    state,
):
    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            side_effect=LLMConnectionError(
                "Provider unavailable."
            )
        ),
    )

    updates = asyncio.run(
        nodes.decision_node(state)
    )

    assert updates["status"] == "failed"
    assert updates["error"] is not None


def test_decision_node_iteration_limit(
    nodes,
    state,
):
    state["iterations"] = state["max_iterations"]

    updates = asyncio.run(
        nodes.decision_node(state)
    )

    assert updates["status"] == "limit_reached"


def test_decision_node_tool_call_limit(
    monkeypatch,
    provider,
    nodes,
    state,
):
    state["max_tool_calls"] = 1

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                tool_calls=[
                    LLMToolCall(
                        name="get_system_info"
                    ),
                    LLMToolCall(
                        name="get_current_time"
                    ),
                ]
            )
        ),
    )

    updates = asyncio.run(
        nodes.decision_node(state)
    )

    assert updates["status"] == "limit_reached"
    assert updates["pending_tool_calls"] == []


def test_tool_execution_node(
    nodes,
    state,
):
    state["pending_tool_calls"] = [
        LLMToolCall(
            name="get_system_info"
        )
    ]

    updates = asyncio.run(
        nodes.tool_execution_node(state)
    )

    assert len(updates["tool_results"]) == 1
    assert updates["tool_results"][0].success is True

    assert updates["pending_tool_calls"] == []
    assert updates["messages"][-1].role == "tool"

    assert state["tool_results"] == []


def test_tool_execution_rejects_unknown_tool(
    nodes,
    state,
):
    state["pending_tool_calls"] = [
        LLMToolCall(
            name="unknown_tool"
        )
    ]

    updates = asyncio.run(
        nodes.tool_execution_node(state)
    )

    assert updates["tool_results"][0].success is False


def test_tool_execution_respects_limit(
    nodes,
    state,
):
    state["max_tool_calls"] = 1

    state["pending_tool_calls"] = [
        LLMToolCall(name="get_system_info"),
        LLMToolCall(name="get_current_time"),
    ]

    updates = asyncio.run(
        nodes.tool_execution_node(state)
    )

    assert updates["status"] == "limit_reached"
    assert state["tool_results"] == []


def test_final_answer_node(
    monkeypatch,
    provider,
    nodes,
    state,
):
    state["tool_results"] = [
        ToolResult(
            tool_name="get_system_info",
            success=True,
            output={
                "operating_system": "Windows"
            },
        )
    ]

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                content=(
                    '{"answer": "The system runs Windows."}'
                )
            )
        ),
    )

    updates = asyncio.run(
        nodes.final_answer_node(state)
    )

    assert updates["status"] == "completed"

    assert (
        updates["answer"]
        == "The system runs Windows."
    )


def test_final_answer_without_evidence(
    nodes,
    state,
):
    updates = asyncio.run(
        nodes.final_answer_node(state)
    )

    assert updates["status"] == "failed"


def test_final_answer_invalid_json(
    monkeypatch,
    provider,
    nodes,
    state,
):
    state["tool_results"] = [
        ToolResult(
            tool_name="get_system_info",
            success=True,
            output={
                "operating_system": "Windows"
            },
        )
    ]

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                content='{"invalid": "response"}'
            )
        ),
    )

    updates = asyncio.run(
        nodes.final_answer_node(state)
    )

    assert updates["status"] == "failed"
    assert updates["error"] is not None