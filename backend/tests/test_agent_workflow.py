import asyncio
from unittest.mock import AsyncMock

import pytest

from app.agents.graph.state import create_initial_state
from app.agents.graph.workflow import build_agent_graph
from app.agents.schemas import AgentRequest
from app.llm.exceptions import LLMConnectionError
from app.llm.ollama_provider import OllamaProvider
from app.llm.schemas import LLMResponse, LLMToolCall
from app.tools.factory import create_tool_executor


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
def provider():
    return OllamaProvider()


@pytest.fixture
def executor():
    return create_tool_executor()


@pytest.fixture
def agent_request():
    return AgentRequest(
        prompt="Investigate system information."
    )


def test_graph_compilation(provider, executor):
    graph = build_agent_graph(
        provider=provider,
        executor=executor,
    )

    graph_nodes = graph.get_graph().nodes

    assert "decision" in graph_nodes
    assert "execute_tools" in graph_nodes
    assert "final_answer" in graph_nodes


def test_graph_successful_execution(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    mock_generate = AsyncMock(
        side_effect=[
            make_response(
                tool_calls=[
                    LLMToolCall(
                        name="get_system_info"
                    )
                ]
            ),
            make_response(
                content='{"answer": "System information collected."}'
            ),
        ]
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    graph = build_agent_graph(provider, executor)

    state = create_initial_state(
        agent_request,
        max_iterations=1,
    )

    result = asyncio.run(
        graph.ainvoke(state)
    )

    assert result["status"] == "completed"
    assert result["iterations"] == 1
    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0].success is True

    assert (
        result["answer"]
        == "System information collected."
    )

    assert result["total_input_tokens"] == 200
    assert result["total_output_tokens"] == 100
    assert mock_generate.await_count == 2


def test_graph_multiple_iterations(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    mock_generate = AsyncMock(
        side_effect=[
            make_response(
                tool_calls=[
                    LLMToolCall(
                        name="get_system_info"
                    )
                ]
            ),
            make_response(
                tool_calls=[
                    LLMToolCall(
                        name="get_current_time"
                    )
                ]
            ),
            make_response(
                content='{"answer": "System information and time collected."}'
            ),
        ]
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    graph = build_agent_graph(provider, executor)

    state = create_initial_state(
        agent_request,
        max_iterations=2,
        max_tool_calls=4,
    )

    result = asyncio.run(
        graph.ainvoke(state)
    )

    assert result["status"] == "completed"
    assert result["iterations"] == 2

    assert len(result["tool_results"]) == 2

    assert all(
        tool.success
        for tool in result["tool_results"]
    )

    assert [
        tool.tool_name
        for tool in result["tool_results"]
    ] == [
        "get_system_info",
        "get_current_time",
    ]

    assert result["total_input_tokens"] == 300
    assert result["total_output_tokens"] == 150

    assert mock_generate.await_count == 3


def test_graph_no_tool_evidence(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    mock_generate = AsyncMock(
        return_value=make_response(
            content="No tools required."
        )
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    graph = build_agent_graph(provider, executor)

    result = asyncio.run(
        graph.ainvoke(
            create_initial_state(agent_request)
        )
    )

    assert result["status"] == "failed"
    assert result["tool_results"] == []
    assert result["error"] is not None
    assert mock_generate.await_count == 1


def test_graph_provider_failure(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    mock_generate = AsyncMock(
        side_effect=LLMConnectionError(
            "Provider unavailable."
        )
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    graph = build_agent_graph(provider, executor)

    result = asyncio.run(
        graph.ainvoke(
            create_initial_state(agent_request)
        )
    )

    assert result["status"] == "failed"
    assert result["iterations"] == 1
    assert result["tool_results"] == []
    assert mock_generate.await_count == 1


def test_graph_tool_budget_exceeded(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    mock_generate = AsyncMock(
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
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    graph = build_agent_graph(provider, executor)

    state = create_initial_state(
        agent_request,
        max_tool_calls=1,
    )

    result = asyncio.run(
        graph.ainvoke(state)
    )

    assert result["status"] == "limit_reached"
    assert result["tool_results"] == []
    assert result["pending_tool_calls"] == []
    assert mock_generate.await_count == 1


def test_graph_rejects_unknown_tool(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    mock_generate = AsyncMock(
        return_value=make_response(
            tool_calls=[
                LLMToolCall(
                    name="unknown_tool"
                )
            ]
        )
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    graph = build_agent_graph(provider, executor)

    state = create_initial_state(
        agent_request,
        max_iterations=1,
    )

    result = asyncio.run(
        graph.ainvoke(state)
    )

    assert result["status"] == "failed"
    assert len(result["tool_results"]) == 1
    assert result["tool_results"][0].success is False
    assert mock_generate.await_count == 1


def test_graph_final_answer_validation(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            side_effect=[
                make_response(
                    tool_calls=[
                        LLMToolCall(
                            name="get_system_info"
                        )
                    ]
                ),
                make_response(
                    content='{"invalid": "response"}'
                ),
            ]
        ),
    )

    graph = build_agent_graph(provider, executor)

    state = create_initial_state(
        agent_request,
        max_iterations=1,
    )

    result = asyncio.run(
        graph.ainvoke(state)
    )

    assert result["status"] == "failed"
    assert len(result["tool_results"]) == 1

    assert (
        result["error"]
        == "Invalid final answer structure."
    )