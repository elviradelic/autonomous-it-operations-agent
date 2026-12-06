import asyncio
from unittest.mock import AsyncMock

import pytest
from langgraph.errors import GraphRecursionError

from app.agents.graph.agent import LangGraphAgent
from app.agents.schemas import AgentRequest
from app.llm.ollama_provider import OllamaProvider
from app.llm.schemas import LLMResponse, LLMToolCall
from app.tools.factory import create_tool_executor


@pytest.fixture
def provider():
    return OllamaProvider()


@pytest.fixture
def executor():
    return create_tool_executor()


@pytest.fixture
def agent_request():
    return AgentRequest(
        prompt="Identify the operating system."
    )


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


def test_agent_initialization(provider, executor):
    agent = LangGraphAgent(provider, executor)

    assert agent.max_iterations == 3
    assert agent.max_tool_calls == 4
    assert agent.timeout_seconds == 300.0
    assert agent.recursion_limit == 10
    assert agent.graph is not None


def test_custom_agent_limits(provider, executor):
    agent = LangGraphAgent(
        provider,
        executor,
        max_iterations=5,
        max_tool_calls=8,
        timeout_seconds=120,
    )

    assert agent.max_iterations == 5
    assert agent.max_tool_calls == 8
    assert agent.timeout_seconds == 120
    assert agent.recursion_limit == 14


@pytest.mark.parametrize(
    "iterations, tool_calls, timeout",
    [
        (0, 4, 300),
        (-1, 4, 300),
        (3, 0, 300),
        (3, -1, 300),
        (3, 4, 0),
        (3, 4, -1),
        (3, 4, float("inf")),
        (3, 4, float("nan")),
    ],
)
def test_invalid_agent_limits(
    provider,
    executor,
    iterations,
    tool_calls,
    timeout,
):
    with pytest.raises(ValueError):
        LangGraphAgent(
            provider,
            executor,
            max_iterations=iterations,
            max_tool_calls=tool_calls,
            timeout_seconds=timeout,
        )


def test_graph_definition(provider, executor):
    agent = LangGraphAgent(provider, executor)

    definition = agent.get_graph_definition()

    assert "decision" in definition
    assert "execute_tools" in definition
    assert "final_answer" in definition


def test_successful_agent_execution(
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
                content=(
                    '{"answer": '
                    '"System information collected."}'
                )
            ),
        ]
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    agent = LangGraphAgent(
        provider,
        executor,
        max_iterations=1,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "completed"
    assert result.iterations == 1
    assert len(result.tool_results) == 1
    assert result.tool_results[0].success is True

    assert result.total_input_tokens == 200
    assert result.total_output_tokens == 100

    assert result.duration_seconds >= 0
    assert mock_generate.await_count == 2


def test_global_timeout(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    async def slow_generate(request):
        await asyncio.sleep(2)

        return make_response(
            content="Delayed response."
        )

    monkeypatch.setattr(
        provider,
        "generate",
        slow_generate,
    )

    agent = LangGraphAgent(
        provider,
        executor,
        timeout_seconds=0.05,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "failed"
    assert "global timeout" in result.answer


def test_recursion_limit_handling(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    agent = LangGraphAgent(provider, executor)

    monkeypatch.setattr(
        agent.graph,
        "ainvoke",
        AsyncMock(
            side_effect=GraphRecursionError(
                "Recursion limit reached."
            )
        ),
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "limit_reached"

    assert (
        "Maximum graph execution"
        in result.answer
    )


def test_unexpected_graph_failure(
    monkeypatch,
    provider,
    executor,
    agent_request,
):
    agent = LangGraphAgent(provider, executor)

    monkeypatch.setattr(
        agent.graph,
        "ainvoke",
        AsyncMock(
            side_effect=RuntimeError(
                "Unexpected internal error."
            )
        ),
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "failed"
    assert result.answer == "Agent execution failed."