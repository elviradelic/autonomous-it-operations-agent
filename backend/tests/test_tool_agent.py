import asyncio
from unittest.mock import AsyncMock

import pytest

from app.agents.schemas import AgentRequest
from app.agents.tool_agent import ToolAgent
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
def agent_request():
    return AgentRequest(
        prompt="Identify the operating system."
    )


@pytest.fixture
def tool_call_response():
    return make_response(
        tool_calls=[
            LLMToolCall(
                name="get_system_info",
                arguments={},
            )
        ]
    )


@pytest.fixture
def final_response():
    return make_response(
        content='{"answer": "System information collected."}'
    )


def test_successful_agent_execution(
    monkeypatch,
    agent_request,
    tool_call_response,
    final_response,
):
    provider = OllamaProvider()

    mock_generate = AsyncMock(
        side_effect=[
            tool_call_response,
            final_response,
        ]
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
        max_iterations=1,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "completed"
    assert len(result.tool_results) == 1
    assert result.tool_results[0].success is True
    assert result.iterations == 1
    assert result.total_input_tokens == 200
    assert result.total_output_tokens == 100

    assert mock_generate.await_count == 2


def test_agent_without_tool_evidence(
    monkeypatch,
    agent_request,
):
    provider = OllamaProvider()

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                content="No tool needed."
            )
        ),
    )

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "failed"
    assert result.tool_results == []


def test_agent_rejects_unknown_tool(
    monkeypatch,
    agent_request,
):
    provider = OllamaProvider()

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            return_value=make_response(
                tool_calls=[
                    LLMToolCall(
                        name="unknown_tool",
                        arguments={},
                    )
                ]
            )
        ),
    )

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
        max_iterations=1,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "failed"
    assert len(result.tool_results) == 1
    assert result.tool_results[0].success is False


def test_agent_tool_call_limit(
    monkeypatch,
    agent_request,
):
    provider = OllamaProvider()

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

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
        max_tool_calls=1,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "limit_reached"
    assert result.tool_results == []


def test_agent_retries_incomplete_response(
    monkeypatch,
    agent_request,
    tool_call_response,
    final_response,
):
    provider = OllamaProvider()

    mock_generate = AsyncMock(
        side_effect=[
            LLMIncompleteResponseError(
                "Generation ended: length."
            ),
            tool_call_response,
            final_response,
        ]
    )

    monkeypatch.setattr(
        provider,
        "generate",
        mock_generate,
    )

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
        max_iterations=1,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "completed"
    assert mock_generate.await_count == 3

    requests = [
        call.args[0]
        for call in mock_generate.await_args_list
    ]

    assert requests[0].max_tokens == 512
    assert requests[1].max_tokens == 1024
    assert requests[2].max_tokens == 256


def test_agent_provider_failure(
    monkeypatch,
    agent_request,
):
    provider = OllamaProvider()

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            side_effect=LLMConnectionError(
                "Provider unavailable."
            )
        ),
    )

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "failed"
    assert result.tool_results == []


def test_agent_invalid_final_response(
    monkeypatch,
    agent_request,
    tool_call_response,
):
    provider = OllamaProvider()

    monkeypatch.setattr(
        provider,
        "generate",
        AsyncMock(
            side_effect=[
                tool_call_response,
                make_response(
                    content='{"invalid": "response"}'
                ),
            ]
        ),
    )

    agent = ToolAgent(
        provider=provider,
        executor=create_tool_executor(),
        max_iterations=1,
    )

    result = asyncio.run(
        agent.run(agent_request)
    )

    assert result.status == "failed"
    assert len(result.tool_results) == 1


@pytest.mark.parametrize(
    "iterations, tool_calls",
    [(0, 1), (1, 0), (-1, 1)],
)
def test_invalid_agent_limits(
    iterations,
    tool_calls,
):
    with pytest.raises(ValueError):
        ToolAgent(
            provider=OllamaProvider(),
            executor=create_tool_executor(),
            max_iterations=iterations,
            max_tool_calls=tool_calls,
        )