from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient

from app.agents.schemas import AgentResponse
from app.api.agent import get_agent
from app.main import app
from app.tools.schemas import ToolResult


@pytest.fixture
def mock_agent():
    agent = Mock()

    agent.run = AsyncMock(
        return_value=AgentResponse(
            status="completed",
            answer="The system information was collected.",
            tool_results=[
                ToolResult(
                    tool_name="get_system_info",
                    success=True,
                    output={
                        "operating_system": "Windows",
                        "architecture": "AMD64",
                    },
                )
            ],
            iterations=1,
            total_input_tokens=200,
            total_output_tokens=100,
            duration_seconds=2.5,
        )
    )

    agent.get_graph_definition.return_value = (
        "graph TD;\n"
        "__start__ --> decision;\n"
        "decision --> execute_tools;\n"
        "execute_tools --> final_answer;\n"
        "final_answer --> __end__;"
    )

    return agent


@pytest.fixture
def client(mock_agent):
    app.dependency_overrides[get_agent] = (
        lambda: mock_agent
    )

    try:
        with TestClient(app) as test_client:
            yield test_client

    finally:
        app.dependency_overrides.pop(
            get_agent,
            None,
        )


def test_agent_run_success(client, mock_agent):
    response = client.post(
        "/api/agent/run",
        json={
            "prompt": "Identify the operating system."
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"
    assert data["iterations"] == 1
    assert data["total_input_tokens"] == 200
    assert data["total_output_tokens"] == 100

    assert len(data["tool_results"]) == 1
    assert data["tool_results"][0]["success"] is True

    mock_agent.run.assert_awaited_once()

    request = mock_agent.run.await_args.args[0]

    assert (
        request.prompt
        == "Identify the operating system."
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": ""},
        {"prompt": "x" * 2001},
    ],
)
def test_invalid_agent_request(
    client,
    mock_agent,
    payload,
):
    response = client.post(
        "/api/agent/run",
        json=payload,
    )

    assert response.status_code == 422

    mock_agent.run.assert_not_awaited()


def test_agent_failure_response(client, mock_agent):
    mock_agent.run.return_value = AgentResponse(
        status="failed",
        answer="Agent execution failed.",
    )

    response = client.post(
        "/api/agent/run",
        json={
            "prompt": "Investigate system health."
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "failed"


def test_agent_limit_reached(client, mock_agent):
    mock_agent.run.return_value = AgentResponse(
        status="limit_reached",
        answer="Maximum tool call limit reached.",
    )

    response = client.post(
        "/api/agent/run",
        json={
            "prompt": "Investigate system health."
        },
    )

    assert response.status_code == 200

    assert (
        response.json()["status"]
        == "limit_reached"
    )


def test_agent_graph_endpoint(client, mock_agent):
    response = client.get("/api/agent/graph")

    assert response.status_code == 200

    data = response.json()

    assert data["engine"] == "langgraph"
    assert data["format"] == "mermaid"
    assert "decision" in data["definition"]
    assert "execute_tools" in data["definition"]
    assert "final_answer" in data["definition"]

    mock_agent.get_graph_definition.assert_called_once()


def test_agent_openapi_documentation(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "/api/agent/run" in paths
    assert "/api/agent/graph" in paths

    assert "post" in paths["/api/agent/run"]
    assert "get" in paths["/api/agent/graph"]