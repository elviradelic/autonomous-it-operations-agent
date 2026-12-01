import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.llm.exceptions import (
    LLMConnectionError,
    LLMIncompleteResponseError,
    LLMResponseError,
    LLMTimeoutError,
)
from app.llm.ollama_provider import OllamaProvider
from app.llm.schemas import LLMResponse
from app.main import app


client = TestClient(app)


INCIDENT_PAYLOAD = {
    "incident_description": (
        "Kubernetes pod is restarting with OOMKilled."
    )
}


@pytest.fixture
def mock_llm_response():
    diagnosis = {
        "incident_summary": "Container memory failure",
        "severity": "high",
        "suspected_causes": ["Memory pressure"],
        "evidence": ["OOMKilled"],
        "recommended_actions": ["Inspect memory usage"],
        "confidence": 0.85,
        "requires_approval": False,
    }

    return LLMResponse(
        model="qwen3:4b",
        provider="ollama",
        content=json.dumps(diagnosis),
        completed=True,
        finish_reason="stop",
        input_tokens=100,
        output_tokens=150,
        latency_seconds=2.5,
        tokens_per_second=60.0,
    )


def test_llm_health_available(monkeypatch):
    monkeypatch.setattr(
        OllamaProvider,
        "health_check",
        AsyncMock(return_value=True),
    )

    response = client.get("/api/llm/health")

    assert response.status_code == 200
    assert response.json()["available"] is True
    assert response.json()["status"] == "healthy"


def test_llm_health_unavailable(monkeypatch):
    monkeypatch.setattr(
        OllamaProvider,
        "health_check",
        AsyncMock(return_value=False),
    )

    response = client.get("/api/llm/health")

    assert response.status_code == 200
    assert response.json()["available"] is False
    assert response.json()["status"] == "unavailable"


def test_successful_diagnosis(
    monkeypatch,
    mock_llm_response,
):
    monkeypatch.setattr(
        OllamaProvider,
        "generate",
        AsyncMock(return_value=mock_llm_response),
    )

    response = client.post(
        "/api/llm/diagnose",
        json=INCIDENT_PAYLOAD,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["diagnosis"]["severity"] == "high"
    assert data["provider"] == "ollama"
    assert data["model"] == "qwen3:4b"
    assert data["input_tokens"] == 100
    assert data["output_tokens"] == 150


def test_approval_is_enforced(
    monkeypatch,
    mock_llm_response,
):
    monkeypatch.setattr(
        OllamaProvider,
        "generate",
        AsyncMock(return_value=mock_llm_response),
    )

    response = client.post(
        "/api/llm/diagnose",
        json=INCIDENT_PAYLOAD,
    )

    assert response.status_code == 200
    assert (
        response.json()["diagnosis"]["requires_approval"]
        is True
    )


@pytest.mark.parametrize(
    "description",
    ["", "short", "x" * 4001],
)
def test_invalid_incident_description(description):
    response = client.post(
        "/api/llm/diagnose",
        json={"incident_description": description},
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error, expected_status",
    [
        (LLMConnectionError("Unavailable"), 503),
        (LLMTimeoutError("Timeout"), 504),
        (LLMResponseError("Invalid response"), 502),
        (LLMIncompleteResponseError("Incomplete"), 502),
    ],
)
def test_provider_error_handling(
    monkeypatch,
    error,
    expected_status,
):
    monkeypatch.setattr(
        OllamaProvider,
        "generate",
        AsyncMock(side_effect=error),
    )

    response = client.post(
        "/api/llm/diagnose",
        json=INCIDENT_PAYLOAD,
    )

    assert response.status_code == expected_status


def test_invalid_diagnostic_json(
    monkeypatch,
    mock_llm_response,
):
    mock_llm_response.content = "Invalid JSON"

    monkeypatch.setattr(
        OllamaProvider,
        "generate",
        AsyncMock(return_value=mock_llm_response),
    )

    response = client.post(
        "/api/llm/diagnose",
        json=INCIDENT_PAYLOAD,
    )

    assert response.status_code == 502