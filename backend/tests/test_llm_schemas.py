import pytest
from pydantic import ValidationError

from app.llm.schemas import (
    DiagnosticResponse,
    LLMMessage,
    LLMRequest,
)


def test_valid_llm_request():
    request = LLMRequest(
        messages=[
            LLMMessage(
                role="user",
                content="Analyze infrastructure health",
            )
        ]
    )

    assert request.temperature == 0.0
    assert request.max_tokens == 512


def test_invalid_message_role():
    with pytest.raises(ValidationError):
        LLMMessage(
            role="invalid",
            content="Test message",
        )


def test_empty_message():
    with pytest.raises(ValidationError):
        LLMMessage(
            role="user",
            content="",
        )


def test_empty_message_list():
    with pytest.raises(ValidationError):
        LLMRequest(messages=[])


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_invalid_temperature(temperature):
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=[
                LLMMessage(role="user", content="Test")
            ],
            temperature=temperature,
        )


@pytest.mark.parametrize("max_tokens", [0, 4097])
def test_invalid_token_limit(max_tokens):
    with pytest.raises(ValidationError):
        LLMRequest(
            messages=[
                LLMMessage(role="user", content="Test")
            ],
            max_tokens=max_tokens,
        )


@pytest.fixture
def diagnostic_data():
    return {
        "incident_summary": "Container memory failure",
        "severity": "high",
        "suspected_causes": ["Memory pressure"],
        "evidence": ["OOMKilled"],
        "recommended_actions": ["Inspect memory usage"],
        "confidence": 0.85,
        "requires_approval": True,
    }


def test_valid_diagnostic_response(diagnostic_data):
    diagnosis = DiagnosticResponse(**diagnostic_data)

    assert diagnosis.severity == "high"
    assert diagnosis.requires_approval is True


def test_invalid_severity(diagnostic_data):
    diagnostic_data["severity"] = "unknown"

    with pytest.raises(ValidationError):
        DiagnosticResponse(**diagnostic_data)


def test_invalid_confidence(diagnostic_data):
    diagnostic_data["confidence"] = 1.5

    with pytest.raises(ValidationError):
        DiagnosticResponse(**diagnostic_data)


def test_missing_evidence(diagnostic_data):
    diagnostic_data["evidence"] = []

    with pytest.raises(ValidationError):
        DiagnosticResponse(**diagnostic_data)


def test_unexpected_diagnostic_field(diagnostic_data):
    diagnostic_data["unexpected_field"] = "invalid"

    with pytest.raises(ValidationError):
        DiagnosticResponse(**diagnostic_data)