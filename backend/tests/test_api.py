from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == settings.app_name
    assert data["version"] == settings.app_version
    assert data["environment"] == settings.environment
    assert data["documentation"] == "/docs"
    assert data["health_check"] == "/health"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["service"] == settings.service_name
    assert data["version"] == settings.app_version
    assert data["environment"] == settings.environment


def test_health_response_structure():
    response = client.get("/health")

    expected_fields = {
        "status",
        "service",
        "version",
        "environment",
        "timestamp",
    }

    assert set(response.json().keys()) == expected_fields


def test_health_timestamp_is_utc():
    response = client.get("/health")

    timestamp = datetime.fromisoformat(
        response.json()["timestamp"]
    )

    assert timestamp.tzinfo is not None
    assert timestamp.utcoffset() == timedelta(0)


def test_documentation_endpoint():
    response = client.get("/docs")

    assert response.status_code == 200


def test_unknown_endpoint_returns_404():
    response = client.get("/nonexistent")

    assert response.status_code == 404
