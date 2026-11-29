import pytest
from pydantic import ValidationError

from app.core.config import Settings, get_settings


def test_default_configuration(monkeypatch):
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)

    config = Settings(_env_file=None)

    assert config.app_version == "0.1.0"
    assert config.environment == "development"
    assert config.debug is False


def test_default_execution_mode(monkeypatch):
    monkeypatch.delenv(
        "AGENT_EXECUTION_MODE", raising=False
    )

    config = Settings(_env_file=None)

    assert config.agent_execution_mode == "read_only"


def test_dry_run_mode_is_allowed():
    config = Settings(
        _env_file=None,
        agent_execution_mode="dry_run",
    )

    assert config.agent_execution_mode == "dry_run"


def test_invalid_execution_mode():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            agent_execution_mode="unrestricted",
        )


def test_invalid_environment():
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            environment="invalid",
        )


def test_environment_variable_override(monkeypatch):
    monkeypatch.setenv("APP_VERSION", "2.0.0")

    config = Settings(_env_file=None)

    assert config.app_version == "2.0.0"


def test_settings_cache():
    first = get_settings()
    second = get_settings()

    assert first is second
