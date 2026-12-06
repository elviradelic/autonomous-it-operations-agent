from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Autonomous IT Operations Agent"
    app_version: str = "0.1.0"
    service_name: str = "autonomous-it-operations-agent"

    environment: Literal[
        "development", "testing", "production"
    ] = "development"

    debug: bool = False

    agent_execution_mode: Literal[
        "read_only", "dry_run"
    ] = "read_only"

    llm_provider: Literal["ollama"] = "ollama"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:1.5b"

    ollama_timeout_seconds: float = Field(
        default=180.0,
        gt=0,
        le=600,
    )

    ollama_context_window: int = Field(
        default=4096,
        ge=512,
        le=32768,
    )

    ollama_think: bool = False

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()