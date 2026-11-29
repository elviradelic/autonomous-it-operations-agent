from functools import lru_cache
from pathlib import Path
from typing import Literal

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
