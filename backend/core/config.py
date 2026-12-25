"""Centralized, validated application configuration for VIGILIA."""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AutonomyMode(StrEnum):
    """Configurable autonomy boundaries (SYSTEM_REQUIREMENTS.md Section 7)."""

    MINIMUM = "MINIMUM"
    BALANCED = "BALANCED"
    HIGH = "HIGH"
    CUSTOM = "CUSTOM"


class Settings(BaseSettings):
    """Environment-driven settings with safety defaults enforced (INV-01)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    vigilia_env: str = Field(default="development")
    vigilia_log_level: str = Field(default="INFO")
    vigilia_api_host: str = Field(default="0.0.0.0")  # noqa: S104
    vigilia_api_port: int = Field(default=8000, ge=1, le=65535)
    vigilia_api_prefix: str = Field(default="/api/v1")

    # Security & Auth
    vigilia_jwt_secret_key: str = Field(
        default="vigilia-dev-secret-key-change-in-production-32bytes",
        min_length=32,
    )
    vigilia_jwt_algorithm: str = Field(default="HS256")
    vigilia_access_token_expire_minutes: int = Field(default=30, ge=1, le=1440)
    vigilia_refresh_token_expire_days: int = Field(default=7, ge=1, le=90)

    # Safety & Autonomy (INV-01: Factory default MUST be MINIMUM)
    vigilia_autonomy_mode: AutonomyMode = Field(default=AutonomyMode.MINIMUM)
    vigilia_emergency_stop: bool = Field(default=False)
    vigilia_max_auto_actions_per_hour: int = Field(default=10, ge=0, le=500)

    # Database (PostgreSQL in production/Docker; SQLite supported for local tests)
    database_url: str | None = Field(default=None)
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432, ge=1, le=65535)
    postgres_db: str = Field(default="vigilia")
    postgres_user: str = Field(default="vigilia")
    postgres_password: str = Field(default="vigilia_dev_password")  # noqa: S105

    # Redis
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_password: str | None = Field(default=None)
    redis_use_memory_fallback: bool = Field(default=True)
    redis_force_memory: bool = Field(default=False)

    # Elasticsearch
    elasticsearch_url: str = Field(default="http://localhost:9200")
    elasticsearch_username: str | None = Field(default=None)
    elasticsearch_password: str | None = Field(default=None)
    elasticsearch_use_memory_fallback: bool = Field(default=True)

    # Kafka
    kafka_bootstrap_servers: str = Field(default="localhost:9092")
    kafka_consumer_group_prefix: str = Field(default="vigilia")

    # Bootstrap admin (dev/testing convenience; disabled if empty in prod)
    bootstrap_admin_username: str = Field(default="admin")
    bootstrap_admin_password: str = Field(default="VigiliaAdmin!2026")  # noqa: S105

    @field_validator("vigilia_log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = value.upper()
        if upper not in allowed:
            raise ValueError(f"Invalid log level '{value}'; expected one of {sorted(allowed)}")
        return upper

    @property
    def sqlalchemy_database_url(self) -> str:
        """Resolve SQLAlchemy connection URL."""
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+psycopg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process settings."""
    return Settings()
