import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, loaded from environment variables (or a local .env)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    env: Literal["development", "test", "production"] = "development"

    # Database (use Neon's *pooled* connection string in production)
    database_url: SecretStr
    db_pool_min_size: int = Field(default=1, ge=0, le=20)
    db_pool_max_size: int = Field(default=8, ge=1, le=50)
    db_pool_timeout_s: float = Field(default=15.0, gt=0)  # wait for a free connection
    db_connect_timeout_s: int = Field(default=20, gt=0)  # allows Neon cold start
    db_statement_timeout_ms: int = Field(default=15000, gt=0)

    # Auth
    jwt_secret: SecretStr
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_expire_minutes: int = Field(default=60, gt=0, le=60 * 24 * 7)
    registration_enabled: bool = True

    # HTTP
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    trust_proxy: bool = False  # True behind Render/Vercel: use rightmost X-Forwarded-For

    # Rate limiting (in-memory, per process; fixed to a single instance on free tier)
    rate_limit_auth_per_minute: int = Field(default=10, gt=0)
    rate_limit_api_per_minute: int = Field(default=120, gt=0)

    @field_validator("jwt_secret")
    @classmethod
    def _jwt_secret_strong(cls, v: SecretStr) -> SecretStr:
        if len(v.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters")
        return v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str):
            s = v.strip()
            if s.startswith("["):
                return json.loads(s)
            return [o.strip() for o in s.split(",") if o.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
