import json
import re
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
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
    # Optional extra origins as an anchored HTTPS regex, e.g. Vercel preview deployments:
    # ^https://knowledgepilot-[a-z0-9-]+-myteam\.vercel\.app$
    cors_origin_regex: str | None = None
    trust_proxy: bool = False  # True behind Render/Vercel: use rightmost X-Forwarded-For

    # Rate limiting (in-memory, per process; fixed to a single instance on free tier)
    rate_limit_auth_per_minute: int = Field(default=10, gt=0)
    # Per-account brute-force guard (counts failed logins per email, from any IP).
    login_max_failures: int = Field(default=10, gt=0)
    login_failure_window_s: int = Field(default=900, gt=0)
    rate_limit_api_per_minute: int = Field(default=120, gt=0)
    rate_limit_upload_per_minute: int = Field(default=10, gt=0)

    # Ingestion limits (synchronous, in-request processing)
    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0, le=50 * 1024 * 1024)
    max_pdf_pages: int = Field(default=300, gt=0)
    max_extracted_chars: int = Field(default=2_000_000, gt=0)
    max_chunks_per_document: int = Field(default=2000, gt=0)
    max_documents_per_user: int = Field(default=200, gt=0)
    ingest_timeout_s: float = Field(default=60.0, gt=0, le=300)
    max_concurrent_ingestions: int = Field(default=2, gt=0, le=16)

    # Chunking (token counts are estimates: ~4 characters per token)
    chunk_target_tokens: int = Field(default=400, ge=50)
    chunk_max_tokens: int = Field(default=700, ge=100)
    chunk_overlap_tokens: int = Field(default=60, ge=0)
    chunk_min_tokens: int = Field(default=40, ge=0)

    # Gemini embeddings. Without GEMINI_API_KEY, documents are stored but not embedded
    # (embedding_status stays 'pending' and full-text search still works).
    gemini_api_key: SecretStr | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com"
    gemini_timeout_s: float = Field(default=30.0, gt=0, le=120)
    gemini_max_retries: int = Field(default=3, ge=0, le=6)
    # Client-side throttle for the whole process (free tier quotas are small; keep low).
    gemini_requests_per_minute: int = Field(default=30, gt=0, le=1000)
    embedding_model: str = Field(default="gemini-embedding-001", pattern=r"^[a-z0-9][a-z0-9.\-]*$")
    embedding_dim: Literal[768] = 768  # fixed by the vector(768) columns
    embedding_batch_size: int = Field(default=32, ge=1, le=100)
    embed_on_upload: bool = True
    embed_time_budget_s: float = Field(default=45.0, gt=0, le=300)  # per request
    max_embed_texts_per_user_per_day: int = Field(default=3000, ge=0)

    # Original-file storage (optional). "supabase" = a *private* Supabase Storage bucket
    # (free tier, no card). With "none", originals are parsed and discarded as before.
    storage_backend: Literal["none", "supabase"] = "none"
    supabase_url: str | None = None
    supabase_service_key: SecretStr | None = None
    storage_bucket: str = Field(default="documents", pattern=r"^[a-z0-9][a-z0-9._-]{1,62}$")
    storage_timeout_s: float = Field(default=30.0, gt=0, le=120)

    # OCR with Gemini for scanned PDFs and images (PNG/JPEG/WebP). Needs GEMINI_API_KEY.
    ocr_enabled: bool = True
    ocr_model: str | None = Field(
        default=None, pattern=r"^[a-z0-9][a-z0-9.\-]*$"
    )  # None: generation
    ocr_max_pages: int = Field(default=20, ge=1, le=100)  # scanned PDF pages per document
    ocr_max_bytes: int = Field(default=14 * 1024 * 1024, gt=0, le=19 * 1024 * 1024)  # inline cap
    ocr_timeout_s: float = Field(default=120.0, gt=0, le=300)
    ocr_max_output_tokens: int = Field(default=32768, ge=1024, le=65536)
    max_ocr_documents_per_user_per_day: int = Field(default=20, ge=0)

    # Retrieval
    retrieval_candidates: int = Field(default=30, ge=5, le=200)  # per search method
    rerank_top_n: int = Field(default=8, ge=1, le=50)
    rrf_k: int = Field(default=60, ge=1)
    semantic_weight: float = Field(default=1.0, ge=0)
    keyword_weight: float = Field(default=1.0, ge=0)
    mmr_lambda: float = Field(default=0.7, ge=0, le=1)
    min_semantic_similarity: float = Field(default=0.4, ge=-1, le=1)  # evidence gate
    hnsw_ef_search: int = Field(default=100, ge=10, le=1000)
    max_context_tokens: int = Field(default=6000, ge=500, le=100_000)

    # Generation
    # Google's rolling alias for the current Flash model; if a configured model is retired the
    # client falls back to the newest available Flash model automatically.
    generation_model: str = Field(default="gemini-flash-latest", pattern=r"^[a-z0-9][a-z0-9.\-]*$")
    # Comma-separated backups, tried in order when the main model is overloaded (Google 503
    # "high demand") or rate-limited. Free-tier quotas are per model, so these add capacity.
    generation_fallback_models: str = "gemini-flash-lite-latest,gemini-2.5-flash"
    generation_temperature: float = Field(default=0.2, ge=0, le=2)
    generation_max_output_tokens: int = Field(default=8192, ge=128, le=65536)  # incl. thinking
    generation_thinking_budget: int = Field(default=0, ge=-1)  # -1: don't send thinkingConfig
    generation_timeout_s: float = Field(default=60.0, gt=0, le=300)
    max_question_chars: int = Field(default=2000, ge=10, le=10_000)
    max_history_messages: int = Field(default=6, ge=0, le=20)
    min_grounding_score: float = Field(default=0.5, ge=0, le=1)
    rate_limit_chat_per_minute: int = Field(default=10, gt=0)
    max_chat_requests_per_user_per_day: int = Field(default=200, ge=0)

    # Research agent (bounded: every limit below is a hard stop)
    agent_max_steps: int = Field(default=4, ge=1, le=10)  # tool calls per run
    agent_max_gemini_calls: int = Field(default=6, ge=1, le=20)  # planner + synthesis
    agent_max_synthesis_rounds: int = Field(default=2, ge=1, le=3)  # with gap-filling retry
    agent_max_evidence_chunks: int = Field(default=24, ge=4, le=100)
    agent_timeout_s: float = Field(default=90.0, gt=0, le=300)
    agent_use_planner: bool = True
    agent_max_quiz_questions: int = Field(default=10, ge=1, le=25)
    max_concurrent_agent_runs: int = Field(default=2, ge=1, le=8)
    rate_limit_agent_per_minute: int = Field(default=5, gt=0)

    @model_validator(mode="after")
    def _chunk_sizes_consistent(self) -> "Settings":
        if (
            not (self.chunk_min_tokens < self.chunk_target_tokens <= self.chunk_max_tokens)
            or self.chunk_overlap_tokens >= self.chunk_target_tokens
        ):
            raise ValueError(
                "Require CHUNK_MIN_TOKENS < CHUNK_TARGET_TOKENS <= CHUNK_MAX_TOKENS "
                "and CHUNK_OVERLAP_TOKENS < CHUNK_TARGET_TOKENS"
            )
        return self

    @model_validator(mode="after")
    def _storage_configured(self) -> "Settings":
        if self.storage_backend == "supabase":
            if not self.supabase_url or not self.supabase_service_key:
                raise ValueError(
                    "STORAGE_BACKEND=supabase requires SUPABASE_URL and SUPABASE_SERVICE_KEY"
                )
            if not re.fullmatch(r"https://[A-Za-z0-9.-]+(:\d+)?/?", self.supabase_url):
                raise ValueError(
                    "SUPABASE_URL must be an https:// origin, e.g. https://x.supabase.co"
                )
        return self

    @field_validator("generation_fallback_models")
    @classmethod
    def _check_fallback_models(cls, v: str) -> str:
        names = [m.strip() for m in v.split(",") if m.strip()]
        for name in names:
            if not re.fullmatch(r"[a-z0-9][a-z0-9.\-]*", name):
                raise ValueError(f"Invalid model name in GENERATION_FALLBACK_MODELS: {name!r}")
        return ",".join(names)

    @property
    def fallback_models(self) -> list[str]:
        return [m for m in self.generation_fallback_models.split(",") if m]

    @field_validator("jwt_secret")
    @classmethod
    def _jwt_secret_strong(cls, v: SecretStr) -> SecretStr:
        if len(v.get_secret_value()) < 32:
            raise ValueError("JWT_SECRET must be at least 32 characters")
        return v

    @field_validator("cors_origin_regex")
    @classmethod
    def _check_origin_regex(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        v = v.strip()
        if not (v.startswith("^https://") and v.endswith("$")):
            raise ValueError(
                "CORS_ORIGIN_REGEX must be anchored: start with ^https:// and end with $"
            )
        if ".*" in v or ".+" in v:
            raise ValueError("CORS_ORIGIN_REGEX must not contain unbounded wildcards (.* or .+)")
        re.compile(v)
        return v

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard_origin(cls, v: list[str]) -> list[str]:
        if "*" in v:
            raise ValueError("CORS_ORIGINS must list explicit origins, not *")
        return [o.rstrip("/") for o in v]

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
