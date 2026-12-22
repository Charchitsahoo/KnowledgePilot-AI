"""FastAPI application factory.

Run locally:  uvicorn app.main:create_app --factory --reload
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import agent, auth, chat, documents, health
from app.core.body_limit import BodySizeLimitMiddleware
from app.core.config import Settings, get_settings
from app.core.errors import RequestContextMiddleware, install_error_handlers
from app.core.rate_limit import RateLimiter
from app.db.pool import create_pool
from app.gemini.client import GeminiClient
from app.storage import ObjectStorage, SupabaseStorage

logger = logging.getLogger("app")


def create_app(settings: Settings | None = None, *, with_db: bool = True) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if with_db:
            app.state.pool = create_pool(settings)
        try:
            yield
        finally:
            pool = getattr(app.state, "pool", None)
            if pool is not None:
                pool.close()
            if app.state.gemini is not None:
                app.state.gemini.close()
            if app.state.storage is not None:
                app.state.storage.close()

    is_prod = settings.env == "production"
    app = FastAPI(
        title="KnowledgePilot AI",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None,
        openapi_url=None if is_prod else "/openapi.json",
    )
    app.state.settings = settings
    app.state.pool = None
    app.state.auth_limiter = RateLimiter(settings.rate_limit_auth_per_minute, 60)
    app.state.login_failures = RateLimiter(
        settings.login_max_failures, settings.login_failure_window_s
    )
    app.state.api_limiter = RateLimiter(settings.rate_limit_api_per_minute, 60)
    app.state.upload_limiter = RateLimiter(settings.rate_limit_upload_per_minute, 60)
    app.state.chat_limiter = RateLimiter(settings.rate_limit_chat_per_minute, 60)
    app.state.ingest_slots = threading.BoundedSemaphore(settings.max_concurrent_ingestions)
    app.state.agent_limiter = RateLimiter(settings.rate_limit_agent_per_minute, 60)
    app.state.agent_slots = threading.BoundedSemaphore(settings.max_concurrent_agent_runs)
    app.state.gemini = (
        GeminiClient(
            settings.gemini_api_key.get_secret_value(),
            base_url=settings.gemini_base_url,
            timeout_s=settings.gemini_timeout_s,
            max_retries=settings.gemini_max_retries,
            requests_per_minute=settings.gemini_requests_per_minute,
            fallback_models=settings.fallback_models,
        )
        if settings.gemini_api_key
        else None
    )
    storage: ObjectStorage | None = None
    if settings.storage_backend == "supabase":
        assert settings.supabase_url and settings.supabase_service_key  # checked by Settings
        storage = SupabaseStorage(
            settings.supabase_url,
            settings.supabase_service_key.get_secret_value(),
            settings.storage_bucket,
            timeout_s=settings.storage_timeout_s,
        )
    app.state.storage = storage

    # Reject oversized bodies before anything parses them (1 MiB multipart overhead allowed).
    # Added first so CORS wraps it and browsers can read the 413.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes + 1024 * 1024)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=False,  # bearer tokens, not cookies
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
        max_age=600,
    )
    app.add_middleware(RequestContextMiddleware, production=is_prod)
    install_error_handlers(app)

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(agent.router)
    return app
