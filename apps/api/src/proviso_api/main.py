"""FastAPI application: wiring for routers, the database and upload signing."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from proviso_api.documents import router as documents_router
from proviso_api.health import router as health_router
from proviso_api.uploads import UploadSigner
from proviso_core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Open shared clients at startup and close them at shutdown."""
    settings = get_settings()

    app.state.engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    # expire_on_commit=False: objects stay readable after commit without a
    # second query, which async sessions can't run implicitly.
    app.state.sessionmaker = async_sessionmaker(
        app.state.engine, expire_on_commit=False
    )
    app.state.redis = Redis.from_url(settings.redis_url)
    app.state.signer = UploadSigner.from_settings(settings)
    try:
        yield
    finally:
        await app.state.redis.aclose()
        await app.state.engine.dispose()


def create_app() -> FastAPI:
    """Build the FastAPI app."""
    settings = get_settings()
    app = FastAPI(title="Proviso API", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health_router)
    app.include_router(documents_router)
    return app


app = create_app()
