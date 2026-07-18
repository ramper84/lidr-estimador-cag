from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI

from app.config import settings
from app.embedding_pipeline.router import router as embeddings_router
from app.logging_config import configure_logging
from app.routers.estimations import router as estimations_router
from app.routers.sessions import router as sessions_router

configure_logging()

log = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info(
        "guardrails_initialized",
        injection_check=settings.injection_check_enabled,
        pii_check=settings.pii_check_enabled,
        moderation=settings.moderation_enabled,
        min_confidence_threshold=settings.min_confidence_threshold,
    )
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Estimador CAG",
    description=(
        "Software development estimator powered by LLMs using **CAG** "
        "(Context-Augmented Generation) architecture.\n\n"
        "Send a meeting transcript to `POST /api/v1/estimate` and receive "
        "a structured estimation with effort breakdown, team recommendation, "
        "and cost metadata."
    ),
    version="0.1.0",
    contact={"name": "LIDR Program", "url": "https://lidr.co"},
    license_info={"name": "MIT"},
)

app.include_router(sessions_router)
app.include_router(estimations_router)
app.include_router(embeddings_router)


@app.get("/health", tags=["ops"])
async def health():
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "environment": settings.app_env,
    }
