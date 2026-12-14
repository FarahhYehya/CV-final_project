"""FastAPI app for the face detection / eigenface demo.

Run from the project root:
    python -m uvicorn backend.main:app --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.config import Settings, load_settings
from backend.core.errors import register_error_handlers
from backend.routers import dataset, detection, figures, health, model, performance
from backend.services.container import load_model_services
from backend.services.evaluation_job import EvaluationJob
from backend.services.performance_service import PerformanceService

logger = logging.getLogger(__name__)

API_TITLE = "CV Final Project - Face Detection & Eigenfaces API"
API_VERSION = "1.0.0"
LOG_FORMAT = "%(levelname)s:     %(name)s - %(message)s"
ROUTERS = (health.router, dataset.router, detection.router, model.router, performance.router, figures.router)


def configure_logging() -> None:
    """Show the backend's INFO logs next to uvicorn's (no-op if already configured)."""
    backend_logger = logging.getLogger("backend")
    if backend_logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    backend_logger.addHandler(handler)
    backend_logger.setLevel(logging.INFO)


async def load_models(app: FastAPI) -> None:
    """Load the models in the thread pool; keep the reason if it fails."""
    app.state.models, app.state.load_error = None, None
    try:
        app.state.models = await run_in_threadpool(load_model_services, app.state.settings)
    except Exception as exc:  # keep serving /api/health with the reason
        app.state.load_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Model loading failed")
        return
    logger.info("Models loaded in %.2f s", app.state.models.load_seconds)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load everything once at start-up."""
    await load_models(app)
    yield


def add_middleware_and_static(app: FastAPI, settings: Settings) -> None:
    """CORS for the Vite dev server and the read-only /static/output mount."""
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])
    if settings.output_dir.is_dir():
        app.mount("/static/output", StaticFiles(directory=settings.output_dir), name="output")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application."""
    settings = settings or load_settings()
    configure_logging()
    app = FastAPI(title=API_TITLE, version=API_VERSION, lifespan=lifespan)
    app.state.settings = settings
    app.state.performance = PerformanceService(settings, EvaluationJob())
    app.state.models, app.state.load_error = None, "starting"
    register_error_handlers(app)
    add_middleware_and_static(app, settings)
    for router in ROUTERS:
        app.include_router(router)
    return app


app = create_app()
