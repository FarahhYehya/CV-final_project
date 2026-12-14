"""GET /api/health."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from backend.core.timing import utc_now_iso
from backend.dependencies import get_performance_service
from backend.schemas import Health
from backend.services.container import model_stats
from backend.services.performance_service import PerformanceService

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=Health)
async def health(request: Request,
                 performance: Annotated[PerformanceService, Depends(get_performance_service)]) -> Health:
    """Status, model counts, metrics availability and evaluation job state."""
    models = request.app.state.models
    return Health(status="ok" if models is not None else "error", models_loaded=models is not None,
                  load_error=request.app.state.load_error, **model_stats(models),
                  metrics_available=performance.metrics_available(),
                  evaluation=performance.job.snapshot(), time=utc_now_iso())
