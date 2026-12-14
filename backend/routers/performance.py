"""Performance report and the background evaluation job."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from backend.dependencies import get_performance_service
from backend.schemas import EvalRunResponse, EvalStatusWithMetrics, Metrics
from backend.services.performance_service import PerformanceService

router = APIRouter(prefix="/api/performance", tags=["performance"])

Performance = Annotated[PerformanceService, Depends(get_performance_service)]


@router.get("", response_model=Metrics, response_model_exclude_unset=True)
async def performance(service: Performance) -> Metrics:
    """Content of output/eval/metrics.json plus `_meta`; 503 if missing."""
    return await run_in_threadpool(service.report)


@router.post("/run", response_model=EvalRunResponse, status_code=202)
async def run_evaluation(service: Performance) -> EvalRunResponse:
    """Start run_evaluation.py in a background thread."""
    return service.start_evaluation()


@router.get("/status", response_model=EvalStatusWithMetrics)
async def evaluation_status(service: Performance) -> EvalStatusWithMetrics:
    """idle / running / done / error plus the log tail."""
    return service.status()
