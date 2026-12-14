"""GET /api/figures."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from backend.config import Settings
from backend.dependencies import get_settings
from backend.schemas import FigureList
from backend.services.figures_service import list_figures

router = APIRouter(prefix="/api", tags=["figures"])


@router.get("/figures", response_model=FigureList)
async def figures(settings: Annotated[Settings, Depends(get_settings)]) -> FigureList:
    """Every figure PNG with its static URL."""
    return await run_in_threadpool(list_figures, settings)
