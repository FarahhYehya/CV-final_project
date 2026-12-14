"""GET /api/health."""

from __future__ import annotations

from fastapi import APIRouter, Request

from schemas import Health

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=Health)
async def health(request: Request) -> Health:
    """"ok" once the models are loaded, otherwise "error" with the reason."""
    models_loaded = request.app.state.models is not None
    return Health(status="ok" if models_loaded else "error", load_error=request.app.state.load_error)
