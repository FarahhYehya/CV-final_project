"""Eigenface model information and reconstructions."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from starlette.concurrency import run_in_threadpool

from backend.core.params import parse_k_list
from backend.dependencies import get_model_service
from backend.schemas import ModelInfo, Reconstruction
from backend.services.model_service import DEFAULT_RECONSTRUCTION_KS, ModelService

router = APIRouter(prefix="/api/model", tags=["model"])

Model = Annotated[ModelService, Depends(get_model_service)]


@router.get("/info", response_model=ModelInfo)
async def model_info(service: Model) -> ModelInfo:
    """k, explained variance, mean face, first eigenfaces and summary.txt."""
    return await run_in_threadpool(service.info)


@router.get("/reconstruct", response_model=Reconstruction)
async def reconstruct(service: Model, subject: str, index: int,
                      k: Annotated[str | None, Query(description="int or comma list, e.g. 10,50,200")] = None,
                      ) -> Reconstruction:
    """Reconstructions of a stored face crop at one or several k."""
    ks = parse_k_list(k, DEFAULT_RECONSTRUCTION_KS)
    return await run_in_threadpool(service.reconstruct_series, subject, index, ks)
