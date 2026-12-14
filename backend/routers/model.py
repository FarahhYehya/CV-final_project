"""Eigenface model information and reconstructions."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query
from starlette.concurrency import run_in_threadpool

from core.params import parse_k_list
from dependencies import Models
from schemas import ModelInfo, Reconstruction
from services.model_service import DEFAULT_RECONSTRUCTION_KS

router = APIRouter(prefix="/api/model", tags=["model"])


@router.get("/info", response_model=ModelInfo)
async def model_info(models: Models) -> ModelInfo:
    """k, explained variance, mean face and first eigenfaces."""
    return await run_in_threadpool(models.model.info)


@router.get("/reconstruct", response_model=Reconstruction)
async def reconstruct(models: Models, subject: str, index: int,
                      k: Annotated[str | None, Query(description="int or comma list, e.g. 10,50,200")] = None,
                      ) -> Reconstruction:
    """Reconstructions of a stored face crop at one or several k."""
    ks = parse_k_list(k, DEFAULT_RECONSTRUCTION_KS)
    return await run_in_threadpool(models.model.reconstruct_series, subject, index, ks)
