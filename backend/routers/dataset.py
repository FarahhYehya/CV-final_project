"""Dataset browsing: subjects, photos, thumbnails and stored face crops."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from backend.dependencies import get_dataset_service
from backend.schemas import SubjectDetail, SubjectList
from backend.services.dataset_service import DatasetService

router = APIRouter(prefix="/api/dataset", tags=["dataset"])

Dataset = Annotated[DatasetService, Depends(get_dataset_service)]
CACHE_HEADERS = {"Cache-Control": "public, max-age=3600"}
DEFAULT_THUMBNAIL_SIZE = 160
MIN_THUMBNAIL_SIZE = 32
MAX_THUMBNAIL_SIZE = 640


@router.get("/subjects", response_model=SubjectList)
async def list_subjects(dataset: Dataset) -> SubjectList:
    """All persons with photo counts and a cover thumbnail URL."""
    return dataset.subject_list()


@router.get("/subjects/{subject}", response_model=SubjectDetail)
async def get_subject(subject: str, dataset: Dataset) -> SubjectDetail:
    """Photos of one person with their train / test / excluded split."""
    return dataset.subject_detail(subject)


@router.get("/image/{subject}/{index}", response_class=FileResponse)
async def get_image(subject: str, index: int, dataset: Dataset) -> FileResponse:
    """Original JPEG photo."""
    return FileResponse(dataset.photo_file(subject, index), media_type="image/jpeg", headers=CACHE_HEADERS)


@router.get("/thumbnail/{subject}/{index}", response_class=Response)
async def get_thumbnail(subject: str, index: int, dataset: Dataset,
                        size: int = Query(DEFAULT_THUMBNAIL_SIZE, ge=MIN_THUMBNAIL_SIZE, le=MAX_THUMBNAIL_SIZE),
                        ) -> Response:
    """Small JPEG thumbnail (cached)."""
    data = await run_in_threadpool(dataset.thumbnail_jpeg, subject, index, size)
    return Response(data, media_type="image/jpeg", headers=CACHE_HEADERS)


@router.get("/face/{subject}/{index}", response_class=Response)
async def get_face(subject: str, index: int, dataset: Dataset) -> Response:
    """The stored 100x100 crop from output/faces_dataset.npz (PNG)."""
    data = await run_in_threadpool(dataset.face_png, subject, index)
    return Response(data, media_type="image/png", headers=CACHE_HEADERS)
