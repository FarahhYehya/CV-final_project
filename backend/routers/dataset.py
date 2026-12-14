"""Dataset browsing: subjects, photos, thumbnails and stored face crops."""

from __future__ import annotations

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from dependencies import Models
from schemas import SubjectDetail, SubjectList

router = APIRouter(prefix="/api/dataset", tags=["dataset"])

CACHE_HEADERS = {"Cache-Control": "public, max-age=3600"}
DEFAULT_THUMBNAIL_SIZE = 160
MIN_THUMBNAIL_SIZE = 32
MAX_THUMBNAIL_SIZE = 640


@router.get("/subjects", response_model=SubjectList)
async def list_subjects(models: Models) -> SubjectList:
    """All persons with photo counts and a cover thumbnail URL."""
    return models.dataset.subject_list()


@router.get("/subjects/{subject}", response_model=SubjectDetail)
async def get_subject(subject: str, models: Models) -> SubjectDetail:
    """Photos of one person with their train / test / excluded split."""
    return models.dataset.subject_detail(subject)


@router.get("/image/{subject}/{index}", response_class=FileResponse)
async def get_image(subject: str, index: int, models: Models) -> FileResponse:
    """Original JPEG photo."""
    return FileResponse(models.dataset.photo_file(subject, index), media_type="image/jpeg", headers=CACHE_HEADERS)


@router.get("/thumbnail/{subject}/{index}", response_class=Response)
async def get_thumbnail(subject: str, index: int, models: Models,
                        size: int = Query(DEFAULT_THUMBNAIL_SIZE, ge=MIN_THUMBNAIL_SIZE, le=MAX_THUMBNAIL_SIZE),
                        ) -> Response:
    """Small JPEG thumbnail (cached)."""
    data = await run_in_threadpool(models.dataset.thumbnail_jpeg, subject, index, size)
    return Response(data, media_type="image/jpeg", headers=CACHE_HEADERS)


@router.get("/face/{subject}/{index}", response_class=Response)
async def get_face(subject: str, index: int, models: Models) -> Response:
    """The stored 100x100 crop from output/faces_dataset.npz (PNG)."""
    data = await run_in_threadpool(models.dataset.face_png, subject, index)
    return Response(data, media_type="image/png", headers=CACHE_HEADERS)
