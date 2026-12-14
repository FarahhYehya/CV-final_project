"""POST /api/detect and POST /api/recognize (shared image-input dependency)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from starlette.concurrency import run_in_threadpool

from backend.dependencies import (
    get_detection_service,
    get_grayscale,
    get_input_image,
    get_recognition_service,
    get_recognize_options,
)
from backend.schemas import DetectResult, RecognizeResult
from backend.services.dataset_service import InputImage
from backend.services.detection_service import DetectionService
from backend.services.recognition_service import RecognitionService, RecognizeOptions

router = APIRouter(prefix="/api", tags=["detection"])

INPUT_DOC = ("Input: multipart `file=<image>` or `dataset_path=s05/03` (multipart, urlencoded, "
             "JSON body or query); a raw image body is accepted too.")


@router.post("/detect", response_model=DetectResult, response_model_exclude_unset=True, description=INPUT_DOC)
async def detect(service: Annotated[DetectionService, Depends(get_detection_service)],
                 grayscale: Annotated[bool, Depends(get_grayscale)],
                 image: Annotated[InputImage, Depends(get_input_image)]) -> DetectResult:
    """Detect the face in an uploaded or dataset photo."""
    return await run_in_threadpool(service.detect_input, image, grayscale)


@router.post("/recognize", response_model=RecognizeResult, response_model_exclude_unset=True,
             description=INPUT_DOC + " Options: threshold, no_threshold, top_k, k, grayscale.")
async def recognize(service: Annotated[RecognitionService, Depends(get_recognition_service)],
                    options: Annotated[RecognizeOptions, Depends(get_recognize_options)],
                    image: Annotated[InputImage, Depends(get_input_image)]) -> RecognizeResult:
    """Detect, then identify the person with the eigenface model."""
    return await run_in_threadpool(service.recognize, image, options)
