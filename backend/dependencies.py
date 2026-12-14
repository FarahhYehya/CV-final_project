"""FastAPI dependency providers for settings, services and the shared image input."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, Request
from starlette.concurrency import run_in_threadpool

from backend.config import Settings
from backend.core.errors import ServiceUnavailableError
from backend.core.params import as_bool, as_optional_float, as_optional_int, clamp
from backend.core.uploads import ImageRequest, read_image_request
from backend.services.container import ModelServices
from backend.services.dataset_service import DatasetService, InputImage
from backend.services.detection_service import DetectionService
from backend.services.model_service import ModelService
from backend.services.performance_service import PerformanceService
from backend.services.recognition_service import RecognitionService, RecognizeOptions

DEFAULT_TOP_K = 5
MAX_TOP_K = 50
THRESHOLD_SOURCE_REQUEST = "request"
THRESHOLD_SOURCE_NONE = "none"


def get_settings(request: Request) -> Settings:
    """The app's Settings."""
    return request.app.state.settings


def get_performance_service(request: Request) -> PerformanceService:
    """Metrics / evaluation service (available even without models)."""
    return request.app.state.performance


def get_models(request: Request) -> ModelServices:
    """Loaded model services, or 503 with the load error."""
    models = request.app.state.models
    if models is None:
        raise ServiceUnavailableError(f"Models not loaded: {request.app.state.load_error or 'starting'}")
    return models


Models = Annotated[ModelServices, Depends(get_models)]


def get_dataset_service(models: Models) -> DatasetService:
    """Dataset service."""
    return models.dataset


def get_detection_service(models: Models) -> DetectionService:
    """Detection service."""
    return models.detection


def get_recognition_service(models: Models) -> RecognitionService:
    """Recognition service."""
    return models.recognition


def get_model_service(models: Models) -> ModelService:
    """Model service."""
    return models.model


async def get_image_request(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> ImageRequest:
    """Parsed body + query parameters of a detect/recognize request (parsed once)."""
    return await read_image_request(request, settings.max_upload_bytes)


ImageRequestDep = Annotated[ImageRequest, Depends(get_image_request)]


async def get_input_image(dataset: Annotated[DatasetService, Depends(get_dataset_service)],
                          form: ImageRequestDep) -> InputImage:
    """The uploaded or dataset image, decoded in the thread pool."""
    return await run_in_threadpool(dataset.resolve_input, form.upload, form.params.get("dataset_path"))


def get_grayscale(form: ImageRequestDep) -> bool:
    """'grayscale' option (default False)."""
    return as_bool(form.params.get("grayscale", False))


def resolve_threshold(params: dict[str, Any], performance: PerformanceService) -> tuple[float | None, str]:
    """Explicit threshold > disabled via no_threshold > default from metrics.json."""
    threshold = as_optional_float(params.get("threshold"), "threshold")
    if threshold is not None:
        return threshold, THRESHOLD_SOURCE_REQUEST
    if as_bool(params.get("no_threshold", False)):
        return None, THRESHOLD_SOURCE_NONE
    return performance.default_threshold()


def get_recognize_options(form: ImageRequestDep, grayscale: Annotated[bool, Depends(get_grayscale)],
                          performance: Annotated[PerformanceService, Depends(get_performance_service)],
                          ) -> RecognizeOptions:
    """Validated recognition options."""
    threshold, source = resolve_threshold(form.params, performance)
    top_k = as_optional_int(form.params.get("top_k"), "top_k", DEFAULT_TOP_K)
    return RecognizeOptions(grayscale=grayscale, threshold=threshold, threshold_source=source,
                            top_k=clamp(top_k, 1, MAX_TOP_K),
                            k=as_optional_int(form.params.get("k"), "k", None))
