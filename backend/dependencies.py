"""FastAPI dependency providers for settings, services and the shared image input."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from starlette.concurrency import run_in_threadpool

from config import Settings
from core.errors import ServiceUnavailableError
from core.params import as_bool, as_optional_int, clamp
from core.uploads import ImageRequest, read_image_request
from services.container import ModelServices
from services.dataset_service import InputImage
from services.performance_service import PerformanceService
from services.recognition_service import RecognizeOptions

DEFAULT_TOP_K = 5
MAX_TOP_K = 50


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
        raise ServiceUnavailableError(f"Models not loaded: {request.app.state.load_error}")
    return models


Models = Annotated[ModelServices, Depends(get_models)]


async def get_image_request(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> ImageRequest:
    """Parsed body + query parameters of a detect/recognize request (parsed once)."""
    return await read_image_request(request, settings.max_upload_bytes)


ImageRequestDep = Annotated[ImageRequest, Depends(get_image_request)]


async def get_input_image(models: Models, form: ImageRequestDep) -> InputImage:
    """The uploaded or dataset image, decoded in the thread pool."""
    return await run_in_threadpool(models.dataset.resolve_input, form.upload, form.params.get("dataset_path"))


def get_grayscale(form: ImageRequestDep) -> bool:
    """'grayscale' option (default False)."""
    return as_bool(form.params.get("grayscale", False))


def get_recognize_options(form: ImageRequestDep, grayscale: Annotated[bool, Depends(get_grayscale)],
                          ) -> RecognizeOptions:
    """Validated recognition options."""
    top_k = as_optional_int(form.params.get("top_k"), "top_k", DEFAULT_TOP_K)
    return RecognizeOptions(grayscale=grayscale, top_k=clamp(top_k, 1, MAX_TOP_K),
                            k=as_optional_int(form.params.get("k"), "k", None))
