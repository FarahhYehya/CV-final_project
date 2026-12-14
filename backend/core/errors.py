"""Application exceptions and the FastAPI handler that maps them to HTTP errors."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class: an error with an HTTP status code and a client-facing message."""

    status_code: int = 500


class InputError(AppError, ValueError):
    """Bad or undecodable request input (HTTP 400)."""

    status_code = 400


class NotFoundError(AppError, LookupError):
    """Unknown dataset subject / photo / crop (HTTP 404)."""

    status_code = 404


class PayloadTooLargeError(AppError):
    """Request body or upload exceeds the size limit (HTTP 413)."""

    status_code = 413


class ServiceUnavailableError(AppError):
    """Models, metrics or the evaluation script are not available (HTTP 503)."""

    status_code = 503


async def app_error_handler(_: Request, exc: Exception) -> JSONResponse:
    """Render an AppError as ``{"detail": message}`` with its status code."""
    status = getattr(exc, "status_code", 500)
    if status >= 500 and status != 503:
        logger.error("Unhandled application error: %s", exc)
    return JSONResponse(status_code=status, content={"detail": str(exc)})


def register_error_handlers(app: FastAPI) -> None:
    """Install the AppError handler on the app."""
    app.add_exception_handler(AppError, app_error_handler)
