"""Parse an image request body (multipart, urlencoded, JSON or raw image) with a size limit.

The limit is enforced while the body streams in: the ASGI ``receive`` channel
is wrapped and aborts with HTTP 413 as soon as too many bytes have arrived.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request, UploadFile
from starlette.types import Message

from backend.config import MEGABYTE
from backend.core.errors import InputError, PayloadTooLargeError

FORM_OVERHEAD_BYTES = 64 * 1024
FILE_FIELDS = ("file", "image", "upload")
FORM_TYPES = ("multipart/form-data", "application/x-www-form-urlencoded")
JSON_TYPE = "application/json"
OCTET_STREAM = "application/octet-stream"

ParsedBody = tuple[bytes | None, dict[str, Any]]


@dataclass(frozen=True)
class ImageRequest:
    """Uploaded image bytes (or None) plus all other parameters (query + body)."""

    upload: bytes | None = None
    params: dict[str, Any] = field(default_factory=dict)


def too_large(max_bytes: int) -> PayloadTooLargeError:
    """The 413 error used for every size violation."""
    return PayloadTooLargeError(f"Upload too large (max {max_bytes // MEGABYTE} MB)")


def media_type(request: Request) -> str:
    """'multipart/form-data; boundary=x' -> 'multipart/form-data'."""
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


def _check_declared_length(request: Request, limit: int, max_bytes: int) -> None:
    """Reject early when Content-Length already exceeds the limit."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large(max_bytes)


def size_limited_request(request: Request, max_bytes: int) -> Request:
    """Copy of the request whose body stream raises 413 once it exceeds the limit."""
    limit = max_bytes + FORM_OVERHEAD_BYTES
    _check_declared_length(request, limit, max_bytes)
    received = 0

    async def receive() -> Message:
        """Forward one ASGI message, counting body bytes."""
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > limit:
            raise too_large(max_bytes)
        return message

    return Request(request.scope, receive)


def is_image_media_type(content_type: str | None) -> bool:
    """True for image/*, application/octet-stream or a missing type."""
    ctype = (content_type or "").split(";")[0].strip().lower()
    return not ctype or ctype.startswith("image/") or ctype == OCTET_STREAM


async def _read_upload(upload: UploadFile, max_bytes: int) -> bytes | None:
    """Read one uploaded file part, validating its content type and size."""
    if not is_image_media_type(upload.content_type):
        raise InputError(f"Uploaded file must be an image (got {upload.content_type})")
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise too_large(max_bytes)
    return data or None


async def _first_upload(files: list[UploadFile], max_bytes: int) -> bytes | None:
    """Bytes of the first non-empty file part."""
    for upload in files:
        data = await _read_upload(upload, max_bytes)
        if data:
            return data
    return None


async def _parse_form(request: Request, max_bytes: int) -> ParsedBody:
    """multipart/form-data or urlencoded: first file field + text fields."""
    async with request.form() as form:
        items = form.multi_items()
        params: dict[str, Any] = {key: value for key, value in items if isinstance(value, str)}
        files = [value for key, value in items if not isinstance(value, str) and key in FILE_FIELDS]
        upload = await _first_upload(files, max_bytes)
    return upload, params


async def _read_body(request: Request, max_bytes: int) -> bytes:
    """Whole body, at most max_bytes."""
    body = await request.body()
    if len(body) > max_bytes:
        raise too_large(max_bytes)
    return body


async def _parse_json(request: Request, max_bytes: int) -> ParsedBody:
    """application/json object -> parameters (no upload)."""
    body = await _read_body(request, max_bytes)
    if not body.strip():
        return None, {}
    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise InputError("Invalid JSON body") from exc
    if not isinstance(data, dict):
        raise InputError("JSON body must be an object")
    return None, data


async def _parse_raw_image(request: Request, max_bytes: int) -> ParsedBody:
    """image/* or application/octet-stream body -> upload bytes."""
    body = await _read_body(request, max_bytes)
    return body or None, {}


BodyParser = Callable[[Request, int], Awaitable[ParsedBody]]


def _parser_for(ctype: str) -> BodyParser:
    """Pick the body parser for a media type; InputError if unsupported."""
    if ctype in FORM_TYPES:
        return _parse_form
    if ctype == JSON_TYPE:
        return _parse_json
    if is_image_media_type(ctype):
        return _parse_raw_image
    raise InputError(f"Unsupported content type {ctype!r} (use multipart/form-data, JSON or an image)")


async def read_image_request(request: Request, max_bytes: int) -> ImageRequest:
    """Query parameters overlaid with the parsed body (size-limited while streaming)."""
    params: dict[str, Any] = dict(request.query_params)
    ctype = media_type(request)
    if not ctype:
        return ImageRequest(None, params)
    parser = _parser_for(ctype)
    upload, body_params = await parser(size_limited_request(request, max_bytes), max_bytes)
    params.update(body_params)
    return ImageRequest(upload, params)
