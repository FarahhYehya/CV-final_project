"""Image helpers: decode uploads, encode PNG/JPEG/data URLs, resize for display."""

from __future__ import annotations

import base64
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from backend.core.errors import InputError

FACE_SHAPE = (100, 100)
MAX_DISPLAY_SIDE = 960
JPEG_QUALITY = 85
PNG_DATA_URL_PREFIX = "data:image/png;base64,"


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Uploaded bytes -> RGB uint8 array; raises InputError if not an image."""
    if not data:
        raise InputError("Empty upload")
    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return _decode_with_pillow(data)


def _decode_with_pillow(data: bytes) -> np.ndarray:
    """Fallback decoder for formats OpenCV lacks (gif, ...)."""
    try:
        with Image.open(BytesIO(data)) as image:
            return np.asarray(image.convert("RGB"))
    except Exception as exc:  # any decoder failure is bad input
        raise InputError("Could not decode the uploaded file as an image") from exc


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    """RGB/gray array of any dtype -> uint8 in OpenCV channel order."""
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def _encode(img: np.ndarray, ext: str, params: list[int] | None = None) -> bytes:
    """Encode an RGB/gray array with OpenCV."""
    ok, buf = cv2.imencode(ext, _to_bgr_uint8(img), params or [])
    if not ok:
        raise RuntimeError(f"{ext} encoding failed")
    return buf.tobytes()


def encode_png(img: np.ndarray) -> bytes:
    """RGB/gray array -> PNG bytes."""
    return _encode(img, ".png")


def encode_jpeg(img: np.ndarray, quality: int = JPEG_QUALITY) -> bytes:
    """RGB/gray array -> JPEG bytes."""
    return _encode(img, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, quality])


def png_bytes_to_data_url(png: bytes) -> str:
    """PNG bytes -> 'data:image/png;base64,...'."""
    return PNG_DATA_URL_PREFIX + base64.b64encode(png).decode("ascii")


def png_data_url(img: np.ndarray) -> str:
    """RGB/gray array -> PNG data URL."""
    return png_bytes_to_data_url(encode_png(img))


def resize_to_side(img: np.ndarray, side: int) -> np.ndarray:
    """Scale so the longer side equals `side` (up or down)."""
    h, w = img.shape[:2]
    scale = side / float(max(h, w))
    size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def shrink_for_display(img: np.ndarray, max_side: int = MAX_DISPLAY_SIDE) -> np.ndarray:
    """Downscale big images so the longer side is at most `max_side`."""
    if max(img.shape[:2]) <= max_side:
        return img
    return resize_to_side(img, max_side)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """RGB -> single-channel uint8 (gray images are returned unchanged)."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    """Gray -> 3-channel RGB (RGB images are returned unchanged)."""
    if img.ndim == 3:
        return img
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)


def face_vector_to_uint8(vector: np.ndarray) -> np.ndarray:
    """Float face (100x100 or 10000 values) -> min-max scaled uint8 100x100."""
    face = np.asarray(vector, np.float32).reshape(FACE_SHAPE)
    return cv2.normalize(face, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def face_data_url(vector: np.ndarray) -> str:
    """Float face vector -> PNG data URL of the min-max scaled face."""
    return png_data_url(face_vector_to_uint8(vector))
