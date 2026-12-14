"""Face detection on one image, wrapping detector.process_image."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

import detector as face_detector
from align import FaceAligner
from core.images import (
    ensure_rgb,
    png_data_url,
    shrink_for_display,
    to_grayscale,
)
from core.params import as_optional_float
from core.timing import elapsed_ms
from schemas import Box, DetectionFields, DetectResult, ImageSize
from services.dataset_service import InputImage


@dataclass(frozen=True)
class Detection:
    """Detection response fields plus the normalized face vector (None if no face).
    `face` is the crop the recognizer expects: aligned when an aligner is loaded."""

    fields: DetectionFields
    face: np.ndarray | None


def _box(raw: dict[str, Any]) -> Box | None:
    """process_image box tuple -> Box (None when no face)."""
    if not raw["found"]:
        return None
    x, y, w, h = (int(v) for v in raw["box"])
    return Box(x=x, y=y, w=w, h=h)


class DetectionService:
    """Runs the shared FaceDetector; stateless apart from the read-only detector."""

    def __init__(self, detector: face_detector.FaceDetector, aligner: FaceAligner | None = None) -> None:
        """Keep the loaded detector and the optional aligner (align.py)."""
        self._detector = detector
        self._aligner = aligner

    def detect(self, img: np.ndarray, grayscale: bool) -> Detection:
        """Detect the face, optionally after converting the image to grayscale."""
        color_input = bool(face_detector.is_color(img))     # of the image as given, before conversion
        if grayscale:
            img = to_grayscale(img)
        started = time.perf_counter()
        raw = face_detector.process_image(img, detector=self._detector)
        fields = self._fields(img, raw, grayscale, color_input, elapsed_ms(started))
        return Detection(fields=fields, face=self._recognition_face(img, raw))

    def _recognition_face(self, img: np.ndarray, raw: dict[str, Any]) -> np.ndarray | None:
        """The crop for recognition: the detector's crop, re-cut from the
        aligned box when an aligner is loaded (the model was trained on aligned crops).
        The detection fields (box, annotated image, face thumbnail) stay the detector's own."""
        if not raw["found"]:
            return None
        if self._aligner is None:
            return raw["face"]
        gray = face_detector.to_gray(img)
        return face_detector.crop_face(gray, self._aligner.align_box(gray, raw["box"]))

    def detect_input(self, image: InputImage, grayscale: bool) -> DetectResult:
        """Full /api/detect response for a resolved input image."""
        fields = self.detect(image.pixels, grayscale).fields
        return DetectResult(**fields.model_dump(), **image.source.model_dump(exclude_unset=True))

    def _fields(self, img: np.ndarray, raw: dict[str, Any], grayscale: bool, color_input: bool,
                timing_ms: float) -> DetectionFields:
        """Turn the process_image output into response fields."""
        info = raw.get("info") or {}
        height, width = img.shape[:2]
        return DetectionFields(
            found=bool(raw["found"]),
            box=_box(raw),
            score=as_optional_float(info.get("score"), "score"),
            min_score=float(self._detector.min_score),
            method=info.get("method"),
            hog=as_optional_float(info.get("hog"), "hog"),
            ncc=as_optional_float(info.get("ncc"), "ncc"),
            n_skin_regions=int(info.get("n_skin_regions") or 0),
            grayscale=grayscale,
            color_input=color_input,
            image_size=ImageSize(width=int(width), height=int(height)),
            timing_ms=timing_ms,
            original=png_data_url(shrink_for_display(ensure_rgb(img))),
            annotated=png_data_url(shrink_for_display(raw["annotated"])),
            face=png_data_url(raw["face_vis"]) if raw["found"] else None,
        )
