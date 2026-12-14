"""Eigenface recognition: detect, project, rank the nearest training face of every person."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.core.images import face_data_url
from backend.core.timing import elapsed_ms
from backend.schemas import Match, RecognitionFields, RecognizeResult, SourceInfo
from backend.services.dataset_service import DatasetService, InputImage
from backend.services.detection_service import DetectionService
from backend.services.eigenspace import Eigenspace, relative_error
from backend.services.face_store import FaceStore

N_WEIGHTS_SHOWN = 10
DISTANCE_DECIMALS = 4


@dataclass(frozen=True)
class RecognizeOptions:
    """Validated options of one recognition request."""

    grayscale: bool
    threshold: float | None
    threshold_source: str
    top_k: int
    k: int | None


@dataclass(frozen=True, order=True)
class ClassHit:
    """Nearest gallery face of one class (sorts by distance first)."""

    distance: float
    label: int
    gallery_pos: int


def rank_classes(distances: np.ndarray, labels: np.ndarray) -> list[ClassHit]:
    """Nearest gallery face per class, sorted by distance."""
    hits = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        best = int(members[np.argmin(distances[members])])
        hits.append(ClassHit(float(distances[best]), int(label), best))
    return sorted(hits)


def ground_truth(source: SourceInfo, predicted: str | None, unknown: bool | None) -> dict[str, Any]:
    """true_subject / correct fields: only dataset photos have a known identity."""
    if not source.subject:
        return {"correct": None}
    correct = None if predicted is None else bool(not unknown and predicted == source.subject)
    return {"true_subject": source.subject, "correct": correct}


def is_accepted(distance: float, threshold: float | None) -> bool:
    """A match is accepted when there is no threshold or it is within it."""
    return threshold is None or distance <= threshold


class RecognitionService:
    """Combines detection and the eigenspace to identify the person in an image."""

    def __init__(self, detection: DetectionService, eigen: Eigenspace,
                 store: FaceStore, dataset: DatasetService) -> None:
        """Wire the collaborating services."""
        self._detection = detection
        self._eigen = eigen
        self._store = store
        self._dataset = dataset

    def recognize(self, image: InputImage, options: RecognizeOptions) -> RecognizeResult:
        """Full /api/recognize response for a resolved input image."""
        detection = self._detection.detect(image.pixels, options.grayscale)
        k = self._eigen.clamp_k(options.k)
        if detection.face is None:
            recognition = self._no_face(k, options, image.source)
        else:
            recognition = self._identify(detection.face, k, options, image.source)
        return RecognizeResult(**detection.fields.model_dump(),
                               **image.source.model_dump(exclude_unset=True),
                               **recognition.model_dump(exclude_unset=True))

    @staticmethod
    def _no_face(k: int, options: RecognizeOptions, source: SourceInfo) -> RecognitionFields:
        """Recognition fields when no face was detected."""
        return RecognitionFields(
            k=k, threshold=options.threshold, threshold_source=options.threshold_source,
            predicted_label=None, predicted_subject=None, distance=None, unknown=None,
            top_matches=[], weights=[], reconstruction=None, reconstruction_error=None,
            **ground_truth(source, None, None))

    def _identify(self, face: np.ndarray, k: int, options: RecognizeOptions,
                  source: SourceInfo) -> RecognitionFields:
        """Rank the persons, decide unknown, and build the reconstruction."""
        started = time.perf_counter()
        hits = rank_classes(self._eigen.gallery_distances(face, k), self._eigen.train_labels)
        matches = [self._match(rank, hit, options.threshold)
                   for rank, hit in enumerate(hits[:options.top_k], start=1)]
        unknown = not is_accepted(hits[0].distance, options.threshold)
        reconstruction = self._eigen.reconstruct(face, k)
        weights = self._eigen.project(face, k)[:N_WEIGHTS_SHOWN]
        return RecognitionFields(
            k=k, threshold=options.threshold, threshold_source=options.threshold_source,
            predicted_label=hits[0].label, predicted_subject=matches[0].subject,
            distance=round(hits[0].distance, DISTANCE_DECIMALS), unknown=unknown,
            top_matches=matches, weights=[round(float(w), DISTANCE_DECIMALS) for w in weights],
            reconstruction=face_data_url(reconstruction),
            reconstruction_error=relative_error(reconstruction, face),
            recognition_ms=elapsed_ms(started),
            **ground_truth(source, matches[0].subject, unknown))

    def _match(self, rank: int, hit: ClassHit, threshold: float | None) -> Match:
        """Response entry for one ranked person."""
        stored = int(self._store.train_idx[hit.gallery_pos])
        return Match(rank=rank, label=hit.label, subject=self._store.subject_of_label(hit.label),
                     distance=round(hit.distance, DISTANCE_DECIMALS), match_name=self._store.names[stored],
                     dataset_index=stored, accepted=is_accepted(hit.distance, threshold),
                     thumbnail=self._dataset.stored_face_data_url(stored))
