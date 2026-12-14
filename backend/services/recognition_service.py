"""Eigenface recognition: detect, project, rank the nearest training face of every person.

The unknown-person threshold is applied by the frontend on `distance`."""

from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np

from core.images import face_data_url
from core.timing import elapsed_ms
from schemas import Match, RecognitionFields, RecognizeResult, SourceInfo
from services.dataset_service import DatasetService, InputImage
from services.detection_service import DetectionService
from services.eigenspace import Eigenspace, relative_error
from services.face_store import FaceStore

N_WEIGHTS_SHOWN = 10
DISTANCE_DECIMALS = 4


@dataclass(frozen=True)
class RecognizeOptions:
    """Validated options of one recognition request."""

    grayscale: bool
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


def ground_truth(source: SourceInfo) -> dict[str, str]:
    """true_subject field: only dataset photos have a known identity."""
    return {"true_subject": source.subject} if source.subject else {}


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
            recognition = self._no_face(k, image.source)
        else:
            recognition = self._identify(detection.face, k, options.top_k, image.source)
        return RecognizeResult(**detection.fields.model_dump(),
                               **image.source.model_dump(exclude_unset=True),
                               **recognition.model_dump(exclude_unset=True))

    @staticmethod
    def _no_face(k: int, source: SourceInfo) -> RecognitionFields:
        """Recognition fields when no face was detected."""
        return RecognitionFields(
            k=k, predicted_subject=None, distance=None, top_matches=[], weights=[],
            reconstruction=None, reconstruction_error=None, **ground_truth(source))

    def _identify(self, face: np.ndarray, k: int, top_k: int, source: SourceInfo) -> RecognitionFields:
        """Rank the persons and build the reconstruction (the client applies the threshold)."""
        started = time.perf_counter()
        weights = self._eigen.project(face, k)
        hits = rank_classes(self._eigen.weight_distances(weights, k), self._eigen.train_labels)
        matches = [self._match(rank, hit) for rank, hit in enumerate(hits[:top_k], start=1)]
        reconstruction = self._eigen.reconstruct_weights(weights, k)
        return RecognitionFields(
            k=k, predicted_subject=matches[0].subject,
            distance=round(hits[0].distance, DISTANCE_DECIMALS),
            top_matches=matches, weights=[round(float(w), DISTANCE_DECIMALS) for w in weights[:N_WEIGHTS_SHOWN]],
            reconstruction=face_data_url(reconstruction),
            reconstruction_error=relative_error(reconstruction, face),
            recognition_ms=elapsed_ms(started),
            **ground_truth(source))

    def _match(self, rank: int, hit: ClassHit) -> Match:
        """Response entry for one ranked person."""
        stored = int(self._store.train_idx[hit.gallery_pos])
        return Match(rank=rank, subject=self._store.subject_of_label(hit.label),
                     distance=round(hit.distance, DISTANCE_DECIMALS), match_name=self._store.names[stored],
                     thumbnail=self._dataset.stored_face_data_url(stored))
