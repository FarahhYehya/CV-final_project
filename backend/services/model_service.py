"""Eigenface model summary and reconstructions of stored face crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from backend.core.cache import LockedCache
from backend.core.errors import NotFoundError
from backend.core.images import FACE_SHAPE, face_data_url
from backend.core.paths import normalize_subject, photo_key
from backend.schemas import Eigenface, ModelInfo, Reconstruction, ReconstructionStep
from backend.services.dataset_service import DatasetService
from backend.services.eigenspace import Eigenspace, relative_error
from backend.services.face_store import FaceStore

EIGENFACES_SHOWN = 16
VARIANCE_LEVELS = (0.9, 0.95, 0.99)
RATIO_DECIMALS = 6
DEFAULT_RECONSTRUCTION_KS = [1, 5, 10, 25, 50, 100, 200, 300, 499]


def read_text(path: Path) -> str:
    """File content, or '' when the file does not exist."""
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def rounded(values: np.ndarray) -> list[float]:
    """Array -> list of floats rounded to RATIO_DECIMALS."""
    return [round(float(v), RATIO_DECIMALS) for v in values]


def k_for_variance(cumulative: np.ndarray) -> dict[str, int]:
    """Smallest k reaching each variance level, keyed by the level as string."""
    return {str(level): int(np.searchsorted(cumulative, level) + 1) for level in VARIANCE_LEVELS}


class ModelService:
    """Read-only questions about the eigenface model."""

    def __init__(self, eigen: Eigenspace, store: FaceStore, dataset: DatasetService, summary_path: Path) -> None:
        """Wire collaborators; the model summary is built lazily and cached."""
        self._eigen = eigen
        self._store = store
        self._dataset = dataset
        self._summary_path = summary_path
        self._cache: LockedCache[ModelInfo] = LockedCache()

    def info(self) -> ModelInfo:
        """Model summary (cached after the first call)."""
        return self._cache.get_or_compute("info", self._build_info)

    def _eigenfaces(self, ratio: np.ndarray) -> list[Eigenface]:
        """The first EIGENFACES_SHOWN eigenfaces as images."""
        return [Eigenface(index=i + 1, variance_ratio=round(float(ratio[i]), RATIO_DECIMALS),
                          image=face_data_url(self._eigen.eigenface(i)))
                for i in range(min(EIGENFACES_SHOWN, len(ratio)))]

    def _build_info(self) -> ModelInfo:
        """Compute the model summary."""
        ratio = self._eigen.explained_variance_ratio
        cumulative = np.cumsum(ratio)
        labels = self._eigen.train_labels
        return ModelInfo(
            k=self._eigen.model_k, skip=self._eigen.skip, n_components=len(ratio),
            n_train=len(labels), n_classes=len(np.unique(labels)), n_test=len(self._store.test_idx),
            face_shape=list(FACE_SHAPE),
            variance_at_k=round(float(cumulative[self._eigen.model_k - 1]), RATIO_DECIMALS),
            k_for_variance=k_for_variance(cumulative), explained_variance=rounded(ratio),
            cumulative_variance=rounded(cumulative), mean_face=face_data_url(self._eigen.mean_face),
            eigenfaces=self._eigenfaces(ratio), summary=read_text(self._summary_path))

    def _stored_index(self, subject: str, index: int) -> int:
        """Stored crop row; 404 if the photo or its crop is missing."""
        stored = self._store.stored_index(subject, index)
        if stored is not None:
            return stored
        self._dataset.photo_file(subject, index)
        raise NotFoundError(f"No stored face crop for {photo_key(subject, index)}")

    def _step(self, face: np.ndarray, k: int) -> ReconstructionStep:
        """Reconstruction of `face` with (clamped) k eigenfaces."""
        k = self._eigen.clamp_k(k)
        reconstruction = self._eigen.reconstruct(face, k)
        return ReconstructionStep(k=k, image=face_data_url(reconstruction),
                                  error=relative_error(reconstruction, face))

    def reconstruct_series(self, subject: str, index: int, ks: list[int]) -> Reconstruction:
        """Reconstructions of a stored crop for every k in ks."""
        stored = self._stored_index(subject, index)
        face = self._store.faces[stored].astype(np.float64).reshape(-1)
        return Reconstruction(
            subject=normalize_subject(subject), index=index, dataset_index=stored,
            in_training_set=stored in self._store.train_set,
            original=self._dataset.stored_face_data_url(stored),
            n_components=self._eigen.n_components, model_k=self._eigen.model_k,
            reconstructions=[self._step(face, k) for k in ks])
