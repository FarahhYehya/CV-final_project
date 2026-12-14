"""Eigenface model summary and reconstructions of stored face crops."""

from __future__ import annotations

import numpy as np

from core.cache import LockedCache
from core.images import FACE_SHAPE, face_data_url
from core.paths import normalize_subject
from pca_recognizer import k_for_variance
from schemas import Eigenface, ModelInfo, Reconstruction, ReconstructionStep
from services.dataset_service import DatasetService
from services.eigenspace import Eigenspace, relative_error
from services.face_store import FaceStore

EIGENFACES_SHOWN = 16
VARIANCE_LEVELS = (0.9, 0.95, 0.99)
RATIO_DECIMALS = 6
DEFAULT_RECONSTRUCTION_KS = [1, 5, 10, 25, 50, 100, 200, 300, 499]


def rounded(values: np.ndarray) -> list[float]:
    """Array -> list of floats rounded to RATIO_DECIMALS."""
    return [round(float(v), RATIO_DECIMALS) for v in values]


class ModelService:
    """Read-only questions about the eigenface model."""

    def __init__(self, eigen: Eigenspace, store: FaceStore, dataset: DatasetService) -> None:
        """Wire collaborators; the model info is built lazily and cached."""
        self._eigen = eigen
        self._store = store
        self._dataset = dataset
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
            k_for_variance={str(level): k_for_variance(ratio, level) for level in VARIANCE_LEVELS},
            explained_variance=rounded(ratio),
            cumulative_variance=rounded(cumulative), mean_face=face_data_url(self._eigen.mean_face),
            eigenfaces=self._eigenfaces(ratio))

    def _step(self, face: np.ndarray, k: int) -> ReconstructionStep:
        """Reconstruction of `face` with (clamped) k eigenfaces."""
        k = self._eigen.clamp_k(k)
        reconstruction = self._eigen.reconstruct(face, k)
        return ReconstructionStep(k=k, image=face_data_url(reconstruction),
                                  error=relative_error(reconstruction, face))

    def reconstruct_series(self, subject: str, index: int, ks: list[int]) -> Reconstruction:
        """Reconstructions of a stored crop for every k in ks."""
        stored = self._dataset.require_stored(subject, index)
        face = self._store.faces[stored]
        return Reconstruction(
            subject=normalize_subject(subject), index=index, dataset_index=stored,
            in_training_set=stored in self._store.train_set,
            original=self._dataset.stored_face_data_url(stored),
            n_components=self._eigen.n_components, model_k=self._eigen.model_k,
            reconstructions=[self._step(face, k) for k in ks])
