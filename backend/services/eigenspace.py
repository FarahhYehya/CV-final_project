"""Eigenface math on top of a loaded EigenfaceRecognizer (projection, reconstruction, distances)."""

from __future__ import annotations

import numpy as np

from pca_recognizer import EigenfaceRecognizer, pairwise_euclidean

ERROR_EPSILON = 1e-12
ERROR_DECIMALS = 4


def relative_error(reconstruction: np.ndarray, face: np.ndarray) -> float:
    """||reconstruction - face|| / ||face||, rounded."""
    flat = np.asarray(face, np.float64).reshape(-1)
    error = np.linalg.norm(reconstruction - flat) / (np.linalg.norm(flat) + ERROR_EPSILON)
    return round(float(error), ERROR_DECIMALS)


class Eigenspace:
    """Read-only view of the eigenface model with a variable number k of eigenfaces."""

    def __init__(self, recognizer: EigenfaceRecognizer) -> None:
        """Wrap a fitted / loaded recognizer."""
        self._rec = recognizer

    @property
    def model_k(self) -> int:
        """k chosen when the model was trained."""
        return int(self._rec.k_)

    @property
    def skip(self) -> int:
        """Number of leading eigenfaces skipped."""
        return int(self._rec.skip)

    @property
    def n_components(self) -> int:
        """Total number of eigenfaces."""
        return len(self._rec.eigenvalues_)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        """Variance share of every eigenface."""
        return self._rec.explained_variance_ratio_

    @property
    def mean_face(self) -> np.ndarray:
        """Mean training face vector."""
        return self._rec.mean_

    @property
    def train_labels(self) -> np.ndarray:
        """Label of every gallery (training) face."""
        return self._rec.train_labels_

    def eigenface(self, i: int) -> np.ndarray:
        """Eigenface number i (0-based, skip not applied)."""
        return self._rec.eigenfaces_[:, i]

    def clamp_k(self, k: int | None) -> int:
        """Requested k limited to [1, n_components - skip]; None -> model k."""
        if k is None:
            return self.model_k
        return int(min(max(int(k), 1), self.n_components - self.skip))

    def _basis(self, k: int) -> np.ndarray:
        """The k eigenfaces used for projection."""
        return self._rec.eigenfaces_[:, self.skip:self.skip + k]

    def project(self, face: np.ndarray, k: int) -> np.ndarray:
        """Face -> k projection weights."""
        centered = np.asarray(face, np.float64).reshape(-1) - self._rec.mean_
        return centered @ self._basis(k)

    def reconstruct(self, face: np.ndarray, k: int) -> np.ndarray:
        """Face -> its reconstruction from k eigenfaces."""
        return self._rec.mean_ + self.project(face, k) @ self._basis(k).T

    def gallery_distances(self, face: np.ndarray, k: int) -> np.ndarray:
        """Euclidean distance in k-dim face space to every gallery face."""
        weights = self.project(face, k)[None, :]
        gallery = self._rec.train_weights_[:, self.skip:self.skip + k]
        return pairwise_euclidean(weights, gallery)[0]
