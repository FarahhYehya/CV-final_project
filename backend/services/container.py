"""Loads the model artifacts once and wires the model-dependent services."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import detector as face_detector
from align import FaceAligner
from config import Settings
from services.dataset_service import DatasetService
from services.detection_service import DetectionService
from services.eigenspace import Eigenspace
from services.face_store import FaceStore, ensure_split_matches, load_face_store
from services.model_service import ModelService
from services.recognition_service import RecognitionService
from pca_recognizer import EigenfaceRecognizer

STAT_KEYS = ("load_seconds", "n_faces", "n_train", "n_test", "n_subjects", "k")


@dataclass(frozen=True)
class ModelServices:
    """Everything that needs the loaded models; read-only after construction."""

    store: FaceStore
    eigen: Eigenspace
    dataset: DatasetService
    detection: DetectionService
    recognition: RecognitionService
    model: ModelService
    load_seconds: float

    def stats(self) -> dict[str, Any]:
        """Counts reported by /api/health."""
        return {"load_seconds": round(self.load_seconds, 2), "n_faces": len(self.store.faces),
                "n_train": len(self.store.train_idx), "n_test": len(self.store.test_idx),
                "n_subjects": self.dataset.n_subjects, "k": self.eigen.model_k}


def model_stats(models: ModelServices | None) -> dict[str, Any]:
    """Health counts, all None while the models are not loaded."""
    return models.stats() if models is not None else dict.fromkeys(STAT_KEYS)


def load_model_services(settings: Settings) -> ModelServices:
    """Load detector, eigenface model, stored faces and split; build the services."""
    started = time.perf_counter()
    recognizer = EigenfaceRecognizer.load(str(settings.model_npz))
    store = load_face_store(settings.model_faces_npz(), settings.split_npz)
    ensure_split_matches(store, recognizer.train_labels_)
    eigen = Eigenspace(recognizer)
    dataset = DatasetService(settings.dataset_dir, store)
    aligner_path = settings.aligner_path()
    aligner = FaceAligner.load(aligner_path) if aligner_path is not None else None
    detection = DetectionService(face_detector.FaceDetector(), aligner)
    return ModelServices(
        store=store, eigen=eigen, dataset=dataset, detection=detection,
        recognition=RecognitionService(detection, eigen, store, dataset),
        model=ModelService(eigen, store, dataset),
        load_seconds=time.perf_counter() - started)
