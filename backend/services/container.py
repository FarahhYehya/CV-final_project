"""Loads the model artifacts once and wires the model-dependent services."""

from __future__ import annotations

import time
from dataclasses import dataclass

import detector as face_detector
from align import FaceAligner
from config import Settings
from services.dataset_service import DatasetService
from services.detection_service import DetectionService
from services.eigenspace import Eigenspace
from services.face_store import ensure_split_matches, load_face_store
from services.model_service import ModelService
from services.recognition_service import RecognitionService
from pca_recognizer import EigenfaceRecognizer

@dataclass(frozen=True)
class ModelServices:
    """Everything that needs the loaded models; read-only after construction."""

    dataset: DatasetService
    detection: DetectionService
    recognition: RecognitionService
    model: ModelService
    load_seconds: float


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
        dataset=dataset, detection=detection,
        recognition=RecognitionService(detection, eigen, store, dataset),
        model=ModelService(eigen, store, dataset),
        load_seconds=time.perf_counter() - started)
