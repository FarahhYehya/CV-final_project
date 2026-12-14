"""Backend settings: every path, limit and CORS origin in one place.

Environment overrides:
    CV_METRICS_PATH   alternative metrics.json (read by the API, written by run_evaluation.py)
    CV_CORS_ORIGINS   comma separated list of allowed origins
    CV_MAX_UPLOAD_MB  upload size limit in megabytes (default 10)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

MEGABYTE = 1024 * 1024
DEFAULT_MAX_UPLOAD_MB = 10
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:4173,http://127.0.0.1:4173"
)
EVALUATION_TIMEOUT_S = 60 * 60
PROJECT_ROOT = Path(__file__).resolve().parent   # this backend folder holds code, dataset and outputs
OUTPUT_DIR = PROJECT_ROOT / "output"


@dataclass
class Settings:
    """Runtime configuration; one instance lives on ``app.state.settings``."""

    project_root: Path = PROJECT_ROOT
    dataset_dir: Path = PROJECT_ROOT / "Georgia dataset"
    faces_npz: Path = OUTPUT_DIR / "faces_dataset.npz"                  # detector crops (Member 1)
    aligned_faces_npz: Path = OUTPUT_DIR / "pca" / "faces_aligned.npz"  # aligned crops (run_pca.py)
    aligner_npz: Path = OUTPUT_DIR / "pca" / "aligner.npz"              # align.FaceAligner template
    model_npz: Path = OUTPUT_DIR / "pca" / "eigenface_model.npz"
    split_npz: Path = OUTPUT_DIR / "pca" / "split.npz"
    metrics_path: Path = OUTPUT_DIR / "eval" / "metrics.json"
    eval_script: Path = PROJECT_ROOT / "run_evaluation.py"
    eval_timeout_s: int = EVALUATION_TIMEOUT_S
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * MEGABYTE
    cors_origins: list[str] = field(default_factory=list)

    def model_faces_npz(self) -> Path:
        """Crops the eigenface model was trained on: the aligned crops when
        run_pca.py aligned them, else the plain detector crops (--no-align)."""
        return self.aligned_faces_npz if self.aligned_faces_npz.is_file() else self.faces_npz

    def aligner_path(self) -> Path | None:
        """The aligner template, or None when the model uses unaligned crops."""
        return self.aligner_npz if self.aligner_npz.is_file() else None


def _split_origins(text: str) -> list[str]:
    """'a, b,,c' -> ['a', 'b', 'c']."""
    return [origin.strip() for origin in text.split(",") if origin.strip()]


def load_settings() -> Settings:
    """Build Settings from the defaults plus environment overrides."""
    settings = Settings(cors_origins=_split_origins(os.environ.get("CV_CORS_ORIGINS", DEFAULT_CORS_ORIGINS)))
    if os.environ.get("CV_METRICS_PATH"):
        settings.metrics_path = Path(os.environ["CV_METRICS_PATH"])
    if os.environ.get("CV_MAX_UPLOAD_MB"):
        settings.max_upload_bytes = int(os.environ["CV_MAX_UPLOAD_MB"]) * MEGABYTE
    return settings
