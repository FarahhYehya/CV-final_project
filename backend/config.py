"""Backend settings: every path, limit and CORS origin in one place.

Environment overrides:
    CV_METRICS_PATH   alternative metrics.json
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


def _figure_dirs() -> list[tuple[str, Path]]:
    """(group, folder) pairs that hold the figure PNGs."""
    return [
        ("detection", OUTPUT_DIR / "figures"),
        ("pca", OUTPUT_DIR / "pca" / "figures"),
        ("evaluation", OUTPUT_DIR / "eval" / "figures"),
    ]


@dataclass
class Settings:
    """Runtime configuration; one instance lives on ``app.state.settings``."""

    project_root: Path = PROJECT_ROOT
    dataset_dir: Path = PROJECT_ROOT / "Georgia dataset"
    output_dir: Path = OUTPUT_DIR
    faces_npz: Path = OUTPUT_DIR / "faces_dataset.npz"
    model_npz: Path = OUTPUT_DIR / "pca" / "eigenface_model.npz"
    split_npz: Path = OUTPUT_DIR / "pca" / "split.npz"
    summary_txt: Path = OUTPUT_DIR / "pca" / "summary.txt"
    metrics_path: Path = OUTPUT_DIR / "eval" / "metrics.json"
    eval_script: Path = PROJECT_ROOT / "run_evaluation.py"
    eval_timeout_s: int = EVALUATION_TIMEOUT_S
    figure_dirs: list[tuple[str, Path]] = field(default_factory=_figure_dirs)
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * MEGABYTE
    cors_origins: list[str] = field(default_factory=list)

    @property
    def max_upload_mb(self) -> int:
        """Upload limit in whole megabytes (for error messages)."""
        return self.max_upload_bytes // MEGABYTE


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
