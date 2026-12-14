"""Performance report (metrics.json), default recognition threshold, evaluation runs."""

from __future__ import annotations

import json
import logging
from functools import partial
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.core.errors import ServiceUnavailableError
from backend.core.json_safe import sanitize_non_finite
from backend.schemas import EvalRunResponse, EvalStatusWithMetrics, Metrics, MetricsMeta
from backend.services.evaluation_job import EvaluationJob, run_script

logger = logging.getLogger(__name__)

METRICS_MISSING = ("Performance metrics not generated yet - run `python run_evaluation.py` "
                   "(or POST /api/performance/run)")
SCRIPT_MISSING = "run_evaluation.py not found in the project root - the evaluation module is not available yet"
THRESHOLD_SOURCE_EER = "eer_threshold"
THRESHOLD_SOURCE_NONE = "none"


def project_relative(path: Path, root: Path) -> str:
    """Path relative to the project root with '/' separators (absolute if outside)."""
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def read_json(path: Path) -> dict[str, Any] | None:
    """Parsed JSON file, or None if it does not exist."""
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


class PerformanceService:
    """Reads metrics.json and drives the background evaluation job."""

    def __init__(self, settings: Settings, job: EvaluationJob) -> None:
        """Settings are read on every call so path overrides take effect."""
        self._settings = settings
        self.job = job

    def metrics_available(self) -> bool:
        """True when metrics.json exists."""
        return self._settings.metrics_path.is_file()

    def _load_metrics(self) -> dict[str, Any]:
        """metrics.json content; 503 when missing or unreadable."""
        try:
            metrics = read_json(self._settings.metrics_path)
        except (json.JSONDecodeError, OSError) as exc:
            raise ServiceUnavailableError(
                f"metrics.json could not be read ({exc}) - run `python run_evaluation.py`") from exc
        if metrics is None:
            raise ServiceUnavailableError(METRICS_MISSING)
        return metrics

    def report(self) -> Metrics:
        """Sanitized metrics plus the _meta block."""
        metrics = sanitize_non_finite(self._load_metrics())
        path = self._settings.metrics_path
        meta = MetricsMeta(path=project_relative(path, self._settings.project_root),
                           modified=path.stat().st_mtime, evaluation=self.job.snapshot())
        return Metrics.model_validate({**metrics, "_meta": meta})

    def default_threshold(self) -> tuple[float | None, str]:
        """EER threshold from metrics.json, or (None, 'none') if unavailable."""
        try:
            value = (read_json(self._settings.metrics_path) or {}).get("verification", {}).get("eer_threshold")
            if value is not None:
                return float(value), THRESHOLD_SOURCE_EER
        except Exception as exc:  # noqa: BLE001 - a broken metrics file must not break recognition
            logger.warning("Ignoring unreadable metrics for the default threshold: %s", exc)
        return None, THRESHOLD_SOURCE_NONE

    def start_evaluation(self) -> EvalRunResponse:
        """Start run_evaluation.py in the background (503 if the script is missing)."""
        script = self._settings.eval_script
        if not script.is_file():
            raise ServiceUnavailableError(SCRIPT_MISSING)
        task = partial(run_script, script, self._settings.project_root, self._settings.eval_timeout_s)
        started = self.job.start(task)
        message = "evaluation started" if started else "evaluation already running"
        return EvalRunResponse(**self.job.snapshot().model_dump(), started=started, message=message)

    def status(self) -> EvalStatusWithMetrics:
        """Evaluation state plus metrics availability."""
        return EvalStatusWithMetrics(**self.job.snapshot().model_dump(), metrics_available=self.metrics_available())
