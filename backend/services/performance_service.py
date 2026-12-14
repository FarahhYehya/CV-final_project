"""Performance report (metrics.json), default recognition threshold, evaluation runs."""

from __future__ import annotations

import json
import logging
import os
from functools import partial
from pathlib import Path
from typing import Any

from config import Settings
from core.errors import ServiceUnavailableError
from core.json_safe import sanitize_non_finite
from schemas import EvalRunResponse, EvalStatusWithMetrics, Metrics, MetricsMeta
from services.evaluation_job import EvaluationJob, run_script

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


def read_json(path: Path) -> tuple[dict[str, Any], float] | None:
    """(parsed JSON, modification time) of a file, or None if it does not exist."""
    try:
        with path.open(encoding="utf-8") as fh:
            return json.load(fh), os.fstat(fh.fileno()).st_mtime
    except FileNotFoundError:
        return None


class PerformanceService:
    """Reads metrics.json and drives the background evaluation job."""

    def __init__(self, settings: Settings, job: EvaluationJob) -> None:
        """Settings are read on every call so path overrides take effect."""
        self._settings = settings
        self.job = job

    def metrics_available(self) -> bool:
        """True when metrics.json exists."""
        return self._settings.metrics_path.is_file()

    def _load_metrics(self) -> tuple[dict[str, Any], float]:
        """(metrics.json content, its mtime); 503 when missing or unreadable."""
        try:
            loaded = read_json(self._settings.metrics_path)
        except (ValueError, OSError) as exc:
            raise ServiceUnavailableError(
                f"metrics.json could not be read ({exc}) - run `python run_evaluation.py`") from exc
        if loaded is None:
            raise ServiceUnavailableError(METRICS_MISSING)
        return loaded

    def report(self) -> Metrics:
        """Sanitized metrics plus the _meta block."""
        metrics, modified = self._load_metrics()
        meta = MetricsMeta(path=project_relative(self._settings.metrics_path, self._settings.project_root),
                           modified=modified, evaluation=self.job.snapshot())
        return Metrics.model_validate({**sanitize_non_finite(metrics), "_meta": meta})

    def default_threshold(self) -> tuple[float | None, str]:
        """EER threshold from metrics.json, or (None, 'none') if unavailable."""
        try:
            value = self._load_metrics()[0].get("verification", {}).get("eer_threshold")
            if value is not None:
                return float(value), THRESHOLD_SOURCE_EER
        except ServiceUnavailableError as exc:  # missing / broken metrics must not break recognition
            if self.metrics_available():
                logger.warning("Ignoring unreadable metrics for the default threshold: %s", exc)
        except (AttributeError, TypeError, ValueError) as exc:
            logger.warning("Ignoring malformed metrics for the default threshold: %s", exc)
        return None, THRESHOLD_SOURCE_NONE

    def start_evaluation(self) -> EvalRunResponse:
        """Start run_evaluation.py in the background (503 if the script is missing)."""
        script = self._settings.eval_script
        if not script.is_file():
            raise ServiceUnavailableError(SCRIPT_MISSING)
        task = partial(run_script, script, self._settings.project_root, self._settings.eval_timeout_s,
                       self._settings.metrics_path)
        started = self.job.start(task)
        message = "evaluation started" if started else "evaluation already running"
        return EvalRunResponse(**self.job.snapshot().model_dump(), started=started, message=message)

    def status(self) -> EvalStatusWithMetrics:
        """Evaluation state plus metrics availability."""
        return EvalStatusWithMetrics(**self.job.snapshot().model_dump(), metrics_available=self.metrics_available())
