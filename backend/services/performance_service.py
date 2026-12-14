"""Performance report (metrics.json) and evaluation runs."""

from __future__ import annotations

import json
from functools import partial
from typing import Any

from config import Settings
from core.errors import ServiceUnavailableError
from core.json_safe import sanitize_non_finite
from schemas import EvalRunResponse, Metrics
from services.evaluation_job import EvaluationJob, run_script

METRICS_MISSING = ("Performance metrics not generated yet - run `python run_evaluation.py` "
                   "(or POST /api/performance/run)")
SCRIPT_MISSING = "run_evaluation.py not found in the project root - the evaluation module is not available yet"


class PerformanceService:
    """Reads metrics.json and drives the background evaluation job."""

    def __init__(self, settings: Settings, job: EvaluationJob) -> None:
        """Settings are read on every call so path overrides take effect."""
        self._settings = settings
        self.job = job

    def _load_metrics(self) -> dict[str, Any]:
        """metrics.json content; 503 when missing or unreadable."""
        try:
            with self._settings.metrics_path.open(encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError as exc:
            raise ServiceUnavailableError(METRICS_MISSING) from exc
        except (ValueError, OSError) as exc:
            raise ServiceUnavailableError(
                f"metrics.json could not be read ({exc}) - run `python run_evaluation.py`") from exc

    def report(self) -> Metrics:
        """Sanitized metrics.json content."""
        return Metrics.model_validate(sanitize_non_finite(self._load_metrics()))

    def start_evaluation(self) -> EvalRunResponse:
        """Start run_evaluation.py in the background (503 if the script is missing)."""
        script = self._settings.eval_script
        if not script.is_file():
            raise ServiceUnavailableError(SCRIPT_MISSING)
        started = self.job.start(partial(run_script, script, self._settings.project_root,
                                         self._settings.eval_timeout_s, self._settings.metrics_path))
        message = "evaluation started" if started else "evaluation already running"
        return EvalRunResponse(**self.job.snapshot().model_dump(), message=message)
