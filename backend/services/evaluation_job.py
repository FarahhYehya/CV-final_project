"""Thread-safe background job that runs run_evaluation.py and reports its status."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from core.timing import utc_now_iso
from schemas import EvalStatus

logger = logging.getLogger(__name__)

LOG_TAIL_CHARS = 4000
IDLE = EvalStatus(status="idle", started_at=None, finished_at=None, error=None, log_tail="")


def run_script(script: Path, cwd: Path, timeout_s: int, metrics_path: Path) -> str:
    """Run a Python script in a subprocess; return the output tail or raise on failure.

    CV_METRICS_PATH tells run_evaluation.py where to write metrics.json, so the
    API always serves the file the run just wrote."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", CV_METRICS_PATH=str(metrics_path))
    proc = subprocess.run([sys.executable, str(script)], check=False, cwd=cwd, capture_output=True,
                          text=True, timeout=timeout_s, env=env)
    tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-LOG_TAIL_CHARS:]
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} exited with code {proc.returncode}\n{tail}")
    return tail


class EvaluationJob:
    """At most one evaluation at a time; the status is replaced, never mutated."""

    def __init__(self) -> None:
        """Start idle."""
        self._lock = threading.Lock()
        self._status = IDLE

    def snapshot(self) -> EvalStatus:
        """Current status (callers must not modify it)."""
        with self._lock:
            return self._status

    def start(self, task: Callable[[], str]) -> bool:
        """Run task in a daemon thread; False if a run is already in progress."""
        with self._lock:
            if self._status.status == "running":
                return False
            self._status = EvalStatus(status="running", started_at=utc_now_iso(),
                                      finished_at=None, error=None, log_tail="")
            threading.Thread(target=self._run, args=(task,), name="evaluation", daemon=True).start()
        logger.info("Evaluation job started")
        return True

    def _run(self, task: Callable[[], str]) -> None:
        """Thread body: run the task and record the outcome."""
        try:
            tail = task()
        except Exception as exc:  # noqa: BLE001 - any failure is reported to the client
            logger.warning("Evaluation job failed: %s", exc)
            self._finish("error", error=str(exc)[-LOG_TAIL_CHARS:])
            return
        logger.info("Evaluation job finished")
        self._finish("done", log_tail=tail or "")

    def _finish(self, status: str, error: str | None = None, log_tail: str = "") -> None:
        """Store the final status."""
        with self._lock:
            self._status = self._status.model_copy(update={
                "status": status, "finished_at": utc_now_iso(), "error": error, "log_tail": log_tail})
