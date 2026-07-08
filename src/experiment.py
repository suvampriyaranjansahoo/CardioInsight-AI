"""Experiment tracking helpers for local reproducible runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from constants import REPORT_DIR
from utils import write_json


@dataclass
class ExperimentRun:
    """Lightweight local experiment record."""

    name: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ExperimentTracker:
    """Persist experiment metadata to JSON."""

    def __init__(self, directory: Path = REPORT_DIR / "experiments") -> None:
        self.directory = directory

    def log(self, run: ExperimentRun) -> Path:
        """Write an experiment run to disk."""

        path = self.directory / f"{run.name}_{run.created_at.replace(':', '-')}.json"
        write_json(run.__dict__, path)
        return path

