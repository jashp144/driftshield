"""JSON reporting and serialization utilities for DriftReport."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from driftshield.core.models import DriftReport


class JSONReporter:
    """Serializes and exports DriftReport instances to structured JSON files and strings."""

    def to_json(self, report: DriftReport, indent: int = 2) -> str:
        """Serialize DriftReport to formatted JSON string."""
        return report.model_dump_json(indent=indent)

    def to_dict(self, report: DriftReport) -> dict[str, Any]:
        """Convert DriftReport to pure Python dictionary."""
        return report.model_dump(mode="json")

    def save(self, report: DriftReport, file_path: str | Path, indent: int = 2) -> None:
        """Write DriftReport JSON to a filesystem path."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_json(report, indent=indent)
        path.write_text(content, encoding="utf-8")

    def load(self, file_path: str | Path) -> DriftReport:
        """Load and parse DriftReport from a JSON file."""
        path = Path(file_path)
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        return DriftReport.model_validate(data)
