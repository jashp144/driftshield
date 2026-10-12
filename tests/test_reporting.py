"""Unit and integration tests for report generation and serialization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from driftshield.core.models import DriftReport
from driftshield.profilers.tabular import TabularDriftProfiler
from driftshield.reporting.json_reporter import JSONReporter
from driftshield.reporting.markdown import MarkdownReporter


@pytest.mark.unit
class TestReporting:
    def test_markdown_and_json_rendering(
        self,
        synthetic_baseline_data: pd.DataFrame,
        synthetic_drifted_target: pd.DataFrame,
        tmp_path: Path,
    ) -> None:
        profiler = TabularDriftProfiler(evaluate_multivariate=True)
        report: DriftReport = profiler.compute_drift(
            synthetic_baseline_data, synthetic_drifted_target
        )

        # Markdown rendering
        md_reporter = MarkdownReporter()
        md_text = md_reporter.render(report)

        assert "# 🛡️ DriftShield" in md_text
        assert "Feature-Level Drift Summary" in md_text
        assert "Multivariate Drift Analysis (MMD)" in md_text
        assert report.to_markdown() == md_text

        # JSON serialization and file persistence
        json_reporter = JSONReporter()
        json_str = json_reporter.to_json(report)
        assert '"reference_rows": 1000' in json_str

        out_path = tmp_path / "drift_report.json"
        json_reporter.save(report, out_path)
        assert out_path.exists()

        loaded_report = json_reporter.load(out_path)
        assert loaded_report.reference_rows == report.reference_rows
        assert loaded_report.has_drift == report.has_drift
        assert len(loaded_report.drifted_features) == len(report.drifted_features)

    def test_empty_report_markdown(self) -> None:
        empty_report = DriftReport()
        md_reporter = MarkdownReporter()
        rendered = md_reporter.render(empty_report)
        assert "DISTRIBUTION STABLE (NO DRIFT)" in rendered
        assert "*No features evaluated*" in rendered
