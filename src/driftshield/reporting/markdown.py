"""Markdown report generation for driftshield analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from driftshield.core.models import DriftReport


class MarkdownReporter:
    """Renders structured Markdown audit reports from DriftReport models."""

    def render(self, report: DriftReport) -> str:
        """Render complete Markdown document from DriftReport."""
        lines: list[str] = []

        # Title & Header
        lines.append("# 🛡️ DriftShield Data Distribution & Drift Report")
        lines.append("")
        lines.append(f"- **Timestamp**: `{report.timestamp.isoformat()}`")
        lines.append(f"- **Reference Dataset Rows**: `{report.reference_rows:,}`")
        lines.append(f"- **Current Dataset Rows**: `{report.current_rows:,}`")
        lines.append(
            f"- **Drifted Features Ratio**: `{report.drift_share * 100:.1f}%` ({len(report.drifted_features)} features)"
        )
        lines.append("")

        # Status Summary Callout
        if report.has_critical_drift:
            status_badge = "🔴 **CRITICAL DRIFT DETECTED**"
            status_msg = "Distribution shift exceeds critical safety thresholds. Immediate model retraining or data pipeline intervention required."
        elif report.has_drift:
            status_badge = "🟡 **DATA DRIFT DETECTED**"
            status_msg = "Statistically significant feature distribution drift detected exceeding alerting thresholds."
        else:
            status_badge = "🟢 **DISTRIBUTION STABLE (NO DRIFT)**"
            status_msg = (
                "All monitored feature distributions remain consistent with the reference baseline."
            )

        lines.append("## Executive Status")
        lines.append("")
        lines.append(f"> {status_badge}")
        lines.append(f"> {status_msg}")
        lines.append("")

        # Feature Summary Table
        lines.append("## Feature-Level Drift Summary")
        lines.append("")
        lines.append(
            "| Feature | Drift Detected | Severity | Primary Metric | Statistic | p-value |"
        )
        lines.append("|:---|:---:|:---:|:---|:---:|:---:|")

        if not report.feature_metrics:
            lines.append("| *No features evaluated* | - | - | - | - | - |")
        else:
            for feat_name, metric_list in report.feature_metrics.items():
                drift_flag = "⚠️ YES" if report.is_feature_drifted(feat_name) else "✅ NO"
                # Pick most severe metric
                top_metric = (
                    max(metric_list, key=lambda m: (m.severity != "none", m.statistic_value))
                    if metric_list
                    else None
                )
                if top_metric:
                    sev_str = top_metric.severity.value.upper()
                    m_name = top_metric.metric_name
                    stat_str = f"{top_metric.statistic_value:.4f}"
                    pval_str = (
                        f"{top_metric.p_value:.4e}" if top_metric.p_value is not None else "N/A"
                    )
                else:
                    sev_str, m_name, stat_str, pval_str = "NONE", "-", "-", "-"

                lines.append(
                    f"| `{feat_name}` | {drift_flag} | `{sev_str}` | `{m_name}` | {stat_str} | {pval_str} |"
                )

        lines.append("")

        # Multivariate Metric (if present)
        if report.multivariate_metric:
            mm = report.multivariate_metric
            lines.append("## Multivariate Drift Analysis (MMD)")
            lines.append("")
            lines.append(
                f"- **Kernel**: Gaussian RBF (Bandwidth $\\gamma$: `{mm.details.get('gamma', 1.0):.4f}`)"
            )
            lines.append(
                f"- **MMD Distance**: `{mm.statistic_value:.4f}` (Threshold: `{mm.threshold:.4f}`)"
            )
            if mm.p_value is not None:
                lines.append(f"- **Permutation Test p-value**: `{mm.p_value:.4e}`")
            lines.append(
                f"- **Drift Status**: `{'DRIFT DETECTED' if mm.drift_detected else 'STABLE'}`"
            )
            lines.append(f"- **Severity**: `{mm.severity.value.upper()}`")
            lines.append("")

        # Detailed Breakdown Section
        lines.append("## Detailed Metric Breakdown")
        lines.append("")
        for feat_name, metric_list in report.feature_metrics.items():
            lines.append(f"### Feature: `{feat_name}`")
            lines.append("")
            for m in metric_list:
                status_icon = "❌" if m.drift_detected else "✔️"
                lines.append(
                    f"- {status_icon} **{m.metric_name}**: value=`{m.statistic_value:.4f}`, threshold=`{m.threshold:.4f}`, severity=`{m.severity.value}`"
                )
                if m.p_value is not None:
                    lines.append(f"  - *p-value*: `{m.p_value:.4e}`")
            lines.append("")

        lines.append("---")
        lines.append(
            "*Report generated by [DriftShield](https://github.com/jashp144/driftshield).*"
        )
        return "\n".join(lines)
