"""Looks for common mix faults and reports where they are, how strong they are and what would help."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from stemsight.schema import CritiqueReport, Finding, Scene, Severity, SkippedCheck

from .checks import CHECKS, Limits, Skip, Subject

__all__ = ["CHECKS", "Limits", "critique", "narrow"]

SEVERITIES: tuple[Severity, ...] = ("info", "warning", "error")
SILENT = 1e-5


def _known(checks: Sequence[str] | None) -> list[str]:
    if unknown := [c for c in checks or () if c not in CHECKS]:
        raise ValueError(f"unknown check {', '.join(unknown)}; choose from {', '.join(CHECKS)}")
    return [c for c in CHECKS if checks is None or c in checks]


def critique(
    scene: Scene,
    mix: np.ndarray,
    stems: Mapping[str, np.ndarray],
    checks: Sequence[str] | None = None,
    limits: Limits | None = None,
) -> CritiqueReport:
    """Run the checks on a (channels, frames) mix and its stems by track name.

    A check that cannot say anything is listed in `skipped_checks` with the reason, never passed over in silence.
    """
    subject = Subject(scene, mix, stems, limits or Limits())
    silent = not mix.size or float(np.max(np.abs(mix))) < SILENT
    findings: list[Finding] = []
    skipped: list[SkippedCheck] = []
    for name in _known(checks):
        try:
            if silent:
                raise Skip("the recording is silent")
            findings += CHECKS[name](subject)
        except Skip as e:
            skipped.append(SkippedCheck(check=name, reason=str(e)))
        except Exception as e:  # one broken check must not cost the others
            skipped.append(SkippedCheck(check=name, reason=f"the check failed: {type(e).__name__}: {e}"))
    findings.sort(key=lambda f: (-SEVERITIES.index(f.severity), f.start_sec, f.check))
    return CritiqueReport(project_id=scene.project_id, revision_id=scene.meta.revision_id, findings=findings, skipped_checks=skipped)


def narrow(
    report: CritiqueReport,
    checks: Sequence[str] | None = None,
    bar_start: int | None = None,
    bar_end: int | None = None,
    min_severity: Severity = "info",
) -> CritiqueReport:
    """The part of a report that concerns these checks, bars and severities."""
    wanted = _known(checks)
    first, last = bar_start if bar_start is not None else -1, bar_end if bar_end is not None else 10**9
    any_bar = bar_start is None and bar_end is None

    def fits(f: Finding) -> bool:
        there = any_bar or (f.bar_start is not None and f.bar_end is not None and f.bar_start <= last and f.bar_end >= first)
        return f.check in wanted and there and SEVERITIES.index(f.severity) >= SEVERITIES.index(min_severity)

    return report.model_copy(
        update={
            "findings": [f for f in report.findings if fits(f)],
            "skipped_checks": [s for s in report.skipped_checks if s.check in wanted],
        }
    )
