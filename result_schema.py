"""
Result Schema — per-membrane analysis record for CSV export.

``AnalysisRecord`` is the single source of truth for what one row in
the results CSV looks like.  Fields are split into:

- meta (source/cassette identity + cassette-detection metadata),
- analysis (per-line Lab + DeltaE values),
- status (overall + per-line band integrity),
- error (populated only when analysis failed).

All analysis fields are nullable so success and failure share one
shape (errors carry only the meta + error).  This matches R / pandas
NA semantics: one wide table, one row per membrane.

CSV writing iterates ``dataclasses.fields(AnalysisRecord)`` so a new
field added here propagates to the CSV automatically with no
hand-maintained column list.
"""

from __future__ import annotations

from dataclasses import dataclass


def _r4(x: float | None) -> float | None:
    """Round to 4 decimals; pass ``None`` through unchanged."""
    return None if x is None else round(x, 4)


@dataclass
class AnalysisRecord:
    """One row of the results CSV.

    For a successful analysis, every analysis/status field is populated
    and ``error`` is ``None``.  For a failed analysis, only meta and
    ``error`` are populated.
    """

    # ── Meta ──
    source_file: str
    cassette_idx: int
    membrane_label: str
    anchor_type: str | None = None
    confidence: str | None = None
    cassette_score: float | None = None

    # ── Lab means (central rectangle) ──
    line1_L: float | None = None
    line1_a: float | None = None
    line1_b: float | None = None
    line2_L: float | None = None
    line2_a: float | None = None
    line2_b: float | None = None
    line3_L: float | None = None
    line3_a: float | None = None
    line3_b: float | None = None

    # ── DeltaE (vs Line 1 reference) ──
    deltaE_L2vsL1: float | None = None
    deltaE_L2vsL1_std: float | None = None
    deltaE_L3vsL1: float | None = None
    deltaE_L3vsL1_std: float | None = None

    # ── Status ──
    status: str | None = None
    line1_status: str | None = None
    line2_status: str | None = None
    line3_status: str | None = None

    # ── Error (populated only on failure) ──
    error: str | None = None

    @classmethod
    def from_result(
        cls,
        result,
        source_file: str,
        cassette_idx: int,
        membrane_label: str,
        anchor_type: str | None = None,
        confidence: str | None = None,
        cassette_score: float | None = None,
    ) -> "AnalysisRecord":
        """Build a record from a successful ``band_analyzer.AnalysisResult``."""
        l1_L, l1_a, l1_b = result.line1_mean_lab
        l2_L, l2_a, l2_b = result.line2_mean_lab
        l3_L, l3_a, l3_b = result.line3_mean_lab
        s1, s2, s3 = result.line_statuses
        return cls(
            source_file=source_file,
            cassette_idx=cassette_idx,
            membrane_label=membrane_label,
            anchor_type=anchor_type,
            confidence=confidence,
            cassette_score=cassette_score,
            line1_L=_r4(l1_L), line1_a=_r4(l1_a), line1_b=_r4(l1_b),
            line2_L=_r4(l2_L), line2_a=_r4(l2_a), line2_b=_r4(l2_b),
            line3_L=_r4(l3_L), line3_a=_r4(l3_a), line3_b=_r4(l3_b),
            deltaE_L2vsL1=_r4(result.deltaE_line2_vs_line1),
            deltaE_L2vsL1_std=_r4(result.deltaE_line2_vs_line1_std),
            deltaE_L3vsL1=_r4(result.deltaE_line3_vs_line1),
            deltaE_L3vsL1_std=_r4(result.deltaE_line3_vs_line1_std),
            status=result.status,
            line1_status=s1,
            line2_status=s2,
            line3_status=s3,
        )

    @classmethod
    def from_error(
        cls,
        exc: BaseException,
        source_file: str,
        cassette_idx: int,
        membrane_label: str,
        anchor_type: str | None = None,
        confidence: str | None = None,
        cassette_score: float | None = None,
    ) -> "AnalysisRecord":
        """Build a record from an analysis failure."""
        return cls(
            source_file=source_file,
            cassette_idx=cassette_idx,
            membrane_label=membrane_label,
            anchor_type=anchor_type,
            confidence=confidence,
            cassette_score=cassette_score,
            error=str(exc),
        )

    @property
    def is_valid(self) -> bool:
        """Convenience check: record carries a finished analysis."""
        return self.error is None and self.deltaE_L2vsL1 is not None
