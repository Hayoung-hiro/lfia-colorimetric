"""
CIELAB Color Space Analysis for Membrane Line Detection.

Each membrane has exactly 3 horizontal colored lines:
    - Line 1 (topmost): reference line
    - Line 2 (middle): test line
    - Line 3 (bottom): test line

DeltaE is calculated relative to Line 1 (no background region needed):
    - deltaE_line2_vs_line1 = mean per-pixel DeltaE of Line 2 vs Line 1 mean LAB
    - deltaE_line3_vs_line1 = mean per-pixel DeltaE of Line 3 vs Line 1 mean LAB
"""

import cv2
import numpy as np
from dataclasses import dataclass
from skimage.color import rgb2lab
from scipy.signal import find_peaks, peak_widths

from kit_spec import KitSpec, LFIA_STANDARD


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LineRegion:
    """A detected line/band on the membrane.

    ``status`` is mutated during validation (Step 2b) — starts as
    ``"OK"`` when the line is first detected and is overwritten when
    a downstream check (peak strength, central-band integrity) finds
    the band insufficient.  Values: ``"OK"``, ``"WIDE"``, ``"WEAK"``,
    ``"MISSING"``.
    """
    y_start: int
    y_end: int
    line_idx: int    # 0=top, 1=middle, 2=bottom
    label: str       # "Line1", "Line2", "Line3"
    status: str = "OK"


@dataclass
class AnalysisResult:
    """Result of CIELAB analysis for one membrane.

    ``status`` and ``line_statuses`` are derived from ``lines`` — a
    LineRegion carries its own status, and the overall status is the
    worst-priority value (MISSING > WIDE > WEAK > OK).
    """
    line1_mean_lab: tuple[float, float, float]  # Mean L*, a*, b* of Line 1
    line2_mean_lab: tuple[float, float, float]
    line3_mean_lab: tuple[float, float, float]
    deltaE_line2_vs_line1: float    # DeltaE between Line 2 and Line 1
    deltaE_line3_vs_line1: float    # DeltaE between Line 3 and Line 1
    deltaE_line2_vs_line1_std: float
    deltaE_line3_vs_line1_std: float
    lines: list[LineRegion]         # 3 detected line regions (with per-line status)
    intensity_profile: np.ndarray   # Chroma profile for visualization
    deltaE_image: np.ndarray        # Per-pixel DeltaE map (vs Line 1)
    lab_image: np.ndarray           # Full LAB image

    @property
    def line_statuses(self) -> list[str]:
        """Per-line status as parallel list (derived from ``lines``)."""
        return [ln.status for ln in self.lines]

    @property
    def status(self) -> str:
        """Overall status — worst-priority across lines.

        Priority: MISSING > WIDE > WEAK > OK.  Returned in the form
        ``"L{i}+L{j}_<KIND>"`` listing every line that hit the worst
        status (``"OK"`` if all lines are OK).
        """
        statuses = self.line_statuses
        for kind in ("MISSING", "WIDE", "WEAK"):
            flagged = [
                f"L{i + 1}" for i, s in enumerate(statuses) if s == kind
            ]
            if flagged:
                return f"{'+'.join(flagged)}_{kind}"
        return "OK"


# ---------------------------------------------------------------------------
# Step 1 - Intensity profile
# ---------------------------------------------------------------------------

CENTRAL_MARGIN = 0.20  # Use central 60% (20% margin each side) for LAB/ΔE


def _to_float64(img: np.ndarray) -> np.ndarray:
    """Normalize image to float64 in [0, 1] range."""
    img = img.astype(np.float64)
    return img / 255.0 if img.max() > 1.0 else img


def _central_x_range(w: int) -> tuple[int, int]:
    """Return (x_start, x_end) for the central columns."""
    margin = int(w * CENTRAL_MARGIN)
    x_start = max(0, margin)
    x_end = max(x_start + 5, w - margin)
    return x_start, x_end


def _central_y_range(line: 'LineRegion') -> tuple[int, int]:
    """Return (y_start, y_end) for the central rows of a line region."""
    line_h = line.y_end - line.y_start + 1
    y_margin = int(line_h * CENTRAL_MARGIN)
    y0 = line.y_start + y_margin
    y1 = line.y_end - y_margin + 1
    if y1 <= y0:
        y0, y1 = line.y_start, line.y_end + 1
    return y0, y1


# Membrane-pixel mask thresholds for chroma profile averaging.  When the
# crop touches the plastic frame (white, near-zero chroma), including
# those columns in the per-row mean dilutes band peaks and degrades peak
# detection.  We average chroma over membrane pixels only — pink/colored
# pixels with non-trivial saturation.  DeltaE is computed downstream
# from raw LAB so band colour is fully preserved.
MEMBRANE_SAT_MIN = 25
MEMBRANE_VAL_MIN = 80
MEMBRANE_VAL_MAX = 240


def compute_chroma_profile(strip_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute CIELAB chroma profile and return LAB image.

    Chroma = sqrt(a*^2 + b*^2) -- measures colorfulness.
    Colored lines have HIGH chroma, blank membrane has LOW chroma.

    The per-row mean is computed over membrane pixels only (excluding
    white plastic frame columns), which prevents the row mean from
    being diluted toward zero on rows where part of the crop touches
    the cassette frame.

    Parameters
    ----------
    strip_rgb : np.ndarray
        Cropped membrane image, shape (H, W, 3), dtype uint8 or float.

    Returns
    -------
    profile : np.ndarray
        1-D array of length H with mean membrane-pixel chroma per row.
    lab_image : np.ndarray
        CIELAB image, shape (H, W, 3). Returned to avoid recomputation.
    """
    lab = rgb2lab(_to_float64(strip_rgb))  # (H, W, 3)
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)

    # HSV mask: membrane pixels only (excludes white plastic columns)
    if strip_rgb.dtype != np.uint8:
        rgb_u8 = (
            (strip_rgb * 255).astype(np.uint8)
            if strip_rgb.max() <= 1.0
            else strip_rgb.astype(np.uint8)
        )
    else:
        rgb_u8 = strip_rgb
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV)
    is_membrane = (
        (hsv[:, :, 1] >= MEMBRANE_SAT_MIN)
        & (hsv[:, :, 2] >= MEMBRANE_VAL_MIN)
        & (hsv[:, :, 2] < MEMBRANE_VAL_MAX)
    )

    chroma_masked = np.where(is_membrane, chroma, 0.0)
    counts = is_membrane.sum(axis=1)
    profile = chroma_masked.sum(axis=1) / np.maximum(counts, 1)
    return profile, lab


# ---------------------------------------------------------------------------
# Step 2 - Line detection
# ---------------------------------------------------------------------------

def _smooth_profile(profile: np.ndarray, window: int = 11) -> np.ndarray:
    """Simple moving-average smoothing to suppress noise."""
    if window < 3 or len(profile) < window:
        return profile
    kernel = np.ones(window) / window
    # Use 'same' mode and mirror-pad to avoid edge artifacts
    padded = np.pad(profile, window // 2, mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[: len(profile)]


# Physical priors moved to ``kit_spec.KitSpec`` (band_line_fracs,
# band_gap_px_range, band_gap_ratio_range).  Measured on test_0508
# (n=129): inter-band spacing CV under 5 % within a kit; absolute
# Y positions vary slightly because of crop padding differences.

# Maximum per-peak deviation from its expected position, as a
# fraction of strip_height.  Necessary because spacing alone can be
# satisfied by a shifted triplet that includes a bottom shadow peak
# (eg. test_2_15min_C1 where shadow at y≈176 beats real L1≈48 in
# chroma sum).  Measured max deviation across 129 correct detections
# is ~15 % of strip_height; 0.20 leaves safety margin.
MAX_POSITION_DEV_FRAC = 0.20

# Per-line half-width cap.  Cassette-median half-width across the
# dataset ranges 3.9–8.7 px; we cap at 10 to absorb noise while
# preventing Line-3 shadow widening from inflating the band region.
MAX_HALF_WIDTH_PX = 10

# Fallback position-prior search windows (used only when spacing-
# based detection fails to find a valid triplet).
SEARCH_WINDOW_FRAC = 0.10
SEARCH_WINDOW_WIDE_FRAC = 0.15

# Peak-strength threshold for accepting a peak: peak chroma must
# rise this far above the profile floor (adaptive to image).
PEAK_STRENGTH_FRAC = 0.30

# Per-line relative-chroma threshold: a peak whose chroma is below
# this fraction of the strongest peak gets flagged WEAK in status.
RELATIVE_CHROMA_MIN = 0.40

# Central-band integrity thresholds.  A band can be detected by the
# row-mean chroma profile while the *central* rectangle (where Lab
# is averaged over) is dominated by bright membrane background —
# eg. when a cassette defect interrupts the band in the middle so
# chroma only survives at the row's left/right edges.  In that case
# the reported Lab is meaningless and the line must be reclassified
# MISSING.
#
# Two signals are required *jointly* because each alone over-flags:
#   (a) BAND_FRACTION_MIN — fraction of central pixels with L below
#       L_BAND_MAX must reach a floor; otherwise a uniformly weak
#       band (low chroma, mid-L across the whole region) also fails.
#   (b) L_SPREAD_MIN — column-wise L between p10 and p90 must span
#       at least this range; this distinguishes a "broken" band
#       (dark band columns + bright empty columns → high spread)
#       from a uniformly faint band (low spread).
# Measured on n=10 flagged cases vs user verdicts; the joint test
# captures all 3 real broken bands and rejects 6 of 8 weak-but-
# valid bands. The remaining 2 cases (F3, F6 in the audit) are
# statistically indistinguishable from real broken bands.
L_BAND_MAX = 50.0
BAND_FRACTION_MIN = 0.50
L_SPREAD_MIN = 30.0


def _peak_in_window(
    smoothed: np.ndarray,
    center: int,
    radius: int,
    accept_threshold: float,
) -> tuple[int, float] | None:
    """Return (peak_y, peak_value) within ``center ± radius`` if the
    in-window argmax exceeds ``accept_threshold``, otherwise ``None``."""
    h = len(smoothed)
    y0 = max(0, center - radius)
    y1 = min(h, center + radius + 1)
    if y1 - y0 < 3:
        return None
    window = smoothed[y0:y1]
    local_peak = y0 + int(np.argmax(window))
    if smoothed[local_peak] < accept_threshold:
        return None
    return local_peak, float(smoothed[local_peak])


def _select_triplet_by_spacing(
    peaks: np.ndarray,
    signal: np.ndarray,
    strip_h: int,
    band_line_fracs: tuple[float, float, float],
    band_gap_px_range: tuple[int, int],
    band_gap_ratio_range: tuple[float, float],
) -> tuple[int, int, int] | None:
    """Find the triplet of peaks satisfying both *spacing* (inter-peak
    gaps inside ``band_gap_px_range`` with plausible ratio) and
    *position* (each peak within ``MAX_POSITION_DEV_FRAC`` of its
    expected fraction of ``strip_h``).  Among qualifying triplets the
    one with the highest chroma sum wins.

    The position filter is essential because spacing alone admits
    shifted triplets that include bottom-shadow peaks; combining
    spacing + position rejects those while still accepting genuine
    cassette-padding variation.

    Returns ``None`` if no triplet satisfies both constraints.
    """
    if len(peaks) < 3:
        return None
    sorted_peaks = np.sort(peaks).astype(int)
    gap_min, gap_max = band_gap_px_range
    ratio_min, ratio_max = band_gap_ratio_range

    expected = [int(f * strip_h) for f in band_line_fracs]
    max_dev = int(strip_h * MAX_POSITION_DEV_FRAC)

    best: tuple[int, int, int] | None = None
    best_score = -1.0
    n = len(sorted_peaks)
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            gap12 = int(sorted_peaks[j] - sorted_peaks[i])
            if not (gap_min <= gap12 <= gap_max):
                continue
            for k in range(j + 1, n):
                gap23 = int(sorted_peaks[k] - sorted_peaks[j])
                if not (gap_min <= gap23 <= gap_max):
                    continue
                ratio = gap12 / gap23
                if not (ratio_min <= ratio <= ratio_max):
                    continue
                p1, p2, p3 = (
                    int(sorted_peaks[i]),
                    int(sorted_peaks[j]),
                    int(sorted_peaks[k]),
                )
                # Position check: each peak within max_dev of its
                # expected L1/L2/L3 position.
                if abs(p1 - expected[0]) > max_dev:
                    continue
                if abs(p2 - expected[1]) > max_dev:
                    continue
                if abs(p3 - expected[2]) > max_dev:
                    continue
                score = float(signal[p1] + signal[p2] + signal[p3])
                if score > best_score:
                    best_score = score
                    best = (p1, p2, p3)
    return best


def detect_lines(
    profile: np.ndarray,
    strip_height: int,
    *,
    kit: KitSpec = LFIA_STANDARD,
    min_line_width_frac: float = 0.02,
    max_line_width_frac: float = 0.20,
    smooth_window: int | None = None,
) -> list[LineRegion]:
    """Detect 3 bands using physical position priors + cassette-median width.

    Algorithm:
      1. Smooth the chroma profile.
      2. For each expected band position (L1/L2/L3, measured from the
         kit), search for the local argmax inside a narrow window.
      3. Accept the argmax as the band y-center iff its chroma value
         exceeds an adaptive threshold (median + 30 % of dynamic range).
      4. If the initial ±10 % window finds nothing strong enough, widen
         to ±15 % and retry once.
      5. Compute peak widths only for the found bands; assign every band
         a uniform half-width = median of the found widths (same kit →
         same physical band width; Line 3 shadow widening is capped).
      6. Missing bands fall back to a placeholder LineRegion centered on
         the expected position so downstream code is type-stable, but
         the per-line ``status`` reflects the failure.

    Returns
    -------
    list[LineRegion]
        Three LineRegion entries (Line1, Line2, Line3) in top-to-bottom
        order.  Each carries its own ``status``: ``"OK"`` (narrow window),
        ``"WIDE"`` (wide fallback), ``"WEAK"`` (chroma below relative
        threshold), or ``"MISSING"`` (no strong peak).  Downstream
        validators (``validate_central_band_integrity``) may overwrite
        the status in place.
    """
    if smooth_window is None:
        smooth_window = max(5, int(strip_height * 0.015) | 1)
    smoothed = _smooth_profile(profile, window=smooth_window)

    # Adaptive peak-strength threshold
    profile_min = float(smoothed.min())
    profile_max = float(smoothed.max())
    accept_threshold = profile_min + (profile_max - profile_min) * PEAK_STRENGTH_FRAC

    # Mask edge regions (top / bottom 10 %) so spurious edge peaks are
    # excluded from the candidate set.
    margin = int(strip_height * 0.10)
    central_min = float(smoothed[margin:strip_height - margin].min())
    masked_signal = smoothed.copy()
    masked_signal[:margin] = central_min
    masked_signal[strip_height - margin:] = central_min

    # Step A — candidate peaks above the adaptive threshold
    min_distance = max(3, int(strip_height * 0.06))
    peaks_raw, _ = find_peaks(
        masked_signal, distance=min_distance, prominence=1,
    )
    peaks = peaks_raw[smoothed[peaks_raw] >= accept_threshold]

    # Step B — spacing + position based triplet selection (preferred)
    triplet = _select_triplet_by_spacing(
        peaks, smoothed, strip_height,
        kit.band_line_fracs,
        kit.band_gap_px_range,
        kit.band_gap_ratio_range,
    )
    found_peaks: list[int | None] = []
    line_statuses: list[str] = ["OK", "OK", "OK"]

    if triplet is not None:
        found_peaks = [triplet[0], triplet[1], triplet[2]]
    else:
        # Step C — position-prior fallback when spacing selection fails
        narrow_r = int(strip_height * SEARCH_WINDOW_FRAC)
        wide_r = int(strip_height * SEARCH_WINDOW_WIDE_FRAC)
        for line_idx, frac in enumerate(kit.band_line_fracs):
            center = int(frac * strip_height)
            result = _peak_in_window(smoothed, center, narrow_r, accept_threshold)
            if result is not None:
                found_peaks.append(result[0])
                line_statuses[line_idx] = "WIDE"  # fallback path
                continue
            result = _peak_in_window(smoothed, center, wide_r, accept_threshold)
            if result is not None:
                found_peaks.append(result[0])
                line_statuses[line_idx] = "WIDE"
            else:
                found_peaks.append(None)
                line_statuses[line_idx] = "MISSING"

    # Relative-chroma check: flag a line as WEAK when its peak is far
    # below the strongest peak's chroma (e.g. faded control line).
    real_chromas = [
        float(smoothed[p]) for p in found_peaks if p is not None
    ]
    if real_chromas:
        max_chroma = max(real_chromas)
        weak_threshold = max_chroma * RELATIVE_CHROMA_MIN
        for i, peak_y in enumerate(found_peaks):
            if peak_y is None:
                continue
            if line_statuses[i] != "OK":
                continue  # don't overwrite WIDE/MISSING with WEAK
            if float(smoothed[peak_y]) < weak_threshold:
                line_statuses[i] = "WEAK"

    # Width computation with global cap (Issue #3 — Line 3 shadow does
    # not inflate the band region; same-kit bands share the cassette-
    # median half-width).
    real_peaks = np.array(
        [p for p in found_peaks if p is not None], dtype=int,
    )
    min_hw = max(3, int(strip_height * min_line_width_frac))
    if len(real_peaks) >= 1:
        widths, _, _, _ = peak_widths(
            smoothed, real_peaks, rel_height=0.5,  # tighter than 0.7
        )
        half_widths = widths / 2.0
        target_hw = int(np.clip(
            float(np.median(half_widths)), min_hw, MAX_HALF_WIDTH_PX,
        ))
    else:
        target_hw = max(min_hw, int(strip_height * 0.03))

    labels = ["Line1", "Line2", "Line3"]
    lines: list[LineRegion] = []
    for i, peak_y in enumerate(found_peaks):
        y_center = (
            peak_y if peak_y is not None
            else int(kit.band_line_fracs[i] * strip_height)
        )
        y_start = max(0, y_center - target_hw)
        y_end = min(strip_height - 1, y_center + target_hw)
        lines.append(LineRegion(
            y_start=y_start, y_end=y_end, line_idx=i, label=labels[i],
            status=line_statuses[i],
        ))

    return lines


# ---------------------------------------------------------------------------
# Step 3 - DeltaE calculation vs reference line
# ---------------------------------------------------------------------------

def calculate_deltaE_vs_reference(
    lab_image: np.ndarray,
    lines: list[LineRegion],
    reference_line_idx: int = 0,
) -> tuple[float, float, float, float, np.ndarray]:
    """Calculate DeltaE for each line relative to a reference line.

    Algorithm:
        1. Compute mean L*, a*, b* of the reference line (Line 1)
        2. For each pixel (i,j):
               DeltaE(i,j) = sqrt((L-L_ref)^2 + (A-A_ref)^2 + (B-B_ref)^2)
        3. Average DeltaE over Line 2 and Line 3 regions

    Parameters
    ----------
    lab_image : np.ndarray
        Pre-computed CIELAB image, shape (H, W, 3).
    lines : list[LineRegion]
        Three line regions (Line1, Line2, Line3) as returned by
        ``detect_lines``.
    reference_line_idx : int
        Index of the reference line (default 0 = Line 1).

    Returns
    -------
    deltaE_line2 : float
        Mean DeltaE of Line 2 vs reference.
    deltaE_line3 : float
        Mean DeltaE of Line 3 vs reference.
    deltaE_line2_std : float
        Std dev of DeltaE over Line 2 region.
    deltaE_line3_std : float
        Std dev of DeltaE over Line 3 region.
    deltaE_image : np.ndarray
        Per-pixel DeltaE map, shape (H, W).
    """
    h, w = lab_image.shape[:2]
    x_start, x_end = _central_x_range(w)

    # Reference line mean LAB (central region in both axes)
    ref_line = lines[reference_line_idx]
    ry0, ry1 = _central_y_range(ref_line)
    ref_patch = lab_image[ry0:ry1, x_start:x_end, :]
    L_ref = float(np.mean(ref_patch[:, :, 0]))
    A_ref = float(np.mean(ref_patch[:, :, 1]))
    B_ref = float(np.mean(ref_patch[:, :, 2]))

    # Per-pixel DeltaE over the entire image (for heatmap visualization)
    deltaE_image = np.sqrt(
        (lab_image[:, :, 0] - L_ref) ** 2
        + (lab_image[:, :, 1] - A_ref) ** 2
        + (lab_image[:, :, 2] - B_ref) ** 2
    )

    # Identify Line 2 and Line 3 (the non-reference lines)
    other_lines = [ln for ln in lines if ln.line_idx != reference_line_idx]
    other_lines.sort(key=lambda ln: ln.line_idx)  # ensure order

    line2 = other_lines[0]  # line_idx=1
    line3 = other_lines[1]  # line_idx=2

    # Extract DeltaE for Line 2 and Line 3 (central 60% in both axes)
    l2_y0, l2_y1 = _central_y_range(line2)
    l3_y0, l3_y1 = _central_y_range(line3)
    dE_line2 = deltaE_image[l2_y0:l2_y1, x_start:x_end]
    dE_line3 = deltaE_image[l3_y0:l3_y1, x_start:x_end]

    deltaE_line2 = float(np.nanmean(dE_line2)) if dE_line2.size > 0 else 0.0
    deltaE_line3 = float(np.nanmean(dE_line3)) if dE_line3.size > 0 else 0.0
    deltaE_line2_std = float(np.nanstd(dE_line2)) if dE_line2.size > 0 else 0.0
    deltaE_line3_std = float(np.nanstd(dE_line3)) if dE_line3.size > 0 else 0.0

    return deltaE_line2, deltaE_line3, deltaE_line2_std, deltaE_line3_std, deltaE_image


# ---------------------------------------------------------------------------
# Step 2b - Central-band integrity validation
# ---------------------------------------------------------------------------

def validate_central_band_integrity(
    lines: list[LineRegion],
    lab_image: np.ndarray,
) -> None:
    """Mutate ``lines[i].status`` to ``"MISSING"`` when the central
    rectangle (where Lab is averaged) is dominated by bright non-band
    pixels.

    Peak detection alone can pass a "broken" band whose chroma survives
    only at the row's left/right edges — edge chroma drags the row mean
    above threshold, but the central rectangle is empty and the reported
    DeltaE is invalid.  See the L_BAND_MAX / BAND_FRACTION_MIN /
    L_SPREAD_MIN docs for threshold derivation.

    Idempotent: lines already marked MISSING are left alone.
    """
    cx0, cx1 = _central_x_range(lab_image.shape[1])
    for ln in lines:
        if ln.status == "MISSING":
            continue
        cy0, cy1 = _central_y_range(ln)
        central_L = lab_image[cy0:cy1, cx0:cx1, 0]
        if central_L.size == 0:
            continue
        band_fraction = float(np.mean(central_L < L_BAND_MAX))
        col_L = central_L.mean(axis=0)
        L_spread = float(np.percentile(col_L, 90) - np.percentile(col_L, 10))
        if band_fraction < BAND_FRACTION_MIN and L_spread > L_SPREAD_MIN:
            ln.status = "MISSING"


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def analyze_membrane(
    membrane_rgb: np.ndarray,
    kit: KitSpec = LFIA_STANDARD,
) -> AnalysisResult:
    """Full analysis pipeline for a single membrane.

    Combines:
        1. Compute chroma profile + LAB image (single conversion)
        2. Detect 3 colored lines (peak detection + per-line status)
        2b. Central-band integrity validation (broken-band recheck)
        3. Calculate DeltaE vs Line 1 (reference)

    Parameters
    ----------
    membrane_rgb : np.ndarray
        Cropped membrane image, shape (H, W, 3). The membrane must be
        oriented with Line 1 (reference) near the top and Line 3 near
        the bottom.
    kit : KitSpec
        Kit-physical specification (band positions, gap ranges).
        Defaults to ``LFIA_STANDARD``.

    Returns
    -------
    AnalysisResult
        Dataclass containing per-line mean LAB, DeltaE values, detected
        lines (with per-line status), the chroma profile, the DeltaE
        image, and the LAB image.  Overall ``status`` is derived.
    """
    strip_height = membrane_rgb.shape[0]

    # Step 1: chroma profile (also returns pre-computed LAB image)
    profile, lab_image = compute_chroma_profile(membrane_rgb)

    # Step 2: detect 3 lines (position-prior search, cassette-median width)
    lines = detect_lines(profile, strip_height, kit=kit)

    # Step 2b: central-band integrity (overrides per-line status when
    # the central rectangle reveals a broken band hidden behind a
    # row-mean-elevated peak).
    validate_central_band_integrity(lines, lab_image)

    # Step 3: DeltaE vs Line 1 (reuses LAB -- no second conversion)
    (
        dE_line2,
        dE_line3,
        dE_line2_std,
        dE_line3_std,
        deltaE_image,
    ) = calculate_deltaE_vs_reference(lab_image, lines, reference_line_idx=0)

    # Compute mean LAB for each line (central region in both axes)
    h, w = membrane_rgb.shape[:2]
    cx_start, cx_end = _central_x_range(w)

    def _mean_lab(line: LineRegion) -> tuple[float, float, float]:
        cy0, cy1 = _central_y_range(line)
        patch = lab_image[cy0:cy1, cx_start:cx_end, :]
        return (
            float(np.mean(patch[:, :, 0])),
            float(np.mean(patch[:, :, 1])),
            float(np.mean(patch[:, :, 2])),
        )

    return AnalysisResult(
        line1_mean_lab=_mean_lab(lines[0]),
        line2_mean_lab=_mean_lab(lines[1]),
        line3_mean_lab=_mean_lab(lines[2]),
        deltaE_line2_vs_line1=dE_line2,
        deltaE_line3_vs_line1=dE_line3,
        deltaE_line2_vs_line1_std=dE_line2_std,
        deltaE_line3_vs_line1_std=dE_line3_std,
        lines=lines,
        intensity_profile=profile,
        deltaE_image=deltaE_image,
        lab_image=lab_image,
    )
