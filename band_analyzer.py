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

import numpy as np
from dataclasses import dataclass
from skimage.color import rgb2lab
from scipy.signal import find_peaks, peak_widths


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LineRegion:
    """A detected line/band on the membrane."""
    y_start: int
    y_end: int
    line_idx: int    # 0=top, 1=middle, 2=bottom
    label: str       # "Line1", "Line2", "Line3"


@dataclass
class AnalysisResult:
    """Result of CIELAB analysis for one membrane."""
    line1_mean_lab: tuple[float, float, float]  # Mean L*, a*, b* of Line 1
    line2_mean_lab: tuple[float, float, float]
    line3_mean_lab: tuple[float, float, float]
    deltaE_line2_vs_line1: float    # DeltaE between Line 2 and Line 1
    deltaE_line3_vs_line1: float    # DeltaE between Line 3 and Line 1
    deltaE_line2_vs_line1_std: float
    deltaE_line3_vs_line1_std: float
    lines: list[LineRegion]         # 3 detected line regions
    intensity_profile: np.ndarray   # Chroma profile for visualization
    deltaE_image: np.ndarray        # Per-pixel DeltaE map (vs Line 1)
    lab_image: np.ndarray           # Full LAB image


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


def compute_chroma_profile(strip_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute CIELAB chroma profile and return LAB image.

    Chroma = sqrt(a*^2 + b*^2) -- measures colorfulness.
    Colored lines have HIGH chroma, blank membrane has LOW chroma.

    Parameters
    ----------
    strip_rgb : np.ndarray
        Cropped membrane image, shape (H, W, 3), dtype uint8 or float.

    Returns
    -------
    profile : np.ndarray
        1-D array of length H with mean chroma per row.
    lab_image : np.ndarray
        CIELAB image, shape (H, W, 3). Returned to avoid recomputation.
    """
    lab = rgb2lab(_to_float64(strip_rgb))  # (H, W, 3)
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)
    profile = np.mean(chroma, axis=1)  # average across columns -> (H,)
    return profile, lab


# ---------------------------------------------------------------------------
# Step 2 - Line detection
# ---------------------------------------------------------------------------

def _select_evenly_spaced_triplet(
    peaks: np.ndarray,
    scores: np.ndarray,
    spacing_weight: float = 0.6,
    max_span: int | None = None,
) -> list[int]:
    """Select 3 peaks that balance even spacing with high score.

    Real LFIA bands are roughly equally spaced (~40px gaps). Lane marks
    and sample-pad artifacts break this pattern. By preferring evenly-
    spaced triplets we naturally exclude such false peaks.
    """
    from itertools import combinations

    if len(peaks) <= 3:
        return sorted(peaks[:3].tolist())

    score_max = float(np.max(scores)) if np.max(scores) > 0 else 1.0
    best_triplet = None
    best_quality = -1.0

    for combo in combinations(range(len(peaks)), 3):
        p0, p1, p2 = peaks[combo[0]], peaks[combo[1]], peaks[combo[2]]
        gap1 = p1 - p0
        gap2 = p2 - p1
        if gap1 <= 0 or gap2 <= 0:
            continue
        spacing_score = min(gap1, gap2) / max(gap1, gap2)
        span_factor = 1.0
        if max_span is not None:
            span = p2 - p0
            if span > max_span:
                span_factor = max_span / span
        chroma_score = sum(scores[i] for i in combo) / (3 * score_max)
        quality = (spacing_weight * spacing_score * span_factor
                   + (1 - spacing_weight) * chroma_score)
        if quality > best_quality:
            best_quality = quality
            best_triplet = sorted([int(p0), int(p1), int(p2)])

    return best_triplet if best_triplet else sorted(peaks[:3].tolist())


def _smooth_profile(profile: np.ndarray, window: int = 11) -> np.ndarray:
    """Simple moving-average smoothing to suppress noise."""
    if window < 3 or len(profile) < window:
        return profile
    kernel = np.ones(window) / window
    # Use 'same' mode and mirror-pad to avoid edge artifacts
    padded = np.pad(profile, window // 2, mode="reflect")
    smoothed = np.convolve(padded, kernel, mode="valid")
    return smoothed[: len(profile)]


def detect_lines(
    profile: np.ndarray,
    strip_height: int,
    *,
    min_line_width_frac: float = 0.02,
    max_line_width_frac: float = 0.20,
    smooth_window: int | None = None,
) -> list[LineRegion]:
    """Detect exactly 3 colored lines from the chroma profile.

    Strategy:
    1. Smooth the chroma profile
    2. Find peaks (colored lines = high chroma peaks)
    3. Select the 3 most prominent peaks
    4. Determine line boundaries using peak_widths
    5. Label as Line1 (top), Line2 (middle), Line3 (bottom)

    If fewer than 3 peaks found, use adaptive fallback.
    Lines should be in the central 80% of the strip (avoid edges).

    Parameters
    ----------
    profile : np.ndarray
        1-D chroma profile of length *strip_height*.
    strip_height : int
        Number of pixel rows in the membrane (== len(profile)).
    min_line_width_frac : float
        Minimum line half-width as fraction of strip height.
    max_line_width_frac : float
        Maximum line half-width as fraction of strip height.
    smooth_window : int or None
        Moving-average window for smoothing. ``None`` selects an
        automatic value based on strip height.

    Returns
    -------
    lines : list[LineRegion]
        Three ``LineRegion`` entries: Line1 (top), Line2 (middle),
        Line3 (bottom).

    Raises
    ------
    ValueError
        If fewer than three lines can be identified.
    """
    if smooth_window is None:
        # Adaptive: ~1-2% of strip height, but at least 5 and odd
        smooth_window = max(5, int(strip_height * 0.015) | 1)

    smoothed = _smooth_profile(profile, window=smooth_window)

    # Focus on the central 80% to avoid edge artifacts
    margin = int(strip_height * 0.10)
    central_start = margin
    central_end = strip_height - margin

    # Mask edge regions by setting them to the minimum value
    signal = smoothed.copy()
    signal[:central_start] = signal[central_start:central_end].min()
    signal[central_end:] = signal[central_start:central_end].min()

    # --- Adaptive peak detection with fallback ---
    min_distance = max(3, int(strip_height * 0.06))

    # Try progressively less stringent prominence thresholds
    prominence_fracs = [0.10, 0.05, 0.02, 0.01, 0.005]
    sig_range = signal.max() - signal.min()
    peaks = np.array([], dtype=int)

    for frac in prominence_fracs:
        min_prominence = sig_range * frac
        peaks, properties = find_peaks(
            signal,
            distance=min_distance,
            prominence=min_prominence,
        )
        # Filter peaks to central region
        peaks = peaks[
            (peaks >= central_start) & (peaks < central_end)
        ]
        if len(peaks) >= 3:
            break

    if len(peaks) < 3:
        # Fallback: pick the 3 highest chroma points in the central region
        central_signal = signal[central_start:central_end]
        sorted_idx = np.argsort(central_signal)[::-1] + central_start
        selected = [sorted_idx[0]]
        for idx in sorted_idx[1:]:
            if all(abs(int(idx) - int(s)) >= min_distance for s in selected):
                selected.append(idx)
            if len(selected) == 3:
                break
        if len(selected) < 3:
            raise ValueError(
                "Could not detect 3 line regions on the membrane. "
                "The image may not contain 3 visible colored lines."
            )
        peaks = np.sort(np.array(selected))

    # If more than 3 peaks, select the best triplet balancing
    # even spacing with high prominence.  Lane marks or sample-pad
    # artifacts break even spacing and will be de-prioritised.
    if len(peaks) > 3:
        prominences = np.array(
            [signal[p] - signal.min() for p in peaks]
        )
        peaks = np.sort(np.array(
            _select_evenly_spaced_triplet(peaks, prominences)
        ))

    # --- Determine line widths using scipy peak_widths ---
    # rel_height=0.7 gives tighter boundaries closer to the peak center
    widths, width_heights, left_ips, right_ips = peak_widths(
        signal, peaks, rel_height=0.7
    )

    min_hw = max(3, int(strip_height * min_line_width_frac))
    max_hw = int(strip_height * max_line_width_frac)

    def _line_extent(center: int, idx: int) -> tuple[int, int]:
        """Return (y_start, y_end) for a line, clamped to image bounds."""
        half_w = int(np.clip(widths[idx] / 2, min_hw, max_hw))
        y_start = max(0, center - half_w)
        y_end = min(strip_height - 1, center + half_w)
        return y_start, y_end

    # Build LineRegion objects, ordered top to bottom
    labels = ["Line1", "Line2", "Line3"]
    lines = []
    for i, peak_pos in enumerate(peaks):
        y_start, y_end = _line_extent(int(peak_pos), i)
        lines.append(
            LineRegion(
                y_start=y_start,
                y_end=y_end,
                line_idx=i,
                label=labels[i],
            )
        )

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
# Full pipeline
# ---------------------------------------------------------------------------

def analyze_membrane(membrane_rgb: np.ndarray) -> AnalysisResult:
    """Full analysis pipeline for a single membrane.

    Combines:
        1. Compute chroma profile + LAB image (single conversion)
        2. Detect 3 colored lines
        3. Calculate DeltaE vs Line 1 (reference)

    Parameters
    ----------
    membrane_rgb : np.ndarray
        Cropped membrane image, shape (H, W, 3). The membrane must be
        oriented with Line 1 (reference) near the top and Line 3 near
        the bottom.

    Returns
    -------
    AnalysisResult
        Dataclass containing per-line mean LAB, DeltaE values, detected
        lines, the chroma profile, the DeltaE image, and the LAB image.
    """
    strip_height = membrane_rgb.shape[0]

    # Step 1: chroma profile (also returns pre-computed LAB image)
    profile, lab_image = compute_chroma_profile(membrane_rgb)

    # Step 2: detect 3 lines
    lines = detect_lines(profile, strip_height)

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
