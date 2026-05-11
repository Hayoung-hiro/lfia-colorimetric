"""
strip_detector.py — Anchor-based cassette detection.

Hypothesize-and-verify pipeline:

    1. Collect anchor candidates (pink membrane / dark holes / white outlines).
    2. For each anchor, hypothesize a cassette bbox via fixed physical ratios.
    3. Verify by checking the landmark constellation (S sample well, band
       structure, primary anchor edge contact).
    4. Accept when the score >= ACCEPT_THRESHOLD; fall back to S-well or
       white-outline anchor if missing cassettes remain.
    5. Crop the membrane window via fixed-fraction (no Sobel).

See ``docs/cassette_detection_design.md`` for the full rationale and
the migration history from the pre-2026-05-08 Sobel-Y + ink-flattening
implementation.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from scipy.signal import find_peaks

from kit_spec import KitSpec, LFIA_STANDARD


# Kit-physical fractions (cassette geometry, pink/S-well position,
# membrane crop fractions) live in ``kit_spec.KitSpec``.  Top-level
# functions accept ``kit=LFIA_STANDARD`` and pass the relevant fields
# down to helpers.

# ============================================================
# HSV thresholds
# ============================================================
PINK_HUE_LOW_MAX = 20
PINK_HUE_HIGH_MIN = 155
PINK_SAT_MIN = 25
PINK_SAT_MAX = 150
PINK_VAL_MIN = 80
PINK_VAL_MAX = 230

# Dark hole threshold relaxed: S well shadow has V≈100-130 in test_0506,
# so V<80 produced 0 detections.  V<150 captures the S well consistently.
DARK_HOLE_VAL_MAX = 150
DARK_HOLE_SAT_MAX = 80

# ============================================================
# Contour size / aspect filters
# ============================================================
PINK_MIN_AREA = 2500
PINK_W_RANGE = (25, 100)
PINK_H_RANGE = (220, 350)              # tight: rejects edge-truncated pinks
PINK_ASPECT_RANGE = (2.5, 8.5)
# Raw pink-pixel density inside the bbox (before morphology close).  A
# real visible membrane fills ≥0.12 of its bbox with pink pixels; red/
# pink ink handwriting strokes only fill ≤0.09 because the morphology
# close has bridged sparse strokes into the bbox shape.  Threshold 0.10
# splits the two cleanly (16% margin to the lowest legitimate case
# observed, 21% margin to the highest false positive observed across
# the test_0506 + test datasets).
PINK_FILL_RATIO_MIN = 0.10

# S well: small dark hole, larger than incidental dark spots
S_WELL_AREA_RANGE = (150, 4000)
S_WELL_ASPECT_RANGE = (0.4, 2.5)

# ============================================================
# Verification scoring
# ============================================================
# Scoring philosophy: a pink anchor that passes the strict size + HSV
# filters is itself a high-confidence signal (the only feature in the
# image with these characteristics is a real membrane).  S-well and
# band signals are confidence boosters, not requirements.  Lower-pink
# penalty is the primary defense against false positives.
ACCEPT_THRESHOLD = 6.0
HIGH_CONFIDENCE = 8.0              # pink + band alone qualifies; S-well is bonus

SCORE_PINK_DIMS = 6.0             # passing strict pink filter is strong
SCORE_BAND_STRUCTURE = 2.0
SCORE_S_WELL = 3.0
PENALTY_LOWER_PINK = -7.0
PENALTY_EDGE = -8.0               # strong reject for partial cassettes


# ============================================================
# Data classes
# ============================================================
@dataclass
class Anchor:
    bbox: tuple                      # (x, y, w, h) in image coordinates
    kind: str                        # "pink" | "s_well" | "three_hole" | "outline"


@dataclass
class CassetteDetection:
    bbox: tuple
    score: float
    anchor_type: str                 # "pink" | "s_well" | "outline"
    confidence: str                  # "high" | "low" | "fallback"
    landmarks: dict = field(default_factory=dict)


@dataclass
class MembraneROI:
    image: np.ndarray                # RGB
    cassette_idx: int
    source_file: str
    detection: CassetteDetection | None = None


# ============================================================
# Anchor detection
# ============================================================

def find_pink_anchors(image_bgr: np.ndarray) -> list[Anchor]:
    """Detect pink (visible membrane) regions in the full image."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    is_pink = (
        ((hue <= PINK_HUE_LOW_MAX) | (hue >= PINK_HUE_HIGH_MIN))
        & (sat >= PINK_SAT_MIN) & (sat <= PINK_SAT_MAX)
        & (val >= PINK_VAL_MIN) & (val <= PINK_VAL_MAX)
    )
    raw_mask = (is_pink.astype(np.uint8)) * 255

    # Vertical close to merge bands into a solid strip
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    closed = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kv, iterations=5)
    closed = cv2.morphologyEx(
        closed, cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8), iterations=2,
    )

    def _raw_fill_ratio(rx: int, ry: int, rw: int, rh: int) -> float:
        """Fraction of the bbox covered by RAW pink pixels (before
        morphology).  Real membranes fill ≥0.12; handwriting strokes
        bridged by the vertical close fill ≤0.09."""
        if rw <= 0 or rh <= 0:
            return 0.0
        patch = raw_mask[ry:ry + rh, rx:rx + rw]
        return float(patch.sum()) / 255.0 / float(rw * rh)

    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    anchors: list[Anchor] = []
    target_h = int((PINK_H_RANGE[0] + PINK_H_RANGE[1]) / 2)  # canonical ~285
    for cnt in contours:
        if cv2.contourArea(cnt) < PINK_MIN_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if not (PINK_W_RANGE[0] <= bw <= PINK_W_RANGE[1]):
            continue

        # Tall-blob recovery: red/pink handwriting on the label area can
        # bridge with the membrane through the vertical morphology close,
        # producing a pink blob 2× the canonical membrane height.  The
        # real membrane is always at the BOTTOM of the cassette, so for
        # over-tall blobs we keep only the bottom portion sized to
        # ``target_h`` and re-validate.
        if bh > PINK_H_RANGE[1] * 1.15:
            new_y = y + bh - target_h
            new_bh = target_h
            sub = closed[new_y:new_y + new_bh, x:x + bw]
            if sub.sum() < PINK_MIN_AREA * 0.5 * 255:
                continue  # bottom region not predominantly pink
            aspect = new_bh / bw if bw > 0 else 0.0
            if not (PINK_ASPECT_RANGE[0] <= aspect <= PINK_ASPECT_RANGE[1]):
                continue
            if _raw_fill_ratio(x, new_y, bw, new_bh) < PINK_FILL_RATIO_MIN:
                continue  # sparse — likely handwriting bridged by morphology
            anchors.append(Anchor(bbox=(x, new_y, bw, new_bh), kind="pink"))
            continue

        aspect = bh / bw if bw > 0 else 0.0
        if not (PINK_H_RANGE[0] <= bh <= PINK_H_RANGE[1]):
            continue
        if not (PINK_ASPECT_RANGE[0] <= aspect <= PINK_ASPECT_RANGE[1]):
            continue
        if _raw_fill_ratio(x, y, bw, bh) < PINK_FILL_RATIO_MIN:
            continue  # sparse — likely handwriting bridged by morphology
        anchors.append(Anchor(bbox=(x, y, bw, bh), kind="pink"))
    return anchors


def find_dark_holes(
    image_bgr: np.ndarray,
    area_range: tuple,
    aspect_range: tuple,
    region: tuple | None = None,
) -> list[Anchor]:
    """Detect dark hole regions (S well or 3-hole). Optional ``region``
    restricts the search to (x0, y0, x1, y1)."""
    if region is not None:
        x0, y0, x1, y1 = region
        H, W = image_bgr.shape[:2]
        x0 = max(0, x0); y0 = max(0, y0)
        x1 = min(W, x1); y1 = min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return []
        crop = image_bgr[y0:y1, x0:x1]
        ox, oy = x0, y0
    else:
        crop = image_bgr
        ox, oy = 0, 0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2]
    sat = hsv[:, :, 1]
    is_dark = (val < DARK_HOLE_VAL_MAX) & (sat < DARK_HOLE_SAT_MAX)
    mask = (is_dark.astype(np.uint8)) * 255
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8),
    )

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    holes: list[Anchor] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        aspect = bh / bw if bw > 0 else 0.0
        if not (area_range[0] <= area <= area_range[1]):
            continue
        if not (aspect_range[0] <= aspect <= aspect_range[1]):
            continue
        holes.append(Anchor(
            bbox=(x + ox, y + oy, bw, bh), kind="dark_hole",
        ))
    return holes


def find_white_outlines(image_bgr: np.ndarray) -> list[tuple]:
    """Detect white cassette outlines on dark background. Simple version
    of ``strip_detector.detect_cassettes`` for fallback usage."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    min_area = H * W * 0.01

    _, binary = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2,
    )
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1,
    )

    edges = cv2.Canny(gray, 30, 100)
    edges_dilated = cv2.dilate(
        edges, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=2,
    )
    separated = binary.copy()
    separated[edges_dilated > 0] = 0
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    separated = cv2.erode(separated, kernel_morph, iterations=2)
    separated = cv2.dilate(separated, kernel_morph, iterations=2)

    contours, _ = cv2.findContours(
        separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    outlines: list[tuple] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bh / bw if bw > 0 else 0.0
        # Cassette is portrait
        if aspect < 1.2:
            continue
        outlines.append((x, y, bw, bh))
    return outlines


# ============================================================
# Cassette hypothesis (anchor → bbox)
# ============================================================

def expand_to_cassette_from_pink(
    pink: Anchor,
    image_shape: tuple,
    pink_y_center_frac: float,
    pink_height_frac: float,
    cassette_w_over_h: float,
) -> tuple:
    """From a pink anchor, derive the cassette bbox via fixed ratios."""
    px, py, pw, ph = pink.bbox
    H, W = image_shape[:2]

    cassette_h = int(ph / pink_height_frac)
    cassette_w = int(cassette_h * cassette_w_over_h)

    pink_cx = px + pw / 2.0
    pink_cy = py + ph / 2.0
    cassette_cx = pink_cx
    cassette_cy = pink_cy + (0.5 - pink_y_center_frac) * cassette_h

    x = int(round(cassette_cx - cassette_w / 2.0))
    y = int(round(cassette_cy - cassette_h / 2.0))
    # Clip to image but preserve nominal size
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    cw = min(cassette_w, W - x)
    ch = min(cassette_h, H - y)
    return (x, y, cw, ch)


def expand_from_s_well_with_outline(
    s_well: Anchor, white_outlines: list[tuple],
) -> tuple | None:
    """Given an S-well anchor and a list of white outlines, find the
    outline that contains the S-well and use its bbox as the cassette."""
    sx, sy, sw, sh = s_well.bbox
    s_cx = sx + sw / 2.0
    s_cy = sy + sh / 2.0
    for ox, oy, ow, oh in white_outlines:
        if (ox <= s_cx <= ox + ow) and (oy <= s_cy <= oy + oh):
            # Sanity: S-well should be in lower 60% of outline
            if s_cy >= oy + oh * 0.55:
                return (ox, oy, ow, oh)
    return None


# ============================================================
# Structure verification
# ============================================================

def _has_horizontal_band_signal(pink_crop_bgr: np.ndarray) -> bool:
    """Test if the pink crop contains horizontal band-like edges."""
    if pink_crop_bgr.shape[0] < 30 or pink_crop_bgr.shape[1] < 10:
        return False
    gray = cv2.cvtColor(pink_crop_bgr, cv2.COLOR_BGR2GRAY)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    profile = np.abs(sobel_y).sum(axis=1)
    if profile.max() <= 0:
        return False
    prominence = float(profile.max()) * 0.20
    peaks, _ = find_peaks(profile, prominence=prominence, distance=10)
    return len(peaks) >= 1


def verify_cassette_structure(
    image_bgr: np.ndarray,
    bbox: tuple,
    primary: Anchor,
    all_pink_anchors: list[Anchor],
    s_well_y_center_frac: float,
    s_well_region_frac: float,
    s_well_x_range: tuple[float, float],
) -> tuple[float, dict]:
    """Score how well the hypothesized cassette bbox matches the expected
    landmark constellation. Returns (score, landmarks_dict)."""
    score = 0.0
    landmarks: dict = {}

    cx, cy, cw, ch = bbox
    H, W = image_bgr.shape[:2]

    # 1. Primary anchor: pink dimensions + horizontal band signal
    if primary.kind == "pink":
        px, py, pw, ph = primary.bbox
        landmarks["pink_bbox"] = primary.bbox  # used by membrane crop
        aspect = ph / pw if pw > 0 else 0.0
        dims_ok = (
            PINK_W_RANGE[0] <= pw <= PINK_W_RANGE[1]
            and PINK_H_RANGE[0] <= ph <= PINK_H_RANGE[1]
            and PINK_ASPECT_RANGE[0] <= aspect <= PINK_ASPECT_RANGE[1]
        )
        if dims_ok:
            score += SCORE_PINK_DIMS
            landmarks["pink_dims_ok"] = True

        py1 = max(0, py); py2 = min(H, py + ph)
        px1 = max(0, px); px2 = min(W, px + pw)
        pink_crop = image_bgr[py1:py2, px1:px2]
        if pink_crop.size > 0 and _has_horizontal_band_signal(pink_crop):
            score += SCORE_BAND_STRUCTURE
            landmarks["band_structure"] = True

    # 2. S-well below the membrane
    below_y0 = cy + int(ch * (s_well_y_center_frac - s_well_region_frac / 2))
    below_y1 = cy + int(ch * (s_well_y_center_frac + s_well_region_frac / 2))
    below_x0 = cx + int(cw * s_well_x_range[0])
    below_x1 = cx + int(cw * s_well_x_range[1])
    s_wells = find_dark_holes(
        image_bgr, S_WELL_AREA_RANGE, S_WELL_ASPECT_RANGE,
        region=(below_x0, below_y0, below_x1, below_y1),
    )
    if s_wells:
        score += SCORE_S_WELL
        # Pick the largest hole (S well is the biggest dark feature here)
        s_wells.sort(
            key=lambda a: a.bbox[2] * a.bbox[3], reverse=True,
        )
        landmarks["s_well"] = s_wells[0].bbox

    # 3. Penalty: another pink region directly below = primary is fake
    if primary.kind == "pink":
        px, py, pw, ph = primary.bbox
        primary_cx = px + pw / 2.0
        for other in all_pink_anchors:
            if other is primary:
                continue
            ox, oy, ow, oh = other.bbox
            other_cx = ox + ow / 2.0
            other_cy = oy + oh / 2.0
            same_column = abs(other_cx - primary_cx) < cw * 0.4
            below = other_cy > py + ph + 30
            if same_column and below:
                score += PENALTY_LOWER_PINK
                landmarks["lower_pink_penalty"] = other.bbox
                break

    # 4. Edge contact penalty (partial cassette)
    # Pink anchors that pass the strict PINK_H_RANGE (220-350) are
    # full-height membranes — even when they touch the image edge they
    # represent a real cassette, just close to the photo border (pink
    # mask can spillover one pixel to the edge column without indicating
    # truncation).  Apply edge penalty only for non-pink fallback anchors.
    edge_margin = 5
    if primary.kind != "pink":
        anchor_at_edge = (
            cx <= edge_margin or cy <= edge_margin
            or cx + cw >= W - edge_margin or cy + ch >= H - edge_margin
        )
        if anchor_at_edge:
            score += PENALTY_EDGE
            landmarks["touches_edge"] = True

    return score, landmarks


# ============================================================
# Main detection pipeline
# ============================================================

def _bboxes_overlap(a: tuple, b: tuple, threshold: float = 0.4) -> bool:
    """Return True if a and b have IoU >= threshold."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix0 = max(ax, bx); iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw); iy1 = min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = aw * ah + bw * bh - inter
    return (inter / union) >= threshold if union > 0 else False


def _deduplicate(
    candidates: list[CassetteDetection], n: int,
) -> list[CassetteDetection]:
    """Greedy NMS: pick highest-scoring, drop overlapping, repeat."""
    selected: list[CassetteDetection] = []
    for cand in sorted(candidates, key=lambda c: -c.score):
        if any(_bboxes_overlap(cand.bbox, s.bbox) for s in selected):
            continue
        selected.append(cand)
        if len(selected) >= n:
            break
    return selected


def detect_cassettes(
    image_bgr: np.ndarray,
    n_cassettes: int = 3,
    kit: KitSpec = LFIA_STANDARD,
) -> list[CassetteDetection]:
    """Main cassette detection — anchor-based hypothesize-and-verify."""
    H, W = image_bgr.shape[:2]

    # ── Step 1: collect pink anchors ──
    pink_anchors = find_pink_anchors(image_bgr)

    # ── Step 2: hypothesize + verify each pink anchor ──
    candidates: list[CassetteDetection] = []
    for pink in pink_anchors:
        bbox = expand_to_cassette_from_pink(
            pink, image_bgr.shape,
            kit.pink_y_center_frac,
            kit.pink_height_frac,
            kit.cassette_w_over_h,
        )
        score, landmarks = verify_cassette_structure(
            image_bgr, bbox, pink, pink_anchors,
            kit.s_well_y_center_frac,
            kit.s_well_region_frac,
            kit.s_well_x_range,
        )
        if score >= ACCEPT_THRESHOLD:
            confidence = "high" if score >= HIGH_CONFIDENCE else "low"
            candidates.append(CassetteDetection(
                bbox=bbox, score=score, anchor_type="pink",
                confidence=confidence, landmarks=landmarks,
            ))

    selected = _deduplicate(candidates, n_cassettes)

    # ── Step 3: fallback via S-well + white outline ──
    if len(selected) < n_cassettes:
        all_s_wells = find_dark_holes(
            image_bgr, S_WELL_AREA_RANGE, S_WELL_ASPECT_RANGE,
        )
        white_outlines = find_white_outlines(image_bgr)
        for s_well in all_s_wells:
            if any(
                _bboxes_overlap(
                    s_well.bbox, (s.bbox[0], s.bbox[1], s.bbox[2], s.bbox[3]),
                    threshold=0.0,
                )
                or (
                    s.bbox[0] <= s_well.bbox[0] + s_well.bbox[2] / 2 <= s.bbox[0] + s.bbox[2]
                    and s.bbox[1] <= s_well.bbox[1] + s_well.bbox[3] / 2 <= s.bbox[1] + s.bbox[3]
                )
                for s in selected
            ):
                continue
            bbox = expand_from_s_well_with_outline(s_well, white_outlines)
            if bbox is None:
                continue
            if any(_bboxes_overlap(bbox, s.bbox) for s in selected):
                continue
            selected.append(CassetteDetection(
                bbox=bbox, score=4.0, anchor_type="s_well",
                confidence="fallback",
                landmarks={"s_well": s_well.bbox},
            ))
            if len(selected) >= n_cassettes:
                break

    # ── Step 4: ultimate fallback — pure white outline ──
    if len(selected) < n_cassettes:
        # Estimate expected cassette height from the successful detections
        if selected:
            expected_h = int(np.median([s.bbox[3] for s in selected]))
        else:
            expected_h = None

        white_outlines = find_white_outlines(image_bgr)
        for outline in white_outlines:
            if any(_bboxes_overlap(outline, s.bbox) for s in selected):
                continue
            ox, oy, ow, oh = outline
            # If the outline blob is significantly taller than a single
            # cassette (merged with a partial cassette below), cap it to
            # the expected single-cassette height.
            if expected_h is not None and oh > expected_h * 1.25:
                oh = int(expected_h * 1.05)
            elif oh / ow > 2.8 and expected_h is None:
                # No reference; assume canonical aspect 2.3
                oh = int(ow * 2.3)
            selected.append(CassetteDetection(
                bbox=(ox, oy, ow, oh), score=2.0, anchor_type="outline",
                confidence="fallback", landmarks={},
            ))
            if len(selected) >= n_cassettes:
                break

    selected.sort(key=lambda c: c.bbox[0])
    return selected[:n_cassettes]


def crop_membrane_window(
    cassette_bgr: np.ndarray,
    membrane_y_frac: tuple[float, float],
    membrane_x_pad_frac: float,
) -> np.ndarray:
    """Fixed-fraction membrane crop within a cassette bbox.

    Used as the FALLBACK path when the cassette was detected via S-well
    or white-outline anchor (no pink_bbox available).  When a pink
    anchor is available, ``crop_membrane_from_pink_bbox`` produces a
    tighter, label-free crop and is preferred.
    """
    h, w = cassette_bgr.shape[:2]
    y_top = int(h * membrane_y_frac[0])
    y_bot = int(h * membrane_y_frac[1])
    pad_x = int(w * membrane_x_pad_frac)
    return cassette_bgr[y_top:y_bot, pad_x:w - pad_x].copy()


# Pink-bbox-based membrane crop parameters
# ---------------------------------------
# The pink anchor captures the entire visible membrane area.  The top
# ~33% of pink_bbox contains the printed 3-hole alignment pattern
# (above the actual band region); skipping it yields a clean band-only
# crop.  The horizontal margin is small absolute pixels because pink
# width is already a tight fit on the membrane (~50px).
PINK_CROP_SKIP_TOP_FRAC = 0.33
PINK_CROP_X_MARGIN_PX = 0      # tight on pink_bbox; band_analyzer's
                                # CENTRAL_MARGIN=0.20 already provides
                                # an inner buffer for chroma analysis.


def crop_membrane_from_pink_bbox(
    image_bgr: np.ndarray, pink_bbox: tuple,
) -> np.ndarray:
    """Crop the membrane band region directly from the pink anchor bbox.

    Parameters
    ----------
    image_bgr : np.ndarray
        Full source image in BGR.
    pink_bbox : tuple
        ``(x, y, w, h)`` of the pink anchor in image coordinates.

    Returns
    -------
    np.ndarray
        BGR crop containing the band region with a small horizontal
        margin.  Top ``PINK_CROP_SKIP_TOP_FRAC`` of pink_bbox (3-hole
        pattern area) is excluded.
    """
    H, W = image_bgr.shape[:2]
    px, py, pw, ph = pink_bbox

    skip_top = int(ph * PINK_CROP_SKIP_TOP_FRAC)
    new_y = py + skip_top
    new_h = ph - skip_top
    new_x = max(0, px - PINK_CROP_X_MARGIN_PX)
    new_w = min(W - new_x, pw + 2 * PINK_CROP_X_MARGIN_PX)
    new_y = max(0, new_y)
    new_h = min(H - new_y, new_h)
    return image_bgr[new_y:new_y + new_h, new_x:new_x + new_w].copy()


def process_tif(
    image_path: str,
    n_cassettes: int = 3,
    debug_dir: str | Path | None = None,
    kit: KitSpec = LFIA_STANDARD,
) -> list[MembraneROI]:
    """Main pipeline entry point: load image, detect cassettes, crop membranes."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(str(path)).convert("RGB")
            image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError(
                f"Failed to load image: {image_path} ({exc})",
            ) from exc

    detections = detect_cassettes(image, n_cassettes=n_cassettes, kit=kit)

    rois: list[MembraneROI] = []
    for idx, det in enumerate(detections):
        # Preferred path: pink anchor verified the cassette, use its bbox
        # directly for a tight, label-free membrane crop.  Fallback:
        # cassette was detected via S-well or outline anchor — use the
        # fixed-fraction membrane crop on the cassette bbox.
        pink_bbox = det.landmarks.get("pink_bbox")
        if pink_bbox is not None:
            membrane_bgr = crop_membrane_from_pink_bbox(image, pink_bbox)
        else:
            cx, cy, cw, ch = det.bbox
            cassette_bgr = image[cy:cy + ch, cx:cx + cw]
            if cassette_bgr.size == 0:
                continue
            membrane_bgr = crop_membrane_window(
                cassette_bgr, kit.membrane_y_frac, kit.membrane_x_pad_frac,
            )
        if membrane_bgr.size == 0:
            continue

        membrane_rgb = cv2.cvtColor(membrane_bgr, cv2.COLOR_BGR2RGB)
        rois.append(MembraneROI(
            image=membrane_rgb,
            cassette_idx=idx,
            source_file=path.name,
            detection=det,
        ))

    if debug_dir is not None:
        visualize_detection(image, detections, debug_dir, path.stem, kit=kit)

    return rois


# ============================================================
# Debug visualization
# ============================================================

def visualize_detection(
    image_bgr: np.ndarray,
    detections: list[CassetteDetection],
    save_dir: str | Path,
    stem: str,
    kit: KitSpec = LFIA_STANDARD,
) -> None:
    """Render an overlay PNG with cassette bboxes, membrane crops, and
    landmark positions."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(image_rgb)

    color_map = {"high": "lime", "low": "yellow", "fallback": "red"}

    for idx, det in enumerate(detections):
        x, y, w, h = det.bbox
        color = color_map.get(det.confidence, "white")

        # Cassette bbox
        rect = patches.Rectangle(
            (x, y), w, h, linewidth=2.0,
            edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)

        # Membrane bbox: prefer pink-bbox-based when available, fall
        # back to fixed-fraction within cassette
        pink_bbox = det.landmarks.get("pink_bbox")
        if pink_bbox is not None:
            px, py, pw, ph = pink_bbox
            skip_top = int(ph * PINK_CROP_SKIP_TOP_FRAC)
            mx0 = max(0, px - PINK_CROP_X_MARGIN_PX)
            mx1 = px + pw + PINK_CROP_X_MARGIN_PX
            my0 = py + skip_top
            my1 = py + ph
        else:
            my0 = y + int(h * kit.membrane_y_frac[0])
            my1 = y + int(h * kit.membrane_y_frac[1])
            mx0 = x + int(w * kit.membrane_x_pad_frac)
            mx1 = x + w - int(w * kit.membrane_x_pad_frac)
        membrane_rect = patches.Rectangle(
            (mx0, my0), mx1 - mx0, my1 - my0, linewidth=1.5,
            edgecolor="cyan", facecolor="none", linestyle="--",
        )
        ax.add_patch(membrane_rect)

        # Landmarks
        if "s_well" in det.landmarks:
            hx, hy, hw, hh = det.landmarks["s_well"]
            ax.add_patch(patches.Rectangle(
                (hx, hy), hw, hh, linewidth=1.5,
                edgecolor="magenta", facecolor="none",
            ))
        if "lower_pink_penalty" in det.landmarks:
            hx, hy, hw, hh = det.landmarks["lower_pink_penalty"]
            ax.add_patch(patches.Rectangle(
                (hx, hy), hw, hh, linewidth=1.5,
                edgecolor="red", facecolor="none", linestyle=":",
            ))

        # Label
        ax.text(
            x, max(0, y - 5),
            f"C{idx} [{det.anchor_type}/{det.confidence}] s={det.score:.1f}",
            color=color, fontsize=8,
            bbox=dict(facecolor="black", alpha=0.6, pad=1),
        )

    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(
        f"{stem} — green=high, yellow=low, red=fallback; "
        "cyan dash=membrane crop; magenta=S-well; red dot=lower-pink penalty",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(save_dir / f"{stem}_overlay.png", dpi=120)
    plt.close(fig)

    # Also save individual membrane crops (mirrors process_tif logic)
    for idx, det in enumerate(detections):
        pink_bbox = det.landmarks.get("pink_bbox")
        if pink_bbox is not None:
            membrane_bgr = crop_membrane_from_pink_bbox(image_bgr, pink_bbox)
        else:
            x, y, w, h = det.bbox
            cassette_bgr = image_bgr[y:y + h, x:x + w]
            if cassette_bgr.size == 0:
                continue
            membrane_bgr = crop_membrane_window(
                cassette_bgr, kit.membrane_y_frac, kit.membrane_x_pad_frac,
            )
        if membrane_bgr.size == 0:
            continue
        cv2.imwrite(
            str(save_dir / f"{stem}_C{idx}_membrane.png"),
            membrane_bgr,
        )


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(
            "Usage: python strip_detector_v2.py <image1> [image2 ...] "
            "[--debug-dir DIR]",
        )
        sys.exit(1)

    args = list(sys.argv[1:])
    debug_dir: Path | None = None
    if "--debug-dir" in args:
        i = args.index("--debug-dir")
        debug_dir = Path(args[i + 1])
        args = args[:i] + args[i + 2:]

    for img_path in args:
        print(f"\n{'=' * 60}\nProcessing: {img_path}\n{'=' * 60}")
        try:
            rois = process_tif(img_path, debug_dir=debug_dir)
            for roi in rois:
                d = roi.detection
                lm = ", ".join(d.landmarks.keys()) if d else ""
                print(
                    f"  C{roi.cassette_idx}: bbox={d.bbox}, "
                    f"anchor={d.anchor_type}, conf={d.confidence}, "
                    f"score={d.score:.1f}, landmarks=[{lm}]",
                )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            import traceback
            traceback.print_exc()
