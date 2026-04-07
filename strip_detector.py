"""
Strip Detector Module for LFIA (Lateral Flow Immunoassay) Test Strips.

Redesigned pipeline: starts from an original TIF image (1400x1050, black
background) containing multiple white LFIA cassettes.

Image structure:
- Original TIF: black background with 3-6 white rectangular cassettes
- Some cassettes are fully visible (target), some are partially cut off
  at edges (ignored)
- Each cassette has a viewing window containing a membrane strip with
  3 horizontal colored lines
- Handwriting on cassettes (ignored)
- Cassettes have "S" marked at the bottom (sample well)

Pipeline:
    1. Detect white cassettes on the black background
    2. Filter out partially visible (edge-cut) cassettes
    3. Extract the membrane viewing window from each valid cassette
"""

import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CassetteROI:
    """A single cassette extracted from the original image."""
    image: np.ndarray       # Cropped cassette image (RGB)
    cassette_idx: int       # Index (0-based, left-to-right, top-to-bottom)
    bbox: tuple             # (x, y, w, h) in original image
    source_file: str


@dataclass
class MembraneROI:
    """The membrane viewing window extracted from a cassette."""
    image: np.ndarray       # Cropped membrane image (RGB)
    cassette_idx: int
    source_file: str


# ---------------------------------------------------------------------------
# Cassette detection
# ---------------------------------------------------------------------------

def detect_cassettes(
    image: np.ndarray,
    min_area_fraction: float = 0.01,
) -> list[tuple]:
    """Detect white cassettes on dark/black background.

    Strategy:
    1. Convert to grayscale, threshold to find bright (white) regions
       on the dark background.
    2. Subtract Canny edges from the binary mask to create gaps between
       touching/adjacent cassettes. This separates side-by-side cassettes
       that share no dark gap.
    3. Find contours on the separated mask, then apply height-based
       splitting: any blob significantly taller than the median cassette
       height is split vertically (top cassette + bottom partial).
    4. Filter by area, aspect ratio, and edge-touching (reject partial
       cassettes cut off at image boundaries).
    5. Sort by position (left-to-right, then top-to-bottom).

    Parameters
    ----------
    image : np.ndarray
        BGR image as loaded by cv2.imread.
    min_area_fraction : float
        Minimum contour area as fraction of total image area.

    Returns
    -------
    list[tuple]
        List of (x, y, w, h) bounding boxes in the original image
        coordinate system, sorted left-to-right then top-to-bottom.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    total_area = h * w
    min_area = total_area * min_area_fraction

    # --- Step 1: Threshold to isolate white cassettes from black bg ---
    _, binary = cv2.threshold(gray, 130, 255, cv2.THRESH_BINARY)

    # Clean up noise
    kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_clean, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_clean, iterations=1)

    # --- Step 2: Subtract Canny edges to create gaps between cassettes ---
    edges = cv2.Canny(gray, 30, 100)
    kernel_edge = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges_dilated = cv2.dilate(edges, kernel_edge, iterations=2)

    separated = binary.copy()
    separated[edges_dilated > 0] = 0

    # Erode then dilate to widen gaps and reconnect interior regions
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    separated = cv2.erode(separated, kernel_morph, iterations=2)
    separated = cv2.dilate(separated, kernel_morph, iterations=2)

    # --- Step 3: Find contours as initial blob candidates ---
    contours, _ = cv2.findContours(
        separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    raw_boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        raw_boxes.append((x, y, bw, bh))

    if not raw_boxes:
        # Fallback: try without edge subtraction
        raw_boxes = _fallback_contour_detection(binary, min_area)

    # --- Step 4: Height-based splitting for merged top+bottom cassettes ---
    boxes = _split_oversized_blobs(raw_boxes, h, w)

    # --- Step 5: Filter by area ---
    boxes = [b for b in boxes if b[2] * b[3] >= min_area]

    # --- Step 6: Filter out partially visible (edge-cut) cassettes ---
    valid_boxes = _filter_partial_cassettes(boxes, h, w)

    # If filtering removed everything, try less strict filtering
    if not valid_boxes and boxes:
        valid_boxes = _filter_partial_cassettes(
            boxes, h, w, edge_margin=3, min_interior_fraction=0.65,
        )

    # If still nothing, return all boxes
    if not valid_boxes:
        valid_boxes = boxes

    # --- Step 7: Select best 3 cassettes by size consistency ---
    valid_boxes = _select_top_cassettes(valid_boxes, n=3)

    # --- Step 8: Sort left-to-right, then top-to-bottom ---
    valid_boxes = _sort_boxes(valid_boxes)

    return valid_boxes


def _fallback_contour_detection(
    binary: np.ndarray,
    min_area: float,
) -> list[tuple]:
    """Fallback: detect cassettes using erosion to separate touching blobs."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    eroded = cv2.erode(binary, kernel, iterations=3)
    dilated = cv2.dilate(eroded, kernel, iterations=3)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        boxes.append((x, y, bw, bh))

    return boxes


def _split_oversized_blobs(
    boxes: list[tuple],
    img_h: int,
    img_w: int,
    height_ratio_threshold: float = 1.15,
) -> list[tuple]:
    """Split blobs that are too tall into a normal cassette + remainder.

    When cassettes are stacked vertically with no gap, the edge-subtraction
    may fail to separate them. This function detects oversized blobs
    (significantly taller than the median cassette height) and splits them
    at the expected cassette boundary.

    Parameters
    ----------
    boxes : list[tuple]
        List of (x, y, w, h) bounding boxes.
    img_h, img_w : int
        Image dimensions.
    height_ratio_threshold : float
        Blobs taller than ``median_height * height_ratio_threshold`` are
        split.

    Returns
    -------
    list[tuple]
        Updated list with oversized blobs split into parts.
    """
    if not boxes:
        return boxes

    edge_margin = 10

    # Collect "normal" dimensions from non-edge-touching cassettes
    normal_heights = [
        bh for _, y, _, bh in boxes
        if y + bh < img_h - edge_margin
    ]
    normal_widths = [
        bw for x, _, bw, _ in boxes
        if x > edge_margin and x + bw < img_w - edge_margin
    ]

    if not normal_heights:
        normal_heights = [bh for _, _, _, bh in boxes]
    if not normal_widths:
        normal_widths = [bw for _, _, bw, _ in boxes]

    median_h = float(np.median(normal_heights))
    median_w = float(np.median(normal_widths))

    # Use aspect ratio to estimate expected single-cassette width.
    # Typical cassette: ~217px wide, ~486px tall -> aspect ~2.2
    # This handles cases where adjacent cassettes merge into one blob.
    all_heights = [bh for _, _, _, bh in boxes if bh > 100]
    if all_heights:
        expected_w = float(np.median(all_heights)) / 2.2
        # If median_w is much larger than expected, use expected instead
        if median_w > expected_w * 1.4:
            median_w = expected_w

    result = []
    for x, y, bw, bh in boxes:
        split_done = False

        # Split horizontally merged cassettes (too wide)
        if bw > median_w * 1.5 and median_w > 50:
            n_splits = round(bw / median_w)
            if n_splits < 2:
                n_splits = 2
            split_w = bw // n_splits
            for i in range(n_splits):
                sx = x + i * split_w
                sw = split_w if i < n_splits - 1 else bw - i * split_w
                result.append((sx, y, sw, bh))
            split_done = True

        # Split vertically stacked cassettes (too tall)
        if not split_done and bh > median_h * height_ratio_threshold:
            top_h = int(median_h)
            bottom_y = y + top_h
            bottom_h = bh - top_h
            result.append((x, y, bw, top_h))
            if bottom_h > 20:
                result.append((x, bottom_y, bw, bottom_h))
            split_done = True

        if not split_done:
            result.append((x, y, bw, bh))

    return result


def _filter_partial_cassettes(
    boxes: list[tuple],
    img_h: int,
    img_w: int,
    edge_margin: int = 5,
    min_aspect_ratio: float = 1.2,
    min_interior_fraction: float = 0.80,
) -> list[tuple]:
    """Filter out cassettes that are partially cut off at image edges.

    A cassette is considered partial (and rejected) if it touches a
    boundary AND is significantly smaller than the median fully-interior
    cassette, or if it has a squat (non-portrait) aspect ratio.

    Parameters
    ----------
    boxes : list[tuple]
        List of (x, y, w, h).
    img_h, img_w : int
        Image dimensions.
    edge_margin : int
        Pixel margin for "touching edge" detection.
    min_aspect_ratio : float
        Minimum height/width ratio for a valid cassette.
    min_interior_fraction : float
        Minimum area as fraction of median interior cassette area.
    """
    if not boxes:
        return []

    def _touches_edge(x, y, bw, bh):
        """Return set of touched edges: 'T', 'B', 'L', 'R'."""
        edges = set()
        if y <= edge_margin:
            edges.add("T")
        if y + bh >= img_h - edge_margin:
            edges.add("B")
        if x <= edge_margin:
            edges.add("L")
        if x + bw >= img_w - edge_margin:
            edges.add("R")
        return edges

    areas = [bw * bh for _, _, bw, bh in boxes]
    edge_info = [_touches_edge(x, y, bw, bh) for x, y, bw, bh in boxes]

    # Find interior cassettes (not touching any edge)
    interior_areas = [a for a, e in zip(areas, edge_info) if not e]
    if interior_areas:
        median_area = float(np.median(interior_areas))
    else:
        median_area = float(np.median(areas))

    valid = []
    for (x, y, bw, bh), touched_edges, area in zip(boxes, edge_info, areas):
        aspect = bh / bw if bw > 0 else 0

        # Fully interior — accept if reasonably sized and portrait-shaped
        if not touched_edges:
            if aspect >= min_aspect_ratio * 0.8:
                valid.append((x, y, bw, bh))
            continue

        # Touches bottom edge — most common cut-off direction
        if "B" in touched_edges:
            # Cut-off cassettes at the bottom are much shorter
            if area < median_area * min_interior_fraction:
                continue  # reject
            if aspect < min_aspect_ratio:
                continue  # reject — squat shape indicates cut-off

        # Touches only top or left edge — might still be valid
        if touched_edges <= {"T", "L"}:
            if (area >= median_area * min_interior_fraction
                    and aspect >= min_aspect_ratio * 0.8):
                valid.append((x, y, bw, bh))
                continue

        # If touching edge but still large and tall — keep
        if (area >= median_area * min_interior_fraction
                and aspect >= min_aspect_ratio):
            valid.append((x, y, bw, bh))

    return valid


def _select_top_cassettes(boxes: list[tuple], n: int = 3) -> list[tuple]:
    """Select the best n cassettes based on size consistency.

    Since all cassettes have identical dimensions, the correct ones will
    cluster around the same area. Outliers (partial, merged, or edge-cut)
    will have very different areas.

    Strategy:
    1. Compute area for each box.
    2. Find the median area (most common = correct cassette size).
    3. Score each box by how close its area is to the median.
    4. Return the top n boxes with the best scores.
    """
    if len(boxes) <= n:
        return boxes

    areas = [bw * bh for _, _, bw, bh in boxes]
    median_area = float(np.median(areas))

    # Score: closeness to median area (1.0 = perfect match)
    scored = []
    for i, (x, y, bw, bh) in enumerate(boxes):
        area = bw * bh
        ratio = area / median_area if median_area > 0 else 0
        # Penalize both too small and too large
        score = 1.0 - abs(1.0 - ratio)
        scored.append((score, i, (x, y, bw, bh)))

    # Sort by score descending, take top n
    scored.sort(key=lambda s: s[0], reverse=True)
    return [s[2] for s in scored[:n]]


def _sort_boxes(boxes: list[tuple]) -> list[tuple]:
    """Sort bounding boxes left-to-right, then top-to-bottom.

    Groups boxes into rows based on vertical overlap, then sorts
    within each row by x coordinate.
    """
    if not boxes:
        return []

    sorted_by_y = sorted(boxes, key=lambda b: b[1])

    # Group into rows: boxes whose y-centers are within tolerance
    rows = []
    current_row = [sorted_by_y[0]]
    for box in sorted_by_y[1:]:
        prev_y_center = current_row[-1][1] + current_row[-1][3] / 2
        curr_y_center = box[1] + box[3] / 2
        tol = min(current_row[-1][3], box[3]) * 0.5
        if abs(curr_y_center - prev_y_center) <= tol:
            current_row.append(box)
        else:
            rows.append(current_row)
            current_row = [box]
    rows.append(current_row)

    result = []
    for row in rows:
        row_sorted = sorted(row, key=lambda b: b[0])
        result.extend(row_sorted)

    return result


# ---------------------------------------------------------------------------
# Membrane extraction
# ---------------------------------------------------------------------------

def extract_membrane(cassette_rgb: np.ndarray) -> np.ndarray:
    """Extract the viewing window (membrane area) from a cassette.

    The membrane is the rectangular area inside the cassette where the
    colored lines are visible. It has a pinkish/salmon color distinct
    from the white cassette frame. The membrane window is typically in
    the upper-middle portion of the cassette.

    Strategy:
    1. Convert to HSV and use saturation to distinguish the colored
       membrane region from the white plastic frame.
    2. Build a binary mask of "colored" pixels (saturation > threshold
       AND brightness not too dark).
    3. Find the largest rectangular-ish contour in that mask — that is
       the viewing window.
    4. If contour-based detection fails, fall back to row/column
       profiling of the saturation channel.
    5. Crop tightly to the membrane region.

    Parameters
    ----------
    cassette_rgb : np.ndarray
        Cropped cassette image in RGB color space.

    Returns
    -------
    np.ndarray
        Cropped membrane image in RGB.
    """
    h, w = cassette_rgb.shape[:2]
    if h < 30 or w < 20:
        return cassette_rgb

    # Convert RGB -> BGR for OpenCV processing, then to HSV
    cassette_bgr = cv2.cvtColor(cassette_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(cassette_bgr, cv2.COLOR_BGR2HSV)

    # --- Strategy 1: Saturation-based contour detection ---
    membrane = _extract_membrane_by_saturation_contour(cassette_rgb, hsv, h, w)
    if membrane is not None:
        mh, mw = membrane.shape[:2]
        # Reject if result is too similar to input (entire cassette returned)
        if mh * mw < h * w * 0.75:
            return _refine_membrane_crop(membrane)

    # --- Strategy 2: Row/column profiling ---
    membrane = _extract_membrane_by_profile(cassette_rgb, hsv, h, w)
    if membrane is not None:
        return _refine_membrane_crop(membrane)

    # --- Fallback: center crop ---
    return _refine_membrane_crop(_center_crop_membrane(cassette_rgb, h, w))


def _refine_membrane_crop(membrane_rgb: np.ndarray) -> np.ndarray:
    """Second-pass filter: find the narrow vertical membrane strip.

    The membrane strip is a narrow vertical rectangle (~35-50px wide,
    ~200-250px tall, aspect ratio ~5-6) with 3 horizontal colored bands
    on a pinkish background. This function finds it by:

    1. Column-wise analysis: each column gets a "membrane score" based on
       what fraction of its pixels are membrane-colored (not ink, not frame).
    2. Find the contiguous group of high-scoring columns = strip x-range.
    3. Within those columns, find the vertical extent of content = strip y-range.

    Reference dimensions: ~40px wide × ~230px tall.
    """
    h, w = membrane_rgb.shape[:2]
    if h < 30 or w < 10:
        return membrane_rgb

    bgr = cv2.cvtColor(membrane_rgb, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)
    hue = hsv[:, :, 0].astype(np.float32)

    # Membrane pixels: pinkish background + colored bands
    # Moderate saturation (not white frame, not vivid ink)
    # Moderate-to-high value (not dark shadows/text)
    is_membrane = (sat > 8) & (sat < 120) & (val > 80) & (val < 240)

    # Also include band pixels: higher saturation but not red ink
    is_band = (sat > 20) & (val > 50) & (val < 230)
    is_red_ink = (sat > 60) & ((hue < 10) | (hue > 165)) & (val > 100)
    is_yellow = (sat > 30) & (hue > 15) & (hue < 40) & (val > 120)
    is_dark_text = val < 50

    membrane_mask = (is_membrane | is_band) & ~is_red_ink & ~is_yellow & ~is_dark_text

    # --- Column-wise membrane score ---
    # For each column: fraction of rows that are membrane pixels
    col_score = np.mean(membrane_mask.astype(np.float32), axis=0)

    # Smooth column scores
    ks = max(3, w // 20)
    if ks % 2 == 0:
        ks += 1
    col_smooth = cv2.GaussianBlur(
        col_score.reshape(1, -1).astype(np.float32), (ks, 1), 0
    ).flatten()

    if col_smooth.max() < 0.1:
        return membrane_rgb

    # Threshold: columns scoring above 40% of max are membrane strip
    col_thresh = col_smooth.max() * 0.4
    col_mask = col_smooth > col_thresh

    # Find contiguous column regions
    regions = _find_contiguous_regions(col_mask, min_width=8)
    if not regions:
        return membrane_rgb

    # Pick the tallest (most content-filled) narrow region
    # The membrane strip is narrow — prefer regions with width 20-80px
    best_region = None
    best_score = -1
    for start, end in regions:
        region_w = end - start
        # Score = column mean score × preference for narrow width
        mean_score = float(np.mean(col_smooth[start:end]))
        # Prefer narrow strips (30-60px), penalize very wide regions
        width_penalty = 1.0
        if region_w > 80:
            width_penalty = 60.0 / region_w
        elif region_w < 15:
            width_penalty = region_w / 15.0
        score = mean_score * width_penalty * region_w
        if score > best_score:
            best_score = score
            best_region = (start, end)

    if best_region is None:
        return membrane_rgb

    x_start, x_end = best_region

    # If the selected region is still very wide, narrow it to the peak area
    if x_end - x_start > 80:
        # Find the peak of col_smooth and take ±25px around it
        peak_col = int(np.argmax(col_smooth[x_start:x_end])) + x_start
        x_start = max(0, peak_col - 25)
        x_end = min(w, peak_col + 25)

    # --- Vertical extent ---
    max_keep = 200
    if h > 300:
        # Cassette crop (~486px): membrane window is in the middle.
        # Use content-based row score on the strip columns only to
        # find the viewing window, then clamp to max 200px.
        strip_cols = membrane_mask[:, x_start:x_end]
        row_score = np.mean(strip_cols.astype(np.float32), axis=1)
        ks_r = max(3, h // 20)
        if ks_r % 2 == 0:
            ks_r += 1
        row_smooth = cv2.GaussianBlur(
            row_score.reshape(-1, 1).astype(np.float32), (1, ks_r), 0
        ).flatten()
        row_thresh = max(row_smooth.max() * 0.25, 0.05)
        content_rows = np.where(row_smooth > row_thresh)[0]
        if len(content_rows) >= 20:
            y_start = int(content_rows[0])
            y_end = int(content_rows[-1]) + 1
        else:
            y_start, y_end = 0, h
        # Clamp to max 200px centred on content
        crop_h = y_end - y_start
        if crop_h > max_keep:
            center = (y_start + y_end) // 2
            y_start = max(0, center - max_keep // 2)
            y_end = min(h, y_start + max_keep)
    elif h > max_keep:
        # Direct detection crop (~280px): membrane window is in the
        # lower portion. Keep the bottom 200px.
        y_start = h - max_keep
        y_end = h
    else:
        y_start, y_end = 0, h

    # Add small padding
    pad = 2
    x_start = max(0, x_start - pad)
    x_end = min(w, x_end + pad)
    y_start = max(0, y_start - pad)
    y_end = min(h, y_end + pad)

    cropped = membrane_rgb[y_start:y_end, x_start:x_end].copy()

    # Validate: must be at least 15px wide and 50px tall
    if cropped.shape[1] < 15 or cropped.shape[0] < 50:
        return membrane_rgb

    # Final pass: trim remaining white frame columns (reuse HSV)
    cropped_hsv = hsv[y_start:y_end, x_start:x_end]
    return _trim_white_edges(cropped, cropped_hsv)


def _trim_white_edges(
    membrane_rgb: np.ndarray,
    hsv: np.ndarray | None = None,
) -> np.ndarray:
    """Remove remaining white/bright frame columns from left and right edges.

    White frame columns have high brightness (>200) and low saturation (<20).
    Iteratively remove from each side until hitting colored membrane.
    """
    h, w = membrane_rgb.shape[:2]
    if w < 15:
        return membrane_rgb

    if hsv is None:
        bgr = cv2.cvtColor(membrane_rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    # Per-column: mean saturation and value
    col_sat = np.mean(sat, axis=0)
    col_val = np.mean(val, axis=0)

    # White frame: low saturation AND high brightness
    is_frame_col = (col_sat < 20) & (col_val > 180)

    # Trim from left
    x_start = 0
    while x_start < w - 10 and is_frame_col[x_start]:
        x_start += 1

    # Trim from right
    x_end = w
    while x_end > x_start + 10 and is_frame_col[x_end - 1]:
        x_end -= 1

    # Also trim dark edge columns (shadows at cassette border)
    col_dark = col_val < 100
    while x_start < x_end - 10 and col_dark[x_start]:
        x_start += 1
    while x_end > x_start + 10 and col_dark[x_end - 1]:
        x_end -= 1

    if x_end - x_start < 10:
        return membrane_rgb

    return membrane_rgb[:, x_start:x_end, :].copy()


def _extract_membrane_by_saturation_contour(
    cassette_rgb: np.ndarray,
    hsv: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray | None:
    """Find the membrane viewing window via saturation-based contour detection.

    The membrane has color saturation (pinkish, with colored bands) while
    the white plastic frame has very low saturation. By thresholding on
    saturation, we isolate the colored region and find its bounding rect.
    """
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    # Membrane pixels: some color saturation AND not too dark
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[(sat > 25) & (val > 60)] = 255

    # Close small gaps in the membrane region
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    # Open to remove noise (handwriting, small artifacts)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # Find contours and select the largest rectangular one
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None

    min_membrane_area = h * w * 0.05
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_membrane_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_area = bw * bh
        if rect_area == 0:
            continue
        rectangularity = area / rect_area
        aspect = bh / bw if bw > 0 else 0
        if rectangularity > 0.4 and aspect > 0.8:
            candidates.append((x, y, bw, bh, area, rectangularity))

    if not candidates:
        return None

    # Pick the largest candidate
    candidates.sort(key=lambda c: c[4], reverse=True)
    x, y, bw, bh = candidates[0][:4]

    # Add small padding
    pad = 2
    x = max(0, x - pad)
    y = max(0, y - pad)
    bw = min(w - x, bw + 2 * pad)
    bh = min(h - y, bh + 2 * pad)

    cropped = cassette_rgb[y:y+bh, x:x+bw].copy()

    if cropped.shape[0] < 20 or cropped.shape[1] < 10:
        return None

    return cropped


def _extract_membrane_by_profile(
    cassette_rgb: np.ndarray,
    hsv: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray | None:
    """Extract membrane by analyzing row-wise and column-wise saturation profiles.

    The membrane region has higher mean saturation than the white frame.
    """
    sat = hsv[:, :, 1].astype(np.float32)
    val = hsv[:, :, 2].astype(np.float32)

    # Mask out very dark pixels before computing profiles
    valid_mask = val > 50
    sat_masked = sat.copy()
    sat_masked[~valid_mask] = 0

    col_profile = np.mean(sat_masked, axis=0)
    col_smooth = _smooth_1d(col_profile, max(3, w // 15))

    row_profile = np.mean(sat_masked, axis=1)
    row_smooth = _smooth_1d(row_profile, max(3, h // 15))

    col_positive = col_smooth[col_smooth > 0]
    row_positive = row_smooth[row_smooth > 0]

    if len(col_positive) == 0 or len(row_positive) == 0:
        return None

    col_thresh = np.percentile(col_positive, 30)
    row_thresh = np.percentile(row_positive, 30)

    col_mask = col_smooth > col_thresh
    row_mask = row_smooth > row_thresh

    col_regions = _find_contiguous_regions(col_mask, min_width=max(5, w // 10))
    row_regions = _find_contiguous_regions(row_mask, min_width=max(5, h // 10))

    if not col_regions or not row_regions:
        return None

    col_regions.sort(key=lambda r: r[1] - r[0], reverse=True)
    row_regions.sort(key=lambda r: r[1] - r[0], reverse=True)

    x_start, x_end = col_regions[0]
    y_start, y_end = row_regions[0]

    crop_w = x_end - x_start
    crop_h = y_end - y_start
    if crop_w < w * 0.15 or crop_h < h * 0.15:
        return None

    return cassette_rgb[y_start:y_end, x_start:x_end].copy()


def _center_crop_membrane(
    cassette_rgb: np.ndarray,
    h: int,
    w: int,
) -> np.ndarray:
    """Fallback: crop the center portion of the cassette as the membrane.

    Assumes the membrane is roughly centered horizontally and in the
    upper 60% vertically.
    """
    x_margin = int(w * 0.20)
    y_start = int(h * 0.10)
    y_end = int(h * 0.70)

    return cassette_rgb[y_start:y_end, x_margin:w-x_margin].copy()


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _smooth_1d(profile: np.ndarray, window: int) -> np.ndarray:
    """Smooth a 1-D profile with a Gaussian blur."""
    if window < 3:
        return profile
    if window % 2 == 0:
        window += 1
    return cv2.GaussianBlur(
        profile.reshape(1, -1).astype(np.float32),
        (window, 1), 0,
    ).flatten()


def _find_contiguous_regions(
    mask: np.ndarray,
    min_width: int = 5,
) -> list[tuple[int, int]]:
    """Find contiguous True regions in a 1-D boolean mask.

    Returns list of (start, end) tuples for regions at least
    *min_width* wide.
    """
    transitions = np.diff(mask.astype(int))
    starts = np.where(transitions == 1)[0] + 1
    ends = np.where(transitions == -1)[0] + 1

    if mask[0]:
        starts = np.insert(starts, 0, 0)
    if mask[-1]:
        ends = np.append(ends, len(mask))

    n = min(len(starts), len(ends))
    regions = []
    for i in range(n):
        if ends[i] - starts[i] >= min_width:
            regions.append((int(starts[i]), int(ends[i])))

    return regions


# ---------------------------------------------------------------------------
# Direct membrane detection (bypasses cassette detection)
# ---------------------------------------------------------------------------

def detect_membranes_directly(
    image: np.ndarray,
    n: int = 3,
) -> list[tuple]:
    """Detect membrane viewing windows directly from the full TIF image.

    This approach bypasses cassette detection entirely, which is useful
    when adjacent cassettes merge in the binary threshold. Instead, it
    exploits the fact that membrane windows are the ONLY colored regions
    in the image — everything else is either black (background) or white
    (cassette frame).

    Strategy:
    1. Convert to HSV.
    2. Create a mask of "membrane-colored" pixels:
       - Pink/salmon background of the membrane (hue ~0-15 or 160-180,
         saturation 25-120, value 80-230)
       - Colored test bands (saturation > 40, value 60-230)
    3. Apply morphological closing to connect each membrane into a blob.
    4. Find contours and filter by membrane-like dimensions:
       - Width: 25-80px, Height: 150-350px, Aspect ratio: 3.0-8.0
    5. Score candidates by area consistency and reject edge artifacts.
    6. Return up to *n* bounding boxes sorted left-to-right.

    Parameters
    ----------
    image : np.ndarray
        BGR image as loaded by cv2.imread.
    n : int
        Expected number of membranes (default 3).

    Returns
    -------
    list[tuple]
        List of (x, y, w, h) bounding boxes in image coordinates,
        sorted left-to-right.  May return fewer than *n* if fewer
        high-quality candidates are found.
    """
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hue = hsv[:, :, 0]

    # --- Step 1: Build membrane-colored pixel mask ---
    # Pink/salmon membrane background
    is_pink = (
        ((hue <= 15) | (hue >= 160))
        & (sat > 25) & (sat < 120)
        & (val > 80) & (val < 230)
    )
    # Colored test bands (red, blue, gold lines on the membrane)
    is_colored_band = (sat > 40) & (val > 60) & (val < 230)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[is_pink | is_colored_band] = 255

    # --- Step 2: Morphological ops to form solid membrane blobs ---
    # Close vertically first (membrane is a tall narrow strip)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_v, iterations=5)
    # Remove small noise specks
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open, iterations=2)

    # --- Step 3: Find contours and filter by membrane dimensions ---
    contours, _ = cv2.findContours(
        closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )

    edge_margin = 5
    candidates = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if bw == 0 or bh == 0:
            continue
        aspect = bh / bw

        # Minimum area
        if area < 3000:
            continue

        # Membrane window dimensions: ~40-60px wide, ~270-285px tall
        if bw > 80 or bh > 350:
            # Oversized contour — possibly an edge-cut cassette where
            # membrane and frame merged. Try to extract membrane from it.
            region_rgb = cv2.cvtColor(image[y:y+bh, x:x+bw], cv2.COLOR_BGR2RGB)
            refined = _refine_membrane_crop(region_rgb)
            rh, rw = refined.shape[:2]
            # Must look like a membrane: narrow, tall, reasonable height
            if 20 <= rw <= 80 and 80 <= rh <= 250 and rh / rw >= 3.0:
                rx = x + max(0, (bw - rw) // 2)
                ry = y + max(0, (bh - rh) // 2)
                candidates.append((rx, ry, rw, rh, rw * rh, rh / rw, True))
            continue

        if not (25 <= bw and 150 <= bh):
            continue
        if not (3.0 <= aspect <= 8.0):
            continue

        # Content validation: reject regions that are mostly white
        # (cassette frame misdetected as membrane). Real membranes have
        # moderate mean brightness (val ~180-215) and noticeable
        # saturation (mean sat > 25).
        region_hsv = hsv[y:y+bh, x:x+bw]
        region_val_mean = float(np.mean(region_hsv[:, :, 2]))
        region_sat_mean = float(np.mean(region_hsv[:, :, 1]))
        if region_val_mean > 225 or region_sat_mean < 20:
            continue

        # Check if contour touches image edges
        touches_edge = (
            x <= edge_margin
            or y <= edge_margin
            or x + bw >= w - edge_margin
            or y + bh >= h - edge_margin
        )

        candidates.append((x, y, bw, bh, area, aspect, touches_edge))

    if not candidates:
        return []

    # --- Step 4: Score and select the best *n* candidates ---
    # Compute median area from non-edge candidates for reference
    non_edge_areas = [a for _, _, _, _, a, _, te in candidates if not te]
    if len(non_edge_areas) >= 2:
        ref_area = float(np.median(non_edge_areas))
    else:
        all_areas = sorted(
            [a for _, _, _, _, a, _, _ in candidates], reverse=True,
        )
        ref_area = float(np.median(all_areas[:n]))

    scored = []
    for x, y, bw, bh, area, asp, touches_edge in candidates:
        # Area consistency: how close to the reference area
        ratio = area / ref_area if ref_area > 0 else 0
        area_score = max(0.0, 1.0 - abs(1.0 - ratio))

        # Penalize edge-touching contours (likely cut-off cassettes)
        edge_penalty = 0.3 if touches_edge else 0.0

        score = area_score - edge_penalty
        scored.append((score, x, y, bw, bh, area))

    scored.sort(key=lambda s: s[0], reverse=True)
    selected = scored[:n]

    # --- Step 5: Validate consistency of the selected set ---
    # If the weakest candidate has a much smaller area than the top ones,
    # it's probably a false positive — drop it.  Real membranes cluster
    # tightly (~9000-12000 area); artifacts are typically <60% of median.
    sel_areas = [a for _, _, _, _, _, a in selected]
    if len(sel_areas) >= 2:
        median_sel = float(np.median(sel_areas))
        validated = []
        for sc, x, y, bw, bh, area in selected:
            if area >= median_sel * 0.65:
                validated.append((x, y, bw, bh))
        if validated:
            return _sort_boxes(validated)

    return _sort_boxes(
        [(x, y, bw, bh) for _, x, y, bw, bh, _ in selected]
    )


# ---------------------------------------------------------------------------
# Main processing pipeline
# ---------------------------------------------------------------------------

def process_tif(image_path: str) -> list[MembraneROI]:
    """Main entry point: load TIF, detect cassettes, extract membranes.

    Supports both TIF and PNG input formats (any format readable by
    OpenCV or PIL).

    Parameters
    ----------
    image_path : str
        Path to the input image file.

    Returns
    -------
    list[MembraneROI]
        List of MembraneROI objects, one per valid (fully visible)
        cassette.  Each contains the cropped membrane image in RGB.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Try OpenCV first, fall back to PIL for exotic TIF formats
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        try:
            from PIL import Image as PILImage
            pil_img = PILImage.open(str(path)).convert("RGB")
            arr = np.array(pil_img)
            image = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception as e:
            raise ValueError(f"Failed to load image: {image_path} ({e})")

    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    # --- Strategy 1: Direct membrane detection (saturation-based) ---
    # Works even when adjacent cassettes merge in the binary threshold,
    # because it targets colored membrane windows directly.
    membrane_boxes = detect_membranes_directly(image, n=3)

    results = []  # list of (x_center, MembraneROI)
    for x, y, bw, bh in membrane_boxes:
        membrane_bgr = image[y:y+bh, x:x+bw]
        membrane_rgb = cv2.cvtColor(membrane_bgr, cv2.COLOR_BGR2RGB)
        membrane_rgb = _refine_membrane_crop(membrane_rgb)
        results.append((x + bw // 2, MembraneROI(
            image=membrane_rgb, cassette_idx=0, source_file=path.name,
        )))

    # --- Strategy 2: Supplement with cassette-based detection ---
    # When direct detection finds fewer than 3, look for additional
    # membranes in cassettes not already covered.
    if len(results) < 3:
        cassette_boxes = detect_cassettes(image)
        found_centers = [xc for xc, _ in results]

        for x, y, bw, bh in cassette_boxes:
            cx = x + bw // 2
            # Skip cassettes overlapping with already-found membranes
            if any(abs(cx - fc) < 100 for fc in found_centers):
                continue

            # Apply _refine_membrane_crop directly to cassette crop
            # (handles edge-cut cassettes where extract_membrane fails)
            cassette_bgr = image[y:y+bh, x:x+bw]
            cassette_rgb = cv2.cvtColor(cassette_bgr, cv2.COLOR_BGR2RGB)
            membrane_rgb = _refine_membrane_crop(cassette_rgb)

            mh, mw = membrane_rgb.shape[:2]
            if mw < 15 or mh < 100:
                continue

            results.append((cx, MembraneROI(
                image=membrane_rgb, cassette_idx=0, source_file=path.name,
            )))
            found_centers.append(cx)

    # Sort by x position (left-to-right) and assign final indices
    results.sort(key=lambda r: r[0])
    return [
        MembraneROI(image=roi.image, cassette_idx=i, source_file=roi.source_file)
        for i, (_, roi) in enumerate(results)
    ]


def _is_valid_membrane(membrane_rgb: np.ndarray) -> bool:
    """Check if a membrane crop is valid (tall strip with colored bands).

    Rejects:
    - Too small or too wide (not a strip shape)
    - No visible chroma peaks (no colored bands)
    - Aspect ratio < 3.0 (should be tall and narrow)
    """
    h, w = membrane_rgb.shape[:2]

    # Minimum size
    if h < 50 or w < 10:
        return False

    # Must be portrait (taller than wide), aspect >= 3.0
    if h / w < 3.0:
        return False

    # Width should be reasonable for a membrane strip (20-80px typical)
    if w < 20 or w > 100:
        return False

    # Reject dark regions (black background captured instead of membrane)
    mean_brightness = np.mean(membrane_rgb)
    if mean_brightness < 80:
        return False

    # Must have at least 2 chroma peaks (colored bands)
    from skimage.color import rgb2lab
    from scipy.signal import find_peaks

    img = membrane_rgb.astype(np.float64) / 255.0
    lab = rgb2lab(img)
    chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)
    profile = np.mean(chroma, axis=1)

    # Smooth
    if len(profile) > 10:
        kernel = np.ones(max(3, len(profile) // 20))
        kernel /= kernel.sum()
        padded = np.pad(profile, len(kernel) // 2, mode="reflect")
        profile = np.convolve(padded, kernel, mode="valid")[:h]

    sig_range = profile.max() - profile.min()
    if sig_range < 2.0:
        return False

    peaks, _ = find_peaks(profile, distance=max(3, h // 10),
                          prominence=sig_range * 0.05)

    return len(peaks) >= 2


# ---------------------------------------------------------------------------
# Backward compatibility alias
# ---------------------------------------------------------------------------

def process_image(image_path: str) -> list[MembraneROI]:
    """Alias for process_tif -- kept for backward compatibility."""
    return process_tif(image_path)


# ---------------------------------------------------------------------------
# Quick test / diagnostic entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import os

    if len(sys.argv) < 2:
        script_dir = Path(__file__).parent
        image_files = sorted(
            list(script_dir.glob("*.tif"))
            + list(script_dir.glob("*.tiff"))
            + list(script_dir.glob("*.png"))
        )
    else:
        image_files = [Path(p) for p in sys.argv[1:]]

    for img_path in image_files:
        print(f"\n{'=' * 60}")
        print(f"Processing: {img_path.name}")
        print(f"{'=' * 60}")

        try:
            image = cv2.imread(str(img_path))
            if image is None:
                from PIL import Image as PILImage
                pil_img = PILImage.open(str(img_path)).convert("RGB")
                image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            # Direct membrane detection
            membrane_boxes = detect_membranes_directly(image, n=3)
            print(f"  Direct membrane detection: {len(membrane_boxes)} found")
            for i, (x, y, bw, bh) in enumerate(membrane_boxes):
                print(f"    M{i}: bbox=({x}, {y}, {bw}, {bh})")

            strategy = (
                "direct" if len(membrane_boxes) >= 3 else "cassette-based"
            )

            # Cassette detection (for diagnostics)
            boxes = detect_cassettes(image)
            print(f"  Cassette detection: {len(boxes)} found")
            for i, (x, y, bw, bh) in enumerate(boxes):
                print(f"    C{i}: bbox=({x}, {y}, {bw}, {bh})")

            rois = process_tif(str(img_path))
            print(f"  Extracted {len(rois)} membrane ROIs"
                  f" (strategy: {strategy})")

            out_dir = img_path.parent / "output"
            os.makedirs(out_dir, exist_ok=True)

            for roi in rois:
                fname = (
                    f"{img_path.stem}_cassette{roi.cassette_idx:02d}"
                    f"_membrane.png"
                )
                out_path = out_dir / fname
                cv2.imwrite(
                    str(out_path),
                    cv2.cvtColor(roi.image, cv2.COLOR_RGB2BGR),
                )
                mh, mw = roi.image.shape[:2]
                print(f"    Saved: {fname}  ({mw}x{mh})")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    if image_files:
        print(f"\nDone. Output saved to: {image_files[0].parent / 'output'}")
