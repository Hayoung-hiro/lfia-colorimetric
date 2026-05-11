"""
Kit Specification — physical ratios of one LFIA cassette model.

A ``KitSpec`` captures the kit-intrinsic geometry that ``strip_detector``
uses to derive cassette bbox from anchors, and that ``band_analyzer``
uses to locate the three bands inside a cropped membrane.  Every value
is dimensionless (a fraction of the cassette or membrane size) except
``band_gap_px_range`` which is pixel-scaled to the dataset's typical
camera resolution.

Camera-dependent thresholds (HSV ranges, pixel-size filters, peak
strength) live in the modules that own those algorithms — they are
not kit-physical facts.

Swap pattern (frozen + named + replace):

    from kit_spec import LFIA_STANDARD
    from dataclasses import replace

    # Use the default kit
    rois = process_tif(image, kit=LFIA_STANDARD)

    # One-off calibration in a notebook
    kit_b = replace(LFIA_STANDARD, pink_y_center_frac=0.62)
    rois = process_tif(image, kit=kit_b)

    # New cassette model — define a sibling instance
    NEW_KIT = KitSpec(cassette_w_over_h=..., ...)
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class KitSpec:
    """Kit-intrinsic physical ratios for one LFIA cassette model.

    Fractions are relative to the cassette outer bbox unless noted.
    """

    # Cassette outer geometry
    cassette_w_over_h: float          # W/H of the outer cassette rectangle

    # Membrane crop fractions (used when pink anchor is unavailable
    # and we fall back to a fixed-fraction crop within the cassette)
    membrane_y_frac: tuple[float, float]   # (top, bot) y-fractions of cassette H
    membrane_x_pad_frac: float             # horizontal padding fraction

    # Pink anchor position within the cassette
    pink_y_center_frac: float         # pink center y as fraction of cassette H
    pink_height_frac: float           # pink height as fraction of cassette H

    # S-well position within the cassette
    s_well_y_center_frac: float       # S-well center y as fraction of cassette H
    s_well_region_frac: float         # S-well search region height as fraction of cassette H
    s_well_x_range: tuple[float, float]    # (lo, hi) S-well x-fractions of cassette W

    # Band layout within the cropped membrane
    band_line_fracs: tuple[float, float, float]   # (L1, L2, L3) y-fractions of membrane H
    band_gap_px_range: tuple[int, int]            # (min, max) inter-band gap in pixels
    band_gap_ratio_range: tuple[float, float]     # (min, max) gap12 / gap23


# Default kit instance, calibrated against test_0508 (n=129 membranes).
LFIA_STANDARD = KitSpec(
    cassette_w_over_h=1.0 / 2.30,
    membrane_y_frac=(0.45, 0.95),
    membrane_x_pad_frac=0.15,
    pink_y_center_frac=0.59,
    pink_height_frac=0.58,
    s_well_y_center_frac=0.93,
    s_well_region_frac=0.14,
    s_well_x_range=(0.20, 0.80),
    band_line_fracs=(0.27, 0.49, 0.70),
    band_gap_px_range=(35, 50),
    band_gap_ratio_range=(0.7, 1.4),
)
