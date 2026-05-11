<!-- Generated: 2026-04-07 | Updated: 2026-05-08 (anchor-based detection redesign) -->

# lfia-colorimetric

## Purpose
Automated CIELAB color space analysis pipeline for Lateral Flow Immunoassay (LFIA) cassette images. Takes photos of LFIA cassettes on a dark background, detects cassettes and membrane strips, identifies 3 colored lines per membrane, and quantifies color differences (DeltaE) in CIELAB space. Outputs per-membrane CSV data and multi-panel visualizations.

## Key Files

| File | Description |
|------|-------------|
| `main.py` | CLI entry point — orchestrates the full pipeline: image discovery, per-file analysis, CSV/visualization output |
| `kit_spec.py` | KitSpec dataclass and the default LFIA_STANDARD instance — kit-physical fractions shared by strip_detector and band_analyzer (frozen + named + dataclasses.replace pattern). See `docs/cassette_detection_design.md` §9 |
| `result_schema.py` | AnalysisRecord dataclass — single source of truth for CSV row schema. `from_result()` / `from_error()` factories unify success/failure into one shape with all-optional analysis fields.  Column reference: `docs/csv_schema.md` |
| `strip_detector.py` | Anchor-based cassette detection (hypothesize-and-verify). Pink membrane is the primary anchor; S-well and white outline serve as fallbacks. Membrane is cropped via fixed physical-ratio fractions inside the verified cassette |
| `band_analyzer.py` | CIELAB analysis module — chroma profile computation, spacing-aware 3-line peak detection (scipy), DeltaE calculation vs reference Line 1 |
| `visualizer.py` | Visualization module — 4-panel per-membrane analysis plots, summary bar chart, debug cassette overlay, CSV export |
| `docs/cassette_detection_design.md` | Full design rationale for the anchor-based pipeline (2026-05-08 redesign) |
| `pyproject.toml` | Project metadata and dependencies (name: `lfia-colorimetric`, Python >=3.10) |
| `requirements.txt` | Pip-installable dependencies (opencv, scikit-image, scipy, numpy, matplotlib, Pillow, pandas) |
| `README.md` | User-facing documentation with usage, method description, and references |
| `README.txt` | Korean-language quick-start usage guide |
| `.gitignore` | Excludes `__pycache__/`, `output*/`, `.omc/`, build artifacts, `.env` |

## Subdirectories

| Directory | Purpose |
|-----------|---------|
| `test/` | Test dataset — TIF images and analysis output runs (see `test/AGENTS.md`) |
| `output/` | Default output directory for root-level runs (gitignored) |

## For AI Agents

### Working In This Directory

- **Pipeline flow**: `main.py` -> `strip_detector.process_tif()` -> `band_analyzer.analyze_membrane()` -> `visualizer.plot_*()` / `save_results_csv()`
- **Detection strategy** in `strip_detector.py`: anchor-based hypothesize-and-verify. The pink membrane is the primary anchor; the cassette bbox is derived by fixed physical ratios (`PINK_HEIGHT_FRAC=0.58`, `PINK_CENTER_FRAC=0.59`, cassette aspect 2.30). Verification scoring rejects partial cassettes. Fallback chain: pink → S-well → white outline. The membrane is cropped at fractions 0.45–0.95 of the cassette height with 15% horizontal padding
- **Color space**: All quantitative analysis uses CIELAB (perceptually uniform). RGB->LAB conversion via `skimage.color.rgb2lab`. DeltaE = Euclidean distance in LAB space
- **Central 60% rule**: Measurements use the central 60% of each line region (20% margin each side) to avoid edge artifacts — see `CENTRAL_MARGIN = 0.20` in `band_analyzer.py`
- **Image coordinate convention**: OpenCV uses BGR; PIL/matplotlib use RGB. Conversions happen at module boundaries (`strip_detector` outputs RGB, receives BGR from `cv2.imread`)
- The 3 lines are always ordered top-to-bottom: Line 1 (reference), Line 2 (test), Line 3 (test). DeltaE is always computed relative to Line 1

### Testing Requirements

- Run `python main.py` with a TIF/PNG file containing LFIA cassettes on a black background
- Verify output directory contains: `*_membrane.png`, `*_analysis.png`, `summary_deltaE.png`, `results.csv`
- Test images are available in `test/` directory (16 TIF files with varying dilution ratios and incubation times)
- `strip_detector.py` has a standalone `__main__` diagnostic mode: `python strip_detector.py [image.tif]`

### Common Patterns

- Data classes (`@dataclass`) for structured data flow: `Anchor`, `CassetteDetection`, `MembraneROI`, `LineRegion`, `AnalysisResult`
- Anchor-based hypothesize-and-verify: pink membrane primary, S-well and white outline fallbacks, with score-based confidence labeling (`high`/`low`/`fallback`)
- Spacing + position prior peak selection (`_select_triplet_by_spacing`) in `detect_lines()` to exclude lane marks and bottom-shadow shifts
- Adaptive peak detection with profile-relative strength thresholds in `detect_lines()`
- Central-band integrity check in `analyze_membrane()` to flag broken bands (chroma only at row edges) as MISSING
- Morphological operations (open/close/erode/dilate) for noise removal throughout `strip_detector.py`

## Dependencies

### External
- `opencv-python-headless` >=4.8 — Image loading, BGR/HSV conversion, thresholding, contour detection, morphological operations
- `scikit-image` >=0.22 — `rgb2lab` CIELAB conversion
- `scipy` >=1.11 — `find_peaks`, `peak_widths` for line/band detection
- `numpy` >=1.24 — Array operations throughout
- `matplotlib` >=3.7 — Visualization (4-panel analysis, bar chart, debug overlay)
- `Pillow` >=10.0 — Fallback image loading, membrane PNG export
- `pandas` >=2.0 — Listed in requirements.txt (not directly imported in core modules)

<!-- MANUAL: Any manually added notes below this line are preserved on regeneration -->
