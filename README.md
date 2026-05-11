# lfia-colorimetric

Automated CIELAB color analysis for LFIA (Lateral Flow Immunoassay) cassette images.

## What it does

Extracts quantitative color differences (DeltaE) between colored lines on LFIA test strips.

```
TIF image (black background + white cassettes)
  -> Cassette detection
  -> Membrane extraction
  -> 3-Line detection (CIELAB chroma)
  -> DeltaE calculation (Line 2 vs Line 1, Line 3 vs Line 1)
  -> CSV + visualization output
```

## Requirements

- Python >= 3.10
- Black background behind white cassettes (for reliable detection)

## Installation

```bash
git clone https://github.com/Hayoung-hiro/lfia-colorimetric.git
cd lfia-colorimetric
pip install -r requirements.txt
```

## Usage

```bash
# Process all TIF files in current directory
python main.py

# Process specific files
python main.py image1.tif image2.tif

# Specify input/output directories
python main.py --input ./data --output ./results

# Mix: specific files + custom output
python main.py file1.tif file2.tif --output ./my_results
```

## Output

```
output/
├── *_membrane.png        # Cropped membrane strip images
├── *_analysis.png        # 4-panel analysis (image, chroma profile, DeltaE heatmap, summary)
├── summary_deltaE.png    # Bar chart comparing all membranes
└── results.csv           # Quantitative data (per-line LAB values + DeltaE)
```

`results.csv` contains 24 columns grouped as: **identity** (file/cassette
index), **cassette detection metadata** (anchor type / confidence /
score), **per-line Lab values** (9 cols), **DeltaE results** (mean + std
for L2-vs-L1 and L3-vs-L1), **band integrity status** (overall +
per-line), and **error** (failure slot).  See
[docs/csv_schema.md](docs/csv_schema.md) for the full column reference
and R / pandas usage examples.

## Image preparation

For best results:
- Place cassettes on a **black background**
- Cassettes should be **fully visible** (not cut off at edges)
- Avoid overlapping cassettes
- TIF or PNG format supported

## Method

### Color space — CIELAB

RGB is device-dependent and perceptually non-uniform — equal RGB
distances do not correspond to equal visual differences.  CIELAB
(CIE 1976 L\*a\*b\*) is *perceptually uniform*: the Euclidean distance
between two Lab coordinates approximates the difference a human eye
would actually perceive.

- `L*` ∈ [0, 100]: lightness
- `a*`: green ↔ red axis
- `b*`: blue ↔ yellow axis

### Line detection

Chroma profile (`sqrt(a²+b²)`) peak finding with kit-physical
spacing + position priors.  Each detected line carries a `status`:
`OK` / `WIDE` / `WEAK` / `MISSING`.  A central-band integrity check
flags bands whose chroma survives only at the row's edges (broken
band, cassette physical defect) as `MISSING` even when peak detection
nominally passed.

### DeltaE — Line 1 as reference

The LFIA cassette has a **control line** (Line 1) that stains at a
fixed intensity independent of analyte concentration, plus two **test
lines** (Lines 2, 3) whose stain scales with concentration.  We
quantify each test line by its color *distance* from the control:

$$\Delta E = \sqrt{(L_2^{\ast} - L_1^{\ast})^2 + (a_2^{\ast} - a_1^{\ast})^2 + (b_2^{\ast} - b_1^{\ast})^2}$$

The control line acts as a natural normalization anchor: it absorbs
per-image variation in illumination and camera exposure that would
otherwise contaminate raw Lab comparisons across cassettes.  Choosing
the control line over a background patch also removes the need to
locate "blank membrane" — Line 1 is always present and well-defined
by the kit geometry.

The reported `deltaE_L2vsL1` is the *mean per-pixel* ΔE inside the
Line 2 central rectangle, with `_std` capturing within-band stain
uniformity (a useful uncertainty estimate alongside the mean).

### Measurement region

Central 60% of each line in both axes (20% margin each side) — avoids
edge artifacts from line region boundaries and from the white plastic
frame at membrane edges.

### Practical interpretation

| ΔE | Visual meaning |
|---|---|
| < 1 | Just-noticeable difference (lab conditions) |
| 1-2 | Trained observer can distinguish |
| 2-3 | Easily distinguishable to untrained eye |
| > 5 | Clearly different colors |

## References

1. Jin, S.-A., Heo, Y., Lin, L.-K., Deering, A.J., Chiu, G.T.-C., Allebach, J.P. & Stanciu, L.A. (2017). Gold decorated polystyrene particles for lateral flow immunodetection of *Escherichia coli* O157:H7. *Microchimica Acta*, 184(12), 4879-4886. https://doi.org/10.1007/s00604-017-2524-5
   - *First application of CIELAB color space analysis to LFIA quantification*

2. Wang, Z., Yu, Y.-C., Ji, X., Ding, Y., Deering, A.J., Chiu, G.T.-C., Allebach, J.P. & Stanciu, L.A. (2026). Rapid, quantitative lateral flow immunoassay using polystyrene-gold composite nanoparticles and CIELAB analysis for on-site detection of *Listeria monocytogenes* in food samples. *Microchimica Acta*, 193, 50. https://doi.org/10.1007/s00604-025-07795-6
   - *Direct reference for the image analysis pipeline implemented in this tool*
