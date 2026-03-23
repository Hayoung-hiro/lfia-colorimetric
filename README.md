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

## Image preparation

For best results:
- Place cassettes on a **black background**
- Cassettes should be **fully visible** (not cut off at edges)
- Avoid overlapping cassettes
- TIF or PNG format supported

## Method

- Color space: CIELAB (perceptually uniform)
- Line detection: Chroma profile peak finding
- DeltaE: Euclidean distance in LAB space, Line 1 as reference
- Measurement region: Central 60% of each line (avoids edge artifacts)

## References

1. Jin, S.-A., Heo, Y., Lin, L.-K., Deering, A.J., Chiu, G.T.-C., Allebach, J.P. & Stanciu, L.A. (2017). Gold decorated polystyrene particles for lateral flow immunodetection of *Escherichia coli* O157:H7. *Microchimica Acta*, 184(12), 4879-4886. https://doi.org/10.1007/s00604-017-2524-5
   - *First application of CIELAB color space analysis to LFIA quantification*

2. Wang, Z., Yu, Y.-C., Ji, X., Ding, Y., Deering, A.J., Chiu, G.T.-C., Allebach, J.P. & Stanciu, L.A. (2026). Rapid, quantitative lateral flow immunoassay using polystyrene-gold composite nanoparticles and CIELAB analysis for on-site detection of *Listeria monocytogenes* in food samples. *Microchimica Acta*, 193, 50. https://doi.org/10.1007/s00604-025-07795-6
   - *Direct reference for the image analysis pipeline implemented in this tool*
