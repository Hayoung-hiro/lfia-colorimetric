# results.csv — Column Reference

`main.py` writes one row per detected membrane to `output/results.csv`.
The schema is defined by `AnalysisRecord` in `result_schema.py` — adding
or removing a column there propagates automatically to the CSV.

A failed analysis still gets a row: identity + cassette metadata are
populated, the analysis fields are empty (CSV `""`, parsed as `NA` in
R / `NaN` in pandas), and `error` carries the exception message.

## Column groups

### 1. Identity (3 columns)

| Column | Type | Meaning |
|---|---|---|
| `source_file` | str | Original TIF / PNG filename (e.g. `260428_test_2_20min.tif`) |
| `cassette_idx` | int | Cassette index within the image, 0-based, sorted left-to-right |
| `membrane_label` | str | `{file_stem}_C{cassette_idx}` — unique row key (e.g. `260428_test_2_20min_C1`) |

### 2. Cassette detection metadata (3 columns)

Surfaces *how* the cassette was located and how confident the detector
was — useful for QC and for excluding low-confidence detections from
downstream analysis.

| Column | Type | Values | Meaning |
|---|---|---|---|
| `anchor_type` | str | `pink` / `s_well` / `outline` | Which anchor located the cassette.  `pink` is the primary (high-quality) path; `s_well` and `outline` are fallbacks. |
| `confidence` | str | `high` / `low` / `fallback` | Score-based confidence label. `high` = pink + band signal pass; `fallback` = no anchor verification. |
| `cassette_score` | float | usually 8.0 | Raw verification score from `verify_cassette_structure`. |

Typical filter for downstream analysis:

```python
df = df[df['confidence'] == 'high']
```

### 3. Per-line Lab values (9 columns)

Mean CIELAB values inside each line's **central rectangle** (central
60% of width × central 60% of line region height).  The central
rectangle is the same patch used for DeltaE calculation, so the Lab
means here describe exactly what DeltaE compares.

| Column | Type | Range | Meaning |
|---|---|---|---|
| `line1_L`, `line1_a`, `line1_b` | float | L: [0, 100]; a, b: ~[-128, 127] | Line 1 (top, control) |
| `line2_L`, `line2_a`, `line2_b` | float | same | Line 2 (middle, test) |
| `line3_L`, `line3_a`, `line3_b` | float | same | Line 3 (bottom, test) |

These let you derive any Lab-based metric downstream:

```r
# R / dplyr
df %>%
  mutate(
    chroma_l2 = sqrt(line2_a^2 + line2_b^2),
    hue_l2    = atan2(line2_b, line2_a) * 180 / pi,
    delta_L_21 = line2_L - line1_L
  )
```

### 4. DeltaE results (4 columns)

DeltaE (CIE76) — Euclidean distance in Lab space, measured as
*mean per-pixel ΔE* inside each test line's central rectangle, with
Line 1's mean Lab serving as the reference point.  See the README
"Method" section for the rationale.

| Column | Type | Meaning |
|---|---|---|
| `deltaE_L2vsL1` | float | Mean ΔE of Line 2 region pixels vs Line 1 mean Lab |
| `deltaE_L2vsL1_std` | float | Std dev of those per-pixel ΔE values (within-band uniformity) |
| `deltaE_L3vsL1` | float | Same for Line 3 |
| `deltaE_L3vsL1_std` | float | Std dev for Line 3 |

**Use the mean as the quantitative signal; use the std as an
uncertainty estimate.**  A large std relative to mean indicates an
uneven stain — flag for visual review even when `status == "OK"`.

### 5. Band integrity status (4 columns)

| Column | Type | Values | Meaning |
|---|---|---|---|
| `status` | str | see below | Overall status, composed from per-line statuses (worst-priority) |
| `line1_status` | str | `OK` / `WIDE` / `WEAK` / `MISSING` | Per-line status |
| `line2_status` | str | same | Per-line status |
| `line3_status` | str | same | Per-line status |

Per-line status values:

| Value | Meaning |
|---|---|
| `OK` | Peak detected in the narrow position window with adequate chroma |
| `WIDE` | Peak detected only in the wider fallback window (geometry less reliable) |
| `WEAK` | Peak chroma below 40% of the strongest band's chroma (faded line) |
| `MISSING` | No peak found, or the central rectangle is dominated by bright non-band pixels (broken band) |

Overall `status` priority: `MISSING > WIDE > WEAK > OK`.  When multiple
lines hit the same worst status, they are concatenated:

```
OK                  # all lines OK
L1_WEAK             # only Line 1 is WEAK
L2+L3_MISSING       # Lines 2 and 3 both MISSING
```

Typical filtering pattern:

```python
# Keep rows where all three lines are valid for DeltaE quantification
clean = df[df['status'] == 'OK']

# Investigate broken bands separately
broken = df[df['line1_status'] == 'MISSING']
```

### 6. Error (1 column)

| Column | Type | Meaning |
|---|---|---|
| `error` | str | Python exception message on analysis failure; `""` (empty) on success |

A row with non-empty `error` has all analysis columns empty.  Useful
to triage which input images failed and why.

---

## Worked example — load + filter + dose-response prep (R)

```r
library(tidyverse)

df <- read_csv("output/results.csv", na = c("", "NA"))

# Parse metadata out of source_file
df <- df %>%
  mutate(
    date     = str_extract(source_file, "^\\d{6}"),
    sample   = str_extract(source_file, "(?<=_)[^_]+(?=_\\d+min)"),
    time_min = as.integer(str_extract(source_file, "(?<=_)\\d+(?=min)")),
  )

# Keep high-confidence, fully detected rows
clean <- df %>%
  filter(
    is.na(error),
    confidence == "high",
    status == "OK"
  )

# Dose-response: mean DeltaE per sample
clean %>%
  group_by(sample, time_min) %>%
  summarise(
    n          = n(),
    dE2_mean   = mean(deltaE_L2vsL1),
    dE2_sd     = sd(deltaE_L2vsL1),
    .groups    = "drop"
  )
```

## Worked example — same in Python / pandas

```python
import pandas as pd

df = pd.read_csv("output/results.csv")

clean = df.query(
    "error.isna() and confidence == 'high' and status == 'OK'"
)

summary = (
    clean
    .groupby(["source_file"])
    .agg(
        n=("deltaE_L2vsL1", "size"),
        dE2_mean=("deltaE_L2vsL1", "mean"),
        dE2_sd=("deltaE_L2vsL1", "std"),
    )
)
```

---

## Schema versioning

The schema is defined in `result_schema.AnalysisRecord` (a Python
dataclass).  CSV columns are emitted in the order the dataclass fields
are declared.  Adding a new column at the end is backward-compatible
for column-name-based readers (`read_csv`, `pd.read_csv`); column-
position-based readers should be re-pointed at the header row.
