"""
LFIA Membrane Image Analysis Pipeline
======================================
Automated CIELAB color space analysis for lateral flow immunoassay cassette images.

Input:  TIF/PNG files (photos of LFIA cassettes on dark background).
Output: Per-membrane ΔE values (Line 2 vs Line 1, Line 3 vs Line 1),
        cropped membrane images, analysis visualizations, and CSV.

Usage:
    python main.py                          # Process all TIF/PNG in current dir
    python main.py image1.tif image2.tif    # Process specific files
    python main.py --input ./data --output ./results   # Custom directories
"""

import argparse
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from kit_spec import LFIA_STANDARD
from strip_detector import process_tif, MembraneROI
from band_analyzer import analyze_membrane, AnalysisResult
from visualizer import (
    plot_membrane_analysis,
    plot_summary_table,
    save_results_csv,
)


def make_membrane_label(roi: MembraneROI) -> str:
    src = Path(roi.source_file).stem
    return f"{src}_C{roi.cassette_idx}"


def analyze_file(
    image_path: str,
    output_dir: Path,
    n_cassettes: int = 3,
) -> list[dict]:
    """Process a single image through the full pipeline."""
    print(f"\n{'='*60}")
    print(f"Processing: {Path(image_path).name}")
    print(f"{'='*60}")

    rois = process_tif(image_path, n_cassettes=n_cassettes, kit=LFIA_STANDARD)
    n_found = max((r.cassette_idx for r in rois), default=-1) + 1
    print(f"  Found {len(rois)} membrane(s) from {n_found} cassette(s)")

    results = []
    for roi in rois:
        label = make_membrane_label(roi)
        print(f"  Analyzing {label}...", end=" ")

        try:
            analysis: AnalysisResult = analyze_membrane(roi.image, kit=LFIA_STANDARD)

            l1_L, l1_a, l1_b = analysis.line1_mean_lab
            l2_L, l2_a, l2_b = analysis.line2_mean_lab
            l3_L, l3_a, l3_b = analysis.line3_mean_lab

            result = {
                "source_file":       roi.source_file,
                "cassette_idx":      roi.cassette_idx,
                "membrane_label":    label,
                "line1_L": round(l1_L, 4), "line1_a": round(l1_a, 4), "line1_b": round(l1_b, 4),
                "line2_L": round(l2_L, 4), "line2_a": round(l2_a, 4), "line2_b": round(l2_b, 4),
                "line3_L": round(l3_L, 4), "line3_a": round(l3_a, 4), "line3_b": round(l3_b, 4),
                "deltaE_L2vsL1":     round(analysis.deltaE_line2_vs_line1, 4),
                "deltaE_L2vsL1_std": round(analysis.deltaE_line2_vs_line1_std, 4),
                "deltaE_L3vsL1":     round(analysis.deltaE_line3_vs_line1, 4),
                "deltaE_L3vsL1_std": round(analysis.deltaE_line3_vs_line1_std, 4),
                "status":            analysis.status,
                "line_statuses":     "|".join(analysis.line_statuses),
            }
            results.append(result)

            print(
                f"dE(L2vsL1)={analysis.deltaE_line2_vs_line1:.2f}, "
                f"dE(L3vsL1)={analysis.deltaE_line3_vs_line1:.2f}"
            )

            # Save cropped membrane image
            Image.fromarray(roi.image).save(str(output_dir / f"{label}_membrane.png"))

            # Per-membrane visualization
            fig = plot_membrane_analysis(
                membrane_rgb=roi.image,
                intensity_profile=analysis.intensity_profile,
                lines=analysis.lines,
                deltaE_image=analysis.deltaE_image,
                deltaE_line2_vs_line1=analysis.deltaE_line2_vs_line1,
                deltaE_line3_vs_line1=analysis.deltaE_line3_vs_line1,
                title=label,
                save_path=str(output_dir / f"{label}_analysis.png"),
            )
            plt.close(fig)

        except Exception as e:
            print(f"FAILED: {e}")
            traceback.print_exc()
            results.append({
                "source_file": roi.source_file,
                "cassette_idx": roi.cassette_idx,
                "membrane_label": label,
                "line1_L": None, "line1_a": None, "line1_b": None,
                "line2_L": None, "line2_a": None, "line2_b": None,
                "line3_L": None, "line3_a": None, "line3_b": None,
                "deltaE_L2vsL1": None, "deltaE_L2vsL1_std": None,
                "deltaE_L3vsL1": None, "deltaE_L3vsL1_std": None,
                "error": str(e),
            })

    return results


def find_images(input_dir: Path) -> list[Path]:
    """Find TIF/PNG images in the input directory."""
    image_files = sorted(input_dir.glob("*.tif"))
    if not image_files:
        image_files = sorted(input_dir.glob("*.tiff"))
    if not image_files:
        print("No TIF files found — falling back to PNG.")
        image_files = sorted(input_dir.glob("*.png"))
    return image_files


def main():
    parser = argparse.ArgumentParser(
        description="LFIA membrane CIELAB ΔE analysis pipeline",
    )
    parser.add_argument(
        "files", nargs="*",
        help="Image files to process (TIF or PNG). "
             "If omitted, processes all images in --input directory.",
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=None,
        help="Input directory containing TIF/PNG files (default: script directory)",
    )
    parser.add_argument(
        "--output", "-o", type=Path, default=None,
        help="Output directory for results (default: <input>/output)",
    )
    parser.add_argument(
        "--n-cassettes", "-n", type=int, default=3,
        help="Expected number of fully-visible cassettes per image "
             "(default: 3)",
    )
    args = parser.parse_args()

    # Determine input files
    if args.files:
        image_files = [Path(f) for f in args.files]
    else:
        input_dir = args.input or Path(__file__).parent
        image_files = find_images(input_dir)

    if not image_files:
        print("No image files found.")
        sys.exit(1)

    # Determine output directory
    if args.output:
        output_dir = args.output
    else:
        output_dir = image_files[0].parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    ext = image_files[0].suffix.upper()
    print(f"Found {len(image_files)} {ext} file(s): {[f.name for f in image_files]}")
    print(f"Output: {output_dir}")
    print(f"\n  NOTE: Best results with black background + white cassettes.")

    all_results = []
    for img_path in image_files:
        results = analyze_file(
            str(img_path), output_dir, n_cassettes=args.n_cassettes,
        )
        all_results.extend(results)

    valid_results = [r for r in all_results if r.get("deltaE_L2vsL1") is not None]

    if valid_results:
        print(f"\n{'='*60}")
        print("Generating summary...")
        fig = plot_summary_table(
            valid_results,
            save_path=str(output_dir / "summary_deltaE.png"),
        )
        plt.close(fig)

        csv_path = output_dir / "results.csv"
        save_results_csv(all_results, str(csv_path))
        print(f"  Results saved to: {csv_path}")

    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"  Total membranes: {len(all_results)}")
    print(f"  Successful: {len(valid_results)}")
    print(f"  Failed: {len(all_results) - len(valid_results)}")
    print(f"  Output: {output_dir}")

    if valid_results:
        print(f"\n  --- DeltaE Summary ---")
        for r in valid_results:
            print(
                f"  {r['membrane_label']:>20s}  "
                f"dE(L2vsL1)={r['deltaE_L2vsL1']:6.3f}  "
                f"dE(L3vsL1)={r['deltaE_L3vsL1']:6.3f}"
            )

    return all_results


if __name__ == "__main__":
    results = main()
