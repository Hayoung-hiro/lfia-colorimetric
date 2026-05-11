import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import csv


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_membrane_analysis(
    membrane_rgb: np.ndarray,
    intensity_profile: np.ndarray,
    lines: list,
    deltaE_image: np.ndarray,
    deltaE_line2_vs_line1: float,
    deltaE_line3_vs_line1: float,
    title: str = "",
    save_path: str = None,
):
    """Create a 4-panel figure for a single membrane analysis.

    Parameters
    ----------
    membrane_rgb : np.ndarray
        H x W x 3 uint8 RGB image of the membrane.
    intensity_profile : np.ndarray
        1-D array of length H; one intensity value per row (top -> bottom).
    lines : list
        List of objects (or dicts) with attributes/keys ``y_start``, ``y_end``,
        ``line_idx``, and ``label``. Both attribute-style and dict-style access
        are supported.
    deltaE_image : np.ndarray
        H x W float array of per-pixel ΔE values.
    deltaE_line2_vs_line1 : float
        Mean ΔE for Line 2 vs Line 1.
    deltaE_line3_vs_line1 : float
        Mean ΔE for Line 3 vs Line 1.
    title : str, optional
        Overall figure title.
    save_path : str, optional
        If given, the figure is saved as a PNG at this path (dpi=150).

    Layout
    ------
    Panel 1  Original membrane image with line regions highlighted
    Panel 2  Intensity profile plotted vertically (row index on y-axis)
    Panel 3  ΔE heatmap (colormap ``hot``)
    Panel 4  Text summary (ΔE vs Line 1)
    """
    # ---- Normalise line access (support both dict and object styles) ----
    def _attr(obj, key):
        if isinstance(obj, dict):
            return obj[key]
        return getattr(obj, key)

    h = membrane_rgb.shape[0]
    row_indices = np.arange(h)

    # Line highlight colours: Line1=cyan, Line2=orange, Line3=green
    line_colors = ["#00BFFF", "#FF8C00", "#32CD32", "#FFD700", "#DA70D6"]

    fig, axes = plt.subplots(
        1, 4,
        figsize=(16, 4),
        gridspec_kw={"width_ratios": [2, 1, 2, 1.5]},
    )
    fig.patch.set_facecolor("#F8F8F8")

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    # ------------------------------------------------------------------
    # Panel 1 — Original membrane image with line overlays
    # ------------------------------------------------------------------
    ax1 = axes[0]
    ax1.imshow(membrane_rgb, aspect="auto")
    ax1.set_title("Membrane Image", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Column (px)", fontsize=9)
    ax1.set_ylabel("Row (px)", fontsize=9)

    for line in lines:
        y0 = _attr(line, "y_start")
        y1 = _attr(line, "y_end")
        label = _attr(line, "label")
        idx = _attr(line, "line_idx")
        color = line_colors[idx % len(line_colors)]
        width = membrane_rgb.shape[1]
        rect = patches.Rectangle(
            (0, y0), width, y1 - y0,
            linewidth=1.5,
            edgecolor=color,
            facecolor=color,
            alpha=0.25,
            label=label,
        )
        ax1.add_patch(rect)
        ax1.text(
            2, (y0 + y1) / 2,
            label,
            color=color,
            fontsize=8,
            fontweight="bold",
            va="center",
        )

    ax1.legend(loc="upper right", fontsize=7, framealpha=0.7)

    # ------------------------------------------------------------------
    # Panel 2 — Vertical intensity profile
    # ------------------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(intensity_profile, row_indices, color="#333333", linewidth=1.2)
    ax2.set_ylim(h - 1, 0)          # top = row 0, bottom = row h-1
    ax2.set_title("Intensity\nProfile", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Intensity", fontsize=9)
    ax2.set_ylabel("Row (px, top->bottom)", fontsize=9)
    ax2.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.6)

    # Mark line boundaries as horizontal lines
    for line in lines:
        y0 = _attr(line, "y_start")
        y1 = _attr(line, "y_end")
        idx = _attr(line, "line_idx")
        color = line_colors[idx % len(line_colors)]
        ax2.axhline(y0, color=color, linewidth=1.0, linestyle="--", alpha=0.8)
        ax2.axhline(y1, color=color, linewidth=1.0, linestyle=":",  alpha=0.8)

    # ------------------------------------------------------------------
    # Panel 3 — ΔE heatmap
    # ------------------------------------------------------------------
    ax3 = axes[2]
    vmax = max(float(np.nanpercentile(deltaE_image, 98)), 1.0)
    im = ax3.imshow(
        deltaE_image,
        cmap="hot",
        aspect="auto",
        vmin=0,
        vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.set_label("ΔE (CIELAB)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    ax3.set_title("ΔE Heatmap", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Column (px)", fontsize=9)
    ax3.set_ylabel("Row (px)", fontsize=9)

    # ------------------------------------------------------------------
    # Panel 4 — Text summary (ΔE vs Line 1)
    # ------------------------------------------------------------------
    ax4 = axes[3]
    ax4.axis("off")
    ax4.set_facecolor("#F0F0F0")

    summary_lines = [
        ("ΔE vs Line 1", None),
        ("", None),
        ("Line 2 vs Line 1:", None),
        (f"  ΔE = {deltaE_line2_vs_line1:.2f}", "#FF8C00"),
        ("", None),
        ("Line 3 vs Line 1:", None),
        (f"  ΔE = {deltaE_line3_vs_line1:.2f}", "#32CD32"),
    ]

    headers = {"ΔE vs Line 1", "Line 2 vs Line 1:", "Line 3 vs Line 1:"}

    y_pos = 0.95
    for text, color in summary_lines:
        weight = "bold" if text in headers else "normal"
        size = 11 if text == "ΔE vs Line 1" else 10
        c = color if color else "#222222"
        ax4.text(
            0.05, y_pos, text,
            transform=ax4.transAxes,
            fontsize=size,
            fontweight=weight,
            color=c,
            va="top",
        )
        y_pos -= 0.10

    # ------------------------------------------------------------------
    # Finalise
    # ------------------------------------------------------------------
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------

def plot_summary_table(results: list, save_path: str = None):
    """Create a grouped bar chart of ΔE values across all membranes.

    Parameters
    ----------
    results : list[dict]
        Each dict must contain:
        ``membrane_label``, ``deltaE_L2vsL1``, ``deltaE_L3vsL1``.
    save_path : str, optional
        Output PNG path.
    """
    if not results:
        raise ValueError("results list is empty.")

    labels = [r.get("membrane_label", "unknown") for r in results]
    l2_vals = [r["deltaE_L2vsL1"] for r in results]
    l3_vals = [r["deltaE_L3vsL1"] for r in results]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.9), 6))
    fig.patch.set_facecolor("#F8F8F8")

    bars_l2 = ax.bar(x - width / 2, l2_vals, width,
                     label="Line2 vs Line1", color="#FF8C00", edgecolor="white", linewidth=0.7)
    bars_l3 = ax.bar(x + width / 2, l3_vals, width,
                     label="Line3 vs Line1", color="#32CD32", edgecolor="white", linewidth=0.7)

    # Value labels on top of each bar
    for bar in (*bars_l2, *bars_l3):
        h = bar.get_height()
        if h is not None:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.05, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7, color="#333333")

    ax.set_xlabel("Membrane", fontsize=11)
    ax.set_ylabel("ΔE (CIELAB)", fontsize=11)
    ax.set_title("ΔE Summary — All Membranes", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.legend(fontsize=10, framealpha=0.8)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------

def plot_debug_cassettes(
    image: np.ndarray,
    cassette_boxes: list,
    save_path: str = None,
):
    """Debug visualisation showing detected cassette bounding boxes.

    Parameters
    ----------
    image : np.ndarray
        Full H x W x 3 uint8 RGB image.
    cassette_boxes : list
        List of ``(x, y, w, h)`` tuples in OpenCV convention (origin top-left).
    save_path : str, optional
        Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor("#F8F8F8")

    ax.imshow(image, aspect="equal")
    ax.set_title(
        f"Detected Cassettes — {len(cassette_boxes)} found",
        fontsize=13, fontweight="bold",
    )
    ax.set_xlabel("Column (px)", fontsize=10)
    ax.set_ylabel("Row (px)", fontsize=10)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(cassette_boxes), 1)))

    for idx, (bx, by, bw, bh) in enumerate(cassette_boxes):
        color = colors[idx % len(colors)]
        rect = patches.Rectangle(
            (bx, by), bw, bh,
            linewidth=2,
            edgecolor=color,
            facecolor="none",
            label=f"Cassette {idx}",
        )
        ax.add_patch(rect)
        ax.text(
            bx + 4, by + 16,
            f"C{idx}",
            color=color,
            fontsize=10,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.6, pad=1, edgecolor="none"),
        )

    ax.legend(loc="upper right", fontsize=9, framealpha=0.8)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


# ---------------------------------------------------------------------------

def save_results_csv(results: list, save_path: str):
    """Save analysis results to a CSV file.

    Parameters
    ----------
    results : list[dict]
        Each dict should contain:
        ``source_file``, ``cassette_idx``, ``membrane_label``,
        ``line1_L``, ``line1_a``, ``line1_b``,
        ``line2_L``, ``line2_a``, ``line2_b``,
        ``line3_L``, ``line3_a``, ``line3_b``,
        ``deltaE_L2vsL1``, ``deltaE_L2vsL1_std``,
        ``deltaE_L3vsL1``, ``deltaE_L3vsL1_std``.
    save_path : str
        Destination CSV path (parent directories are created if missing).
    """
    columns = [
        "source_file",
        "cassette_idx",
        "membrane_label",
        "line1_L",
        "line1_a",
        "line1_b",
        "line2_L",
        "line2_a",
        "line2_b",
        "line3_L",
        "line3_a",
        "line3_b",
        "deltaE_L2vsL1",
        "deltaE_L2vsL1_std",
        "deltaE_L3vsL1",
        "deltaE_L3vsL1_std",
        "status",
        "line_statuses",
    ]

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            safe_row = {col: row.get(col, "") for col in columns}
            writer.writerow(safe_row)
