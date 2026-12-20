"""Shared figure style for the numerical illustrations of Section 6.

Colour is assigned by the job it does:

* ``ORDINAL``      one blue hue, light to dark, for an ordered cooperation level;
* ``CATEGORICAL``  four distinct hues, in fixed order, for named regimes or
                   cost components (always paired with a legend and, for lines,
                   a distinct dash pattern, so identity never rests on colour);
* ``SEQUENTIAL``   a single-hue colour map for magnitudes on a parameter square.

The two discrete palettes pass a colour-vision-deficiency separation check on a
white surface.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#8a8983"

ORDINAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
DASHES = ["-", (0, (5, 2)), (0, (1, 1.5)), (0, (5, 1.5, 1, 1.5))]
MARKERS = ["o", "s", "^", "D"]
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#eef5fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                  "#184f95", "#0d366b"])

TEXT_WIDTH_IN = 6.3   # A4 with 2.5 cm margins


def apply() -> None:
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 8.5,
        "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.markersize": 4.5,
        "legend.frameon": False, "legend.handlelength": 2.6,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
    })


def panel_label(ax, label: str, offset: float = 27.0) -> None:
    """Panel tag, e.g. (a), centred below the axis label (offset in points)."""
    ax.annotate(label, xy=(0.5, 0.0), xycoords="axes fraction", xytext=(0, -offset),
                textcoords="offset points", ha="center", va="top", color=TEXT,
                fontsize=8.5, annotation_clip=False)


def save(fig, path: Path) -> None:
    """Write the figure to the specified path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
