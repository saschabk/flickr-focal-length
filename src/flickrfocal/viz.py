"""Shared chart styling and chart helpers (matplotlib, light surface).

Used by scripts/06_eda.py (saves PNGs) and notebooks/eda_results.ipynb (shows inline).

Colors are the pre-validated reference palette:
  * image types are categorical -> fixed slots 1-4, same color for a type in every chart
  * camera types are a second categorical set -> slots 5-7, so they never borrow a type's color
  * focal buckets are ORDERED -> one-hue (blue) ordinal ramp, light = wide, dark = long
Every chart also has a CSV / table with its numbers (table view).
"""
import sys

import matplotlib

if "ipykernel" not in sys.modules:  # scripts render off-screen; notebooks keep the inline backend
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

TYPE_COLORS = {  # categorical slots 1-4, fixed order, never cycled
    "portrait": "#2a78d6",
    "landscape": "#eb6834",
    "mix": "#1baf7a",
    "other": "#eda100",
}
CAMS = {"ilc": "Interchangeable-lens", "compact": "Compact / bridge", "phone": "Smartphone"}
CAM_COLORS = {"ilc": "#e87ba4", "compact": "#008300", "phone": "#6250d6"}  # categorical slots 5-7
# ordinal ramp for the 6 focal buckets (blue 250 -> 700; 250 is the lightest legal ordinal step)
BUCKET_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
COMMON_MM = [14, 24, 35, 50, 85, 135, 200, 400, 800]


def label_ink(hex_color: str) -> str:
    """Ink for text placed inside a fill: white, except dark ink on light fills."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return INK if lum > 0.55 else "#ffffff"


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def mm_axis(ax, lo: float = 8, hi: float = 2000, label: bool = True) -> None:
    """Log-scale x axis labeled at familiar focal lengths."""
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(plt.FixedLocator([v for v in COMMON_MM if lo <= v <= hi]))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if label:
        ax.set_xlabel("Focal length, 35mm-equivalent (mm, log scale)")


def _top_legend(ax, n):
    ax.legend(ncol=min(6, n), loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5,
              handlelength=1.0, columnspacing=1.0, borderaxespad=0.3)


def stacked_share(ax, row_labels, shares, colors, seg_labels, title, legend=True):
    """100% stacked horizontal bars, 2px surface gaps, selective direct labels (>= 6%)."""
    y = np.arange(len(row_labels))
    left = np.zeros(len(row_labels))
    for j, (c, name) in enumerate(zip(colors, seg_labels)):
        w = shares[:, j]
        ax.barh(y, w, left=left, height=0.62, color=c, edgecolor=SURFACE, linewidth=2, label=name)
        for i in range(len(y)):
            if w[i] >= 0.06:
                ax.text(left[i] + w[i] / 2, y[i], f"{w[i]:.0%}", ha="center", va="center",
                        fontsize=8.5, color=label_ink(c))
        left += w
    ax.set_yticks(y, row_labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, pad=28 if legend else 6, fontsize=12 if legend else 10.5)
    if legend:
        _top_legend(ax, len(seg_labels))


def stacked_columns(ax, x, shares, colors, seg_labels, title):
    """100% stacked columns over time (one column per year)."""
    bottom = np.zeros(len(x))
    for j, (c, name) in enumerate(zip(colors, seg_labels)):
        ax.bar(x, shares[:, j], bottom=bottom, width=0.86, color=c, edgecolor=SURFACE, linewidth=0.8, label=name)
        bottom += shares[:, j]
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xticks(x[::2], [str(v) for v in x[::2]])
    ax.set_xlim(x.min() - 0.6, x.max() + 0.6)
    ax.set_title(title, pad=28)
    _top_legend(ax, len(seg_labels))


def ci_dots(ax, categories, series, colors, title, ylabel="Share of photos"):
    """Dodged dots with 95% CI whiskers.

    series: {name: (share[], lo[], hi[])} aligned to `categories`. <= 4 series get direct labels
    at their last point as well as the legend, so identity is never color-only.
    """
    k = len(series)
    x = np.arange(len(categories))
    width = 0.62
    offs = (np.arange(k) - (k - 1) / 2) * (width / max(1, k))
    ends = []  # (y, name, x) of each series' last point, for de-collided direct labels
    for (name, (s, lo, hi)), c, o in zip(series.items(), colors, offs):
        s, lo, hi = (np.asarray(v, dtype=float) for v in (s, lo, hi))
        ax.vlines(x + o, lo, hi, color=c, linewidth=2, alpha=0.55)
        ax.plot(x + o, s, "o", ms=7, color=c, markeredgecolor=SURFACE, markeredgewidth=1.5, label=name, zorder=3)
        if np.isfinite(s).any():
            j = int(np.max(np.flatnonzero(np.isfinite(s))))
            ends.append((s[j], name, x[j] + o))
    ax.set_xticks(x, categories)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(bottom=0)
    if 0 < k <= 4:  # direct labels right of the last category, spread so they never overlap
        lo_y, hi_y = ax.get_ylim()
        gap, last, tx = 0.065 * (hi_y - lo_y), -np.inf, x[-1] + width / 2 + 0.25
        for y, name, xp in sorted(ends):
            ty = max(y, last + gap)
            last = ty
            ax.annotate(name, (xp, y), xytext=(tx, ty), textcoords="data", va="center", fontsize=8.5,
                        color=INK_2, arrowprops=dict(arrowstyle="-", color=BASELINE, lw=0.8, shrinkA=0, shrinkB=4))
        ax.set_xlim(-0.5, x[-1] + 1.35)
        ax.set_ylim(0, max(hi_y, last + gap / 2))
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_title(title, pad=28)
    _top_legend(ax, k)


def range_plot(ax, rows, title=None):
    """Median dot + IQR bar per row on a log mm axis. rows: [(label, median, q1, q3, color)]."""
    y = np.arange(len(rows))
    for i, (label, med, q1, q3, c) in enumerate(rows):
        ax.hlines(i, q1, q3, color=c, linewidth=6, alpha=0.45, capstyle="round")
        ax.plot(med, i, "o", ms=8, color=c, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
        ax.annotate(f"{med:.0f}mm", (med, i), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK_2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=10.5, pad=6)


def confusion_figure(cm, classes, title, path) -> None:
    """Row-normalised confusion matrix (recall per true class) with counts."""
    setup()
    rows = cm.sum(1, keepdims=True)
    frac = cm / rows.clip(min=1)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(1.1 * n + 2.2, 1.0 * n + 1.6))
    ax.imshow(frac, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            v = frac[i, j]
            ax.text(j, i, f"{v:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if v > 0.55 else INK)
    ax.set_xticks(range(n), classes, rotation=30, ha="right")
    ax.set_yticks(range(n), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    save(fig, path)
