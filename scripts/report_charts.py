"""Report-only charts (written to reports/figures/report_*.png) for scripts/14_build_report.py."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter

from flickrfocal import paths, viz
from flickrfocal.focal import BUCKET_NAMES, bucket_index

R, F = paths.REPORTS, paths.FIGURES
FACTS = json.loads((R / "facts.json").read_text())
TYPEM = json.loads((R / "type_metrics.json").read_text())
CFG = json.loads((R / "focal_dino_metrics.json").read_text())["config"]
TYPE_NET = "DINOv2 ViT-B" if "dinov2" in TYPEM["config"]["arch"] else "ConvNeXt-T"
SHORT = ["Ultra-wide\n<24", "Wide\n24-34", "Standard\n35-69", "Short tele\n70-134", "Tele\n135-299", "Super-tele\n300+"]
ACCENT, GREY = "#2a78d6", "#c3c2b7"


def _bar_labels(ax, bars, fmt, inside=False):
    for b in bars:
        w = b.get_width()
        ax.text(w, b.get_y() + b.get_height() / 2, " " + fmt(w), va="center", fontsize=8.5, color=viz.INK_2)


def pipeline():
    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 49)
    ax.axis("off")
    lanes = [(40, "Data"), (24, "Image type"), (8, "Focal length")]
    for y, name in lanes:
        ax.add_patch(plt.Rectangle((0, y - 7), 110, 14, color="#f4f3ef", zorder=0, lw=0))
        ax.text(1.2, y, name, fontsize=10.5, fontweight="semibold", va="center", color=viz.INK)

    def box(x, y, text, strong=False, w=17.5):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - 4.6), w, 9.2, boxstyle="round,pad=0.25,rounding_size=1.2",
                                    fc="white", ec=ACCENT if strong else viz.BASELINE, lw=2 if strong else 1, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.2, color=viz.INK, zorder=3, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=viz.INK_2, lw=1.1,
                                                            shrinkA=0, shrinkB=0), zorder=1)

    xs = [22, 42, 62, 82]
    box(xs[0], 40, "FlickrExif metadata\n356,459 photos + EXIF")
    box(xs[1], 40, f"35mm-equivalent\nconversion\n{FACTS['with_f35']:,} photos")
    box(xs[2], 40, f"Image download\n{FACTS['downloaded']:,} photos")
    box(xs[0], 24, "CLIP zero-shot\nlabels (start)")
    box(xs[1], 24, "My hand labels\n1,409 photos")
    box(xs[2], 24, "Teacher classifier\n(CLIP + DINOv2\nfeatures)")
    box(xs[3], 24, f"Type model\n{TYPE_NET}\n{TYPEM['gold_scores']['model']['weighted_accuracy']:.0%} accurate (weighted)", strong=True)
    box(xs[0], 8, "EXIF focal labels\n(35mm-equivalent,\nfrom the data lane)")
    box(xs[1], 8, f"Range model\nDINOv2 ViT-B, {CFG['img_size']} px\n{CFG['n_train'] // 1000}K training photos", strong=True)
    box(xs[2], 8, "Calibration\nhonest 80% ranges")
    box(xs[3], 8, "Benchmark\n(+ GeoCalib\nyardstick)")
    box(101, 32, "EDA, notebook\n& report", w=15)
    box(101, 16, "Predict tool\n(07_predict.py)", w=15)
    for y in (40, 24, 8):
        for a, b in zip(xs[:-1], xs[1:]):
            if y == 40 and b == xs[3]:
                continue
            arrow(a + 8.9, y, b - 8.9, y)
    arrow(xs[2], 35.2, xs[2], 28.8)       # download -> teacher labels every image
    arrow(xs[3] + 8.9, 26, 101 - 7.6, 30.5)  # type model -> EDA
    arrow(xs[2] + 8.9, 41, 101 - 7.6, 33.5)  # images -> EDA
    arrow(xs[3] + 8.9, 22, 101 - 7.6, 17.5)  # type model -> predict
    arrow(xs[3] + 8.9, 10, 101 - 7.6, 14.5)  # best (benchmarked) focal model -> predict
    viz.save(fig, F / "report_pipeline.png")


def ilc_ci_dots():
    tb = pd.read_csv(R / "eda_type_buckets_by_camera.csv")
    t = tb[tb.camera_type.eq("ilc")]
    tys = [ty for ty in paths.TYPE_CLASSES if (t.type_label == ty).any()]
    series = {}
    for ty in tys:
        s = t[t.type_label.eq(ty)].set_index("focal_bucket_name").reindex(BUCKET_NAMES)
        series[ty.capitalize()] = (s["share"].to_numpy(), s["ci_lo"].to_numpy(), s["ci_hi"].to_numpy())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    viz.ci_dots(ax, SHORT, series, [viz.TYPE_COLORS[ty] for ty in tys],
                "Interchangeable-lens cameras: share of each type's photos in each focal range (95% CIs)")
    viz.save(fig, F / "report_ilc_ci_dots.png")


def type_ranges():
    s = pd.read_csv(R / "eda_type_summary.csv")
    cams = [c for c in ("ilc", "compact", "phone") if (s.camera_type == c).any()]
    fig, axes = plt.subplots(len(cams), 1, figsize=(10, 7.6), sharex=True)
    for ax, c in zip(np.atleast_1d(axes), cams):
        sub = s[s.camera_type.eq(c)].set_index("type_label").reindex([t for t in paths.TYPE_CLASSES])
        sub = sub.dropna(subset=["n"])
        rows = []
        for ty, r in sub.iterrows():
            q1, q3 = (float(v) for v in str(r.IQR_mm).split("-"))
            rows.append((f"{ty.capitalize()}  (n={int(r.n):,})", r.median_mm, q1, q3, viz.TYPE_COLORS[ty]))
        viz.range_plot(ax, rows, viz.CAMS[c])
    viz.mm_axis(np.atleast_1d(axes)[-1], 10, 500)
    fig.suptitle("Median (dot) and middle 50% (bar) of 35mm-equivalent focal length", x=0.01, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.tight_layout()
    viz.save(fig, F / "report_type_ranges.png")


def bench():
    """Scores on the 'clean' test photos: fair to every model version (see 12_focal_benchmark.py)."""
    return json.loads((R / "focal_benchmark.json").read_text())["clean_test_photos"]


def label_methods():
    m = json.loads((R / "method_comparison.json").read_text())
    names = [("CLIP zero-shot, original 'framing' prompts", "CLIP zero-shot, framing prompts (original)"),
             ("CLIP zero-shot, content-only prompts", "CLIP zero-shot, content-only prompts"),
             ("Linear probe on CLIP's labels (CLIP features)", "Linear probe on CLIP's labels: CLIP ViT-L/14 features"),
             ("Linear probe on CLIP's labels (DINOv2 features)", "Linear probe on CLIP's labels: DINOv2 ViT-B/14 features"),
             ("Teacher: trained on my hand labels", "Teacher (trained on my hand labels)"),
             ("Type model, trained on the teacher's labels", "Type model (05_train, trained on the teacher's labels)")]
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    y = np.arange(len(names))
    v = [m["type"][k]["weighted_accuracy"] for _, k in names]
    ci = [m["type"][k]["weighted_accuracy_ci"] for _, k in names]
    ax.barh(y, v, color=[GREY] * (len(names) - 1) + [ACCENT], height=0.62)
    for yi, (lo, hi), vv in zip(y, ci, v):
        ax.hlines(yi, lo, hi, color=viz.INK_2, lw=1.2)
        ax.text(hi, yi, f"  {vv:.0%}", va="center", fontsize=8.5, color=viz.INK_2)
    ax.set_yticks(y, [n for n, _ in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_title(f"Image type: population-weighted accuracy on my {m['type_n']} held-out hand labels, with 95% CI", pad=8)
    viz.save(fig, F / "report_label_methods.png")


VERSIONS = [("Constant: always the median focal length", "Constant: always the training median"),
            ("Type only: the typical focal length of its type", "Type only: the median of the predicted type"),
            ("Original: ConvNeXt-T 224, one number", "Original: ConvNeXt-T 224, one number"),
            ("Phase A: range output, ConvNeXt-T 224", "Phase A: range output, ConvNeXt-T 224"),
            ("Phase A: range output, ConvNeXt-S 384", "Phase A: range output, ConvNeXt-S 384"),
            ("Phase B: same, 3.5x more training photos", "Phase B: ConvNeXt-S 384, 3.5x more photos"),
            ("Phase C, first step: DINOv2 ViT-B 224 px", "Phase C first step: DINOv2 ViT-B at 224 px"),
            ("Phase C (final): DINOv2 ViT-B 392 px", "Phase C: DINOv2 ViT-B, corrected labels")]


def focal_progress():
    b = bench()
    keys = [(lab, k) for lab, k in VERSIONS if k in b]
    vals = [b[k]["median_error_pct"] / 100 for _, k in keys]
    ci = [tuple(x / 100 for x in b[k]["median_error_pct_ci"]) for _, k in keys]
    fig, ax = plt.subplots(figsize=(9.5, 3.5))
    y = np.arange(len(keys))
    bars = ax.barh(y, vals, color=[ACCENT if k == VERSIONS[-1][1] else GREY for _, k in keys], height=0.6)
    for yi, (lo, hi) in zip(y, ci):
        ax.hlines(yi, lo, hi, color=viz.INK_2, lw=1.2)
    for bb, (lo, hi) in zip(bars, ci):
        ax.text(hi, bb.get_y() + bb.get_height() / 2, f"  {bb.get_width():.1%}", va="center", fontsize=8.5,
                color=viz.INK_2)
    ax.set_yticks(y, [lab for lab, _ in keys])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, max(h for _, h in ci) * 1.18)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_title(f"Focal length: typical (median) error on the same {b[keys[0][1]]['n']:,} test photos, with 95% CI", pad=8)
    viz.save(fig, F / "report_focal_progress.png")


def focal_by_range():
    b = bench()
    versions = [("Original", VERSIONS[2][1], "#86b6ef"), ("Phase B", VERSIONS[5][1], "#3987e5"),
                ("Phase C (final)", VERSIONS[-1][1], "#104281")]
    x = np.arange(len(BUCKET_NAMES))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (lab, k, c) in enumerate(versions):
        v = [b[k]["median_error_pct_by_true_range"].get(n, np.nan) / 100 for n in BUCKET_NAMES]
        bars = ax.bar(x + (i - 1) * w, v, width=w, color=c, edgecolor=viz.SURFACE, linewidth=1.5, label=lab)
        if i == 2:
            for bb in bars:
                ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height(), f"{bb.get_height():.0%}", ha="center",
                        va="bottom", fontsize=8, color=viz.INK_2)
    ax.set_xticks(x, SHORT)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylabel("Median error")
    ax.set_title("Typical error by true focal range", pad=28)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, handlelength=1.0)
    viz.save(fig, F / "report_focal_by_range.png")


def confidence():
    k = bench()[VERSIONS[-1][1]]
    rows = [("Most confident half of photos", k["median_error_pct_confident_half"] / 100),
            ("All test photos", k["median_error_pct"] / 100),
            ("Least confident half of photos", k["median_error_pct_unsure_half"] / 100)]
    fig, ax = plt.subplots(figsize=(9.5, 2.3))
    y = np.arange(len(rows))
    bars = ax.barh(y, [r[1] for r in rows], color=[ACCENT, GREY, "#86b6ef"], height=0.6)
    _bar_labels(ax, bars, lambda v: f"{v:.1%}")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, max(r[1] for r in rows) * 1.2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_title("Median error by the model's own confidence", pad=8)
    viz.save(fig, F / "report_confidence.png")


def confusions():
    from sklearn.metrics import confusion_matrix
    t = pd.read_csv(R / "type_test_predictions.csv")
    cm = confusion_matrix(t["y_true"], t["y_pred"], labels=paths.TYPE_CLASSES)
    viz.confusion_figure(cm, [c.capitalize() for c in paths.TYPE_CLASSES],
                         "Image type: hand label (rows) vs model", F / "report_type_confusion.png")
    f = pd.read_csv(R / "test_predictions" / "focal_dino.csv")
    cm = confusion_matrix(bucket_index(f["f35"].to_numpy()), bucket_index(f["f35_pred"].to_numpy()), labels=range(6))
    viz.confusion_figure(cm, [s.replace("\n", " ") for s in SHORT],
                         "Focal range: true (rows) vs range of the estimate", F / "report_focal_confusion.png")


def steps():
    return json.loads((R / "focal_step_comparison.json").read_text(encoding="utf-8"))


def type_vs_pixels():
    """Chapter 2: naming the focal range from the subject type, against always the commonest range, against the pixels."""
    t = steps()["type_only"]
    rows = [("majority", "Always name the most common range", GREY), ("type_only", "Name the most common range of the photo's type", GREY),
            ("final", "Read the pixels (the final model)", ACCENT)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.5), sharey=True)
    for ax, (k, title) in zip(axes, (("all", "All cameras"), ("ilc", "Interchangeable-lens cameras only"))):
        y = np.arange(len(rows))
        ax.barh(y, [t[k][a] for a, _, _ in rows], color=[c for _, _, c in rows], height=0.58)
        for yi, (a, _, _) in zip(y, rows):
            lo, hi = t[k][a + "_ci"]
            ax.hlines(yi, lo, hi, color=viz.INK_2, lw=1.2)
            ax.text(hi, yi, f"  {t[k][a]:.0%}", va="center", fontsize=8.8, color=viz.INK_2)
        ax.set_yticks(y, [lab for _, lab, _ in rows])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_title(f"{title} ({t[k]['n']:,} test photos)", fontsize=10.5, pad=6)
    axes[0].invert_yaxis()
    fig.tight_layout()
    viz.save(fig, F / "report_type_vs_pixels.png")


def step_change():
    """Chapter 5: change in right range, 224 px -> 392 px, on two separate sets of photos."""
    s = steps()
    names = [(b, SHORT[i].replace("\n", " ") + " mm") for i, b in enumerate(BUCKET_NAMES)]
    names += [("portrait, under 35 mm", "Portraits under 35 mm"), ("portrait, 70-134 mm", "Portraits 70-134 mm"), ("portrait", "All portraits")]
    sets = [("test", "Test photos", "#104281", "o", -0.14), ("val", "Validation photos (other people)", "#5598e7", "s", 0.14)]
    fig, ax = plt.subplots(figsize=(9.5, 4.1))
    for key, lab, col, mk, off in sets:
        g = {r["group"]: r for r in s[key]["groups"]}
        for i, (k, _) in enumerate(names):
            lo, hi = g[k]["range_ci95"]
            ax.hlines(i + off, lo, hi, color=col, lw=2, alpha=0.55)
            ax.plot(g[k]["range_diff"], i + off, mk, ms=7, color=col, markeredgecolor=viz.SURFACE, markeredgewidth=1.2, zorder=3,
                    label=lab if i == 0 else None)
    ax.axvline(0, color=viz.INK_2, lw=1)
    ax.axhline(5.5, color=viz.GRID, lw=0.8)
    ax.set_yticks(range(len(names)), [n for _, n in names])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Change in share of photos given the right range (points; right of zero = 392 px better)")
    ax.set_title("What the step from 224 px to 392 px changed, with 95% CIs", pad=26)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, handlelength=1.0)
    viz.save(fig, F / "report_step_change.png")


def make_all():
    viz.setup()
    for fn in (pipeline, ilc_ci_dots, type_ranges, label_methods, focal_progress, focal_by_range, confidence,
               confusions, type_vs_pixels, step_change):
        fn()


if __name__ == "__main__":
    make_all()
    print("charts written")
