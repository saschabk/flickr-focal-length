# %% [markdown]
# # Step 6 - Exploratory data analysis: focal length by image type
#
# Runs as a script (`python scripts/06_eda.py`) or cell-by-cell in VS Code / Jupyter
# (the `# %%` markers are notebook cells).
#
# Ground rules for reading the results:
# * Everything is split by **camera type**. Interchangeable-lens cameras (ILC) are the
#   headline answer to "what focal length do photographers *choose*": phones have one or a
#   few fixed lenses (and every non-Apple main camera is ASSUMED to be 26mm, so the phone
#   rows partly show that assumption), and compacts are mostly a 2000s phenomenon.
# * FlickrExif samples a fixed 2-4K photos per month from 2000-2025, so the compact era
#   weighs as much as the phone era. A pooled "most common focal length" would mostly
#   measure that sampling design - so none is reported.
# * Percentages carry **95% confidence intervals from an owner-clustered bootstrap**
#   (photographers are resampled, not photos - one prolific shooter can't fake precision).
# * Type labels are my hand labels where available, else the teacher's (else CLIP's); the
#   robustness table compares them.
# * Cropped photos stay in (the question is which focal lengths people shoot with). Digital
#   zoom on phones is invisible in the metadata.
#
# Outputs: reports/figures/eda_*.png, reports/eda_*.csv (plotted numbers), reports/eda_summary.md

# %%
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from flickrfocal import data, paths, viz
from flickrfocal.focal import BUCKET_LABELS, BUCKET_NAMES
from flickrfocal.viz import CAM_COLORS, CAMS, mm_axis, stacked_columns, stacked_share

ap = argparse.ArgumentParser()
ap.add_argument("--min-conf", type=float, default=0.5, help="drop CLIP pseudo-labels below this confidence")
ap.add_argument("--boot", type=int, default=500, help="bootstrap replicates for confidence intervals")
args = ap.parse_args([] if "ipykernel" in sys.modules else None)
viz.setup()
paths.FIGURES.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(0)
BLAB = dict(zip(BUCKET_NAMES, BUCKET_LABELS))
md: list[str] = ["# EDA summary\n",
                 "All focal lengths are 35mm-equivalent. Brackets are 95% bootstrap intervals that "
                 "resample photographers (a person with several accounts counts once).\n",
                 "Phone rows: every non-Apple main camera is assumed to be 26mm and digital zoom is invisible in the "
                 "metadata, so phone shares partly reflect that assumption.\n"]


# %% helpers (chart helpers live in src/flickrfocal/viz.py)
def owner_boot(df: pd.DataFrame, by: list[str], col="focal_bucket_name", levels=BUCKET_NAMES, B=None):
    """Category shares per group with 95% CIs from a Poisson bootstrap over photographers (owners)."""
    B = B or args.boot
    rows = []
    for g, d in df.groupby(by, observed=True, sort=False):
        g = g if isinstance(g, tuple) else (g,)
        M = pd.crosstab(d["person"], d[col]).reindex(columns=levels, fill_value=0).to_numpy(float)
        tot = M.sum(0)
        W = RNG.poisson(1.0, size=(B, M.shape[0])).astype(np.float32)
        S = W @ M
        S = S / np.clip(S.sum(1, keepdims=True), 1, None)
        lo, hi = np.percentile(S, [2.5, 97.5], axis=0)
        for k, lev in enumerate(levels):
            rows.append({**dict(zip(by, g)), col: lev, "n": int(tot.sum()), "owners": int(M.shape[0]),
                         "share": tot[k] / max(1, tot.sum()), "ci_lo": lo[k], "ci_hi": hi[k]})
    return pd.DataFrame(rows)


def wide(boot: pd.DataFrame, by: list[str], col="focal_bucket_name", levels=BUCKET_NAMES) -> pd.DataFrame:
    """Readable table: 'share [lo-hi]' per category, one row per group."""
    b = boot.assign(cell=[f"{s:.0%} [{lo:.0%}-{hi:.0%}]" for s, lo, hi in zip(boot.share, boot.ci_lo, boot.ci_hi)])
    t = b.pivot_table(index=by + ["n", "owners"], columns=col, values="cell", aggfunc="first", sort=False)
    return t.reindex(columns=levels).reset_index()


def shares_matrix(boot, by_val_col, order, levels=BUCKET_NAMES, col="focal_bucket_name"):
    p = boot.pivot_table(index=by_val_col, columns=col, values="share", sort=False)
    return p.reindex(index=order, columns=levels).fillna(0).to_numpy()


# %% [markdown]
# ## 1. Population: focal-length mix by camera type (metadata only, ~280K photos)

# %%
meta = pd.read_parquet(paths.METADATA)
meta = meta[meta["camera_type"].isin(list(CAMS))]
pop = meta[meta["f35"].notna()]
bp = owner_boot(pop, ["camera_type"])
bp.to_csv(paths.REPORTS / "eda_population_buckets_by_camera.csv", index=False)
cams = [c for c in CAMS if c in set(pop["camera_type"])]
ns = pop["camera_type"].value_counts()
fig, ax = plt.subplots(figsize=(9, 0.6 * len(cams) + 1.6))
stacked_share(ax, [f"{CAMS[c]}  (n={ns[c]:,})" for c in cams], shares_matrix(bp, "camera_type", cams),
              viz.BUCKET_COLORS, BUCKET_LABELS, "Share of photos in each focal-length range, by camera type")
viz.save(fig, paths.FIGURES / "eda_population_buckets_by_camera.png")
md += ["## 1. Population: focal-length range by camera type\n",
       wide(bp, ["camera_type"]).replace({"camera_type": CAMS}).to_markdown(index=False) + "\n"]

# %% [markdown]
# ## 2. Population: exact focal lengths on interchangeable-lens cameras
# Spikes at zoom ends (e.g. 18/55mm kit lenses, 70/200/300mm) mean "most common mm" partly
# measures what zooms exist, not a preference - FlickrExif has no lens model to separate
# primes from zooms. Read ranges and distributions, not single peaks.

# %%
ilc = pop[pop["camera_type"].eq("ilc")]
bins = np.geomspace(8, 2000, 70)
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.hist(ilc["f35"], bins=bins, weights=np.full(len(ilc), 1 / max(1, len(ilc))), color=CAM_COLORS["ilc"],
        edgecolor=viz.SURFACE, linewidth=0.6)
mm_axis(ax)
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
ax.set_ylabel("Share of photos")
ax.grid(axis="y")
ax.set_axisbelow(True)
ax.set_title(f"Interchangeable-lens cameras: 35mm-equivalent focal length (n={len(ilc):,})")
viz.save(fig, paths.FIGURES / "eda_population_ilc_hist.png")
top = (ilc["f35"].round(0).value_counts(normalize=True).head(12) * 100).round(2)
top.rename_axis("f35_mm").rename("share_pct").to_csv(paths.REPORTS / "eda_population_ilc_top_focals.csv")
md += ["## 2. Most common 35mm-equivalent focal lengths, interchangeable-lens cameras\n",
       "Zoom-end spikes inflate some values; no lens model is available to separate primes from zooms.\n",
       top.rename_axis("f35 (mm)").rename("% of ILC photos").to_markdown() + "\n"]

# %% [markdown]
# ## 3. Change over time
# The FlickrExif authors' Year attribute covers a balanced subset (equal photos per year),
# so per-year shares are directly comparable.

# %%
yr = meta[meta["year"].notna()].copy()
if yr.empty:
    print("no year column - download data/raw/flickrexif_year.json and re-run step 1")
else:
    yr["year"] = yr["year"].astype(int)
    # Years come from the camera's own clock. Photos dated before their camera existed (release years of
    # the models that matter in the early years: data/reference/camera_release_years.csv) are dropped here.
    rel = yr["model"].astype(str).str.strip().map(
        pd.read_csv(paths.REFERENCE / "camera_release_years.csv").set_index("model")["release_year"])
    wrong, is_ilc = yr["year"] < rel, yr["camera_type"].eq("ilc")
    bad = pd.DataFrame({"photos": yr.groupby("year").size(), "impossible_date": yr[wrong].groupby("year").size(),
                        "ilc_photos": yr[is_ilc].groupby("year").size(),
                        "ilc_impossible_date": yr[wrong & is_ilc].groupby("year").size()}).fillna(0).astype(int)
    bad.to_csv(paths.REPORTS / "eda_year_impossible_dates.csv")
    yr = yr[~wrong]
    cm_ = pd.crosstab(yr["year"], yr["camera_type"]).reindex(columns=cams, fill_value=0)
    cm_sh = cm_.div(cm_.sum(1), axis=0)
    cm_.to_csv(paths.REPORTS / "eda_year_camera_mix.csv")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    stacked_columns(ax, cm_sh.index.to_numpy(), cm_sh.to_numpy(), [CAM_COLORS[c] for c in cams],
                    [CAMS[c] for c in cams], "Camera type of Flickr photos, by year (impossible dates removed)")
    viz.save(fig, paths.FIGURES / "eda_year_camera_mix.png")

    yi = yr[yr["camera_type"].eq("ilc") & yr["f35"].notna()]
    ib = pd.crosstab(yi["year"], yi["focal_bucket_name"]).reindex(columns=BUCKET_NAMES, fill_value=0)
    ib = ib[ib.sum(1) >= 100]  # skip years with too few ILC photos
    ib_sh = ib.div(ib.sum(1), axis=0)
    ib.to_csv(paths.REPORTS / "eda_year_ilc_buckets.csv")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    stacked_columns(ax, ib_sh.index.to_numpy(), ib_sh.to_numpy(), viz.BUCKET_COLORS, BUCKET_LABELS,
                    "Interchangeable-lens cameras: focal-length range by year")
    viz.save(fig, paths.FIGURES / "eda_year_ilc_buckets.png")
    md += ["## 3. Change over time (balanced Year subset)\n",
           "Years come from each camera's own clock, and many early dates are wrong: "
           f"{bad.loc[2000, 'ilc_impossible_date']:,} of the {bad.loc[2000, 'ilc_photos']:,} interchangeable-lens photos dated 2000 "
           "come from cameras released later (mostly the Nikon D90 of 2008). Photos dated before their camera's "
           f"release were dropped from this section where the release year is known ({int(bad['impossible_date'].sum()):,} photos); "
           "some wrong dates remain, so read trends from about 2004 on.\n",
           "Camera-type share by year:\n",
           (cm_sh.rename(columns=CAMS) * 100).round(0).astype(int).astype(str).add("%").to_markdown() + "\n"]

# %% [markdown]
# ## 4. By image type, split by camera type (downloaded, labeled sample)

# %%
t = data.load_table()
t = t[t["camera_type"].isin(list(CAMS)) & t["type_label"].notna()]
t = t[data.type_usable(t, args.min_conf)]
if t.empty:
    raise SystemExit("No labeled images yet - run steps 2-3 first.")
tf = t[t["f35"].notna()]
types = [c for c in paths.TYPE_CLASSES if (tf["type_label"] == c).any()]
print(f"labeled sample: {len(t):,} images ({t['type_source'].eq('gold').sum()} gold); with f35: {len(tf):,}")

bt = owner_boot(tf, ["camera_type", "type_label"])
bt.to_csv(paths.REPORTS / "eda_type_buckets_by_camera.csv", index=False)
cams_t = [c for c in CAMS if (tf["camera_type"] == c).any()]
heights = [max(1, tf.loc[tf.camera_type.eq(c), "type_label"].nunique()) for c in cams_t]
fig, axes = plt.subplots(len(cams_t), 1, figsize=(9, 0.55 * sum(heights) + 1.2 * len(cams_t) + 0.6),
                         gridspec_kw={"height_ratios": heights})
for k, (ax, c) in enumerate(zip(np.atleast_1d(axes), cams_t)):
    sub = bt[bt.camera_type.eq(c)]
    tys = [ty for ty in types if (sub.type_label == ty).any()]
    nn = sub.drop_duplicates("type_label").set_index("type_label")["n"]
    stacked_share(ax, [f"{ty.capitalize()}  (n={nn[ty]:,})" for ty in tys],
                  shares_matrix(sub, "type_label", tys), viz.BUCKET_COLORS, BUCKET_LABELS,
                  ("Focal-length range by image type\n" if k == 0 else "") + CAMS[c], legend=k == 0)
fig.tight_layout()
viz.save(fig, paths.FIGURES / "eda_type_buckets_by_camera.png")
md += ["## 4. Focal-length range by image type, per camera type\n",
       "**Headline = interchangeable-lens cameras** (lens choice). Phones are shown for completeness.\n",
       wide(bt, ["camera_type", "type_label"]).replace({"camera_type": CAMS}).to_markdown(index=False) + "\n"]

# %% [markdown]
# ## 5. Interchangeable-lens cameras: what kind of picture is each focal range used for?

# %%
ti = tf[tf["camera_type"].eq("ilc")]
if not ti.empty:
    br = owner_boot(ti, ["focal_bucket_name"], col="type_label", levels=types)
    br.to_csv(paths.REPORTS / "eda_ilc_bucket_types.csv", index=False)
    rows = [b for b in BUCKET_NAMES if (ti["focal_bucket_name"] == b).any()]
    nn = br.drop_duplicates("focal_bucket_name").set_index("focal_bucket_name")["n"]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.6))
    stacked_share(ax, [f"{BLAB[b]}  (n={nn[b]:,})" for b in rows],
                  shares_matrix(br, "focal_bucket_name", rows, levels=types, col="type_label"),
                  [viz.TYPE_COLORS[c] for c in types], [c.capitalize() for c in types],
                  "Interchangeable-lens cameras: image-type mix within each focal-length range")
    viz.save(fig, paths.FIGURES / "eda_ilc_bucket_types.png")

    # %% full distributions per type (small multiples, shared axes), ILC only
    fig, axes = plt.subplots(len(types), 1, figsize=(9, 1.7 * len(types) + 0.8), sharex=True, sharey=True)
    for ax, c in zip(np.atleast_1d(axes), types):
        v = ti.loc[ti["type_label"].eq(c), "f35"]
        if len(v):
            ax.hist(v, bins=bins, weights=np.full(len(v), 1 / len(v)), color=viz.TYPE_COLORS[c],
                    edgecolor=viz.SURFACE, linewidth=0.6)
            med = v.median()
            ax.axvline(med, color=viz.INK_2, linewidth=1, linestyle=(0, (3, 2)))
            ax.text(med * 1.06, 0.97, f"median {med:.0f}mm", transform=ax.get_xaxis_transform(), va="top",
                    fontsize=8.5, color=viz.INK_2)
        ax.set_title(f"{c.capitalize()}  (n={len(v):,})", fontsize=10, pad=4)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    mm_axis(np.atleast_1d(axes)[-1])
    fig.suptitle("Interchangeable-lens cameras: focal length by image type (share of each type's photos)",
                 x=0.01, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    viz.save(fig, paths.FIGURES / "eda_ilc_type_distributions.png")

# %% [markdown]
# ## 6. Summary per camera type x image type (ranges, not a single "best" mm)

# %%
def summarize(g):
    f = g["f35"]
    common = f.round(0).value_counts().head(3)
    mode_b = g["focal_bucket_name"].mode().iloc[0]
    return pd.Series({
        "n": len(g), "owners": g["person"].nunique(), "median_mm": round(f.median(), 1),
        "IQR_mm": f"{f.quantile(.25):.0f}-{f.quantile(.75):.0f}",
        "most_common_range": f"{mode_b} ({(g['focal_bucket_name'] == mode_b).mean():.0%})",
        "top_focal_lengths_mm": ", ".join(f"{k:g} ({v / len(g):.0%})" for k, v in common.items()),
    })


summary = (tf.groupby(["camera_type", "type_label"], sort=False)[["f35", "focal_bucket_name", "person"]]
           .apply(summarize).reset_index())
summary["_c"] = summary["camera_type"].map({c: i for i, c in enumerate(CAMS)})
summary["_t"] = summary["type_label"].map({c: i for i, c in enumerate(paths.TYPE_CLASSES)})
summary = summary.sort_values(["_c", "_t"]).drop(columns=["_c", "_t"])
summary.to_csv(paths.REPORTS / "eda_type_summary.csv", index=False)
print(summary.to_string(index=False))
md += ["## 6. Summary per camera type and image type\n",
       summary.replace({"camera_type": CAMS}).to_markdown(index=False) + "\n"]

# %% [markdown]
# ## 7. Robustness: by label source (my hand labels vs teacher / CLIP labels)
# If hand-labeled and machine-labeled photos of the same type give clearly different focal
# mixes, the machine labels are biasing the answer - trust the hand-labeled rows.

# %%
rb = owner_boot(tf, ["camera_type", "type_label", "type_source"])
rb.to_csv(paths.REPORTS / "eda_robustness_gold_vs_pseudo.csv", index=False)
n_gold = int(tf["type_source"].eq("gold").sum())
md += ["## 7. Robustness: by label source (gold = my hand labels, teacher = trained on them, pseudo = CLIP)\n",
       (f"{n_gold} images with gold labels. " if n_gold else
        "No gold labels yet - run `scripts/04_label_tool.py` (aim for ~150 per class) and re-run.\n"),
       wide(rb, ["camera_type", "type_label", "type_source"]).replace({"camera_type": CAMS})
       .to_markdown(index=False) + "\n"]

# %% [markdown]
# ## 8. What the focal analysis had to leave out (phones)
# Selfie cameras and non-Apple tele / ultra-wide modules have no reliable 35mm value, so they
# are excluded from sections 4-6. If one type loses far more than others (portraits -> selfies),
# that type's phone results are biased.

# %%
ph = t[t["camera_type"].eq("phone")]
if not ph.empty:
    ex = pd.crosstab(ph["type_label"], ph["phone_module"].where(ph["f35"].isna(), "resolved (in analysis)"))
    ex["excluded_share"] = (1 - ex.get("resolved (in analysis)", 0) / ex.sum(1)).round(3)
    ex = ex.reindex([c for c in paths.TYPE_CLASSES if c in ex.index])
    ex.to_csv(paths.REPORTS / "eda_phone_exclusions.csv")
    md += ["## 8. Phone photos excluded from the focal analysis, by image type\n", ex.to_markdown() + "\n"]
    print(ex)

md += ["\nFigures: `reports/figures/eda_*.png`. Every figure has a CSV with its numbers in `reports/`.\n"]
(paths.REPORTS / "eda_summary.md").write_text("\n".join(md), encoding="utf-8")
print(f"wrote {paths.REPORTS / 'eda_summary.md'}")
