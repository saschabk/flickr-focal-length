"""Step 12 - benchmark every focal-length model (and GeoCalib) on the same test photos.

Compares, on the photographer-level test split with EXIF ground truth:
  * your models: reports/test_predictions/<name>.csv written by 13_calibrate_focal.py
  * baselines: always the training median / the most common range, and "type only" (the typical
    focal length of the type that the type model predicts)
  * GeoCalib (Veicht et al., ECCV 2024) - an off-the-shelf single-image calibration model,
    used ONLY as an external yardstick, never inside your predictions. Install it yourself:
        .venv\\Scripts\\python.exe -m pip install -e "git+https://github.com/cvg/GeoCalib#egg=geocalib"
    then run this script with --run-geocalib (resumable).

Two photo sets are scored:
  * all test photos
  * "clean": without photographers known to have several accounts (scripts/15). Models trained
    before those accounts were found had some of these people's photos in training, so only the
    clean set compares old and new models fairly.
GeoCalib was trained on a limited range of fields of view, so it is also scored separately on the
photos whose vertical field of view is 20-105 degrees.

"Right range" always means: the range that contains the mm estimate equals the true range.

Run:  python scripts/12_focal_benchmark.py
      python scripts/12_focal_benchmark.py --run-geocalib
Output: reports/focal_benchmark.md, reports/focal_benchmark.json
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
from tqdm import tqdm

from flickrfocal import data, paths
from flickrfocal.focal import BUCKET_NAMES, bucket_index

FF_DIAG = 43.27
PRED = paths.REPORTS / "test_predictions"
GEO_CSV = PRED / "geocalib.csv"
TYPE_CSV = PRED / "type_on_focal_test.csv"
MODELS = {  # file stem -> display name (missing files are skipped), oldest first
    "focal": "Original: ConvNeXt-T 224, one number",
    "focal_dist_t224": "Phase A: range output, ConvNeXt-T 224",
    "focal_dist_s384": "Phase A: range output, ConvNeXt-S 384",
    "focal_dist_s384_b": "Phase B: ConvNeXt-S 384, 3.5x more photos",
    "focal_dino224": "Phase C first step: DINOv2 ViT-B at 224 px",
    "focal_dino": "Phase C: DINOv2 ViT-B, corrected labels",
}
FINAL = "focal_dino"  # the model the others are compared against (paired bootstrap)
CONST, TYPE_ONLY = "Constant: always the training median", "Type only: the median of the predicted type"
B_BOOT = 1000


def test_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    t = data.load_table()
    t = t[t["f35"].notna() & t["uncropped"]]
    tr, te = t[t["split"].eq("train")], t[t["split"].eq("test")].copy()
    linked = set()
    if paths.LINKED_ACCOUNTS.exists():
        linked = set(pd.read_csv(paths.LINKED_ACCOUNTS)["person"])
    te["clean"] = ~te["person"].isin(linked)
    # vertical field of view the true focal length implies for this photo's orientation
    short_side = np.where(te["height"] > te["width"], 36.0, 24.0)  # vertical photos: the long side is vertical
    te["vfov_true_deg"] = np.degrees(2 * np.arctan(short_side / 2 / te["f35"]))
    te["in_geocalib_range"] = te["vfov_true_deg"].between(20, 105)
    return tr, te.reset_index(drop=True)


def predicted_types(te: pd.DataFrame) -> np.ndarray:
    """The type model's answer for each test photo (cached; delete the file after retraining the type model)."""
    ck = paths.MODELS / "type.pt"
    if TYPE_CSV.exists() and TYPE_CSV.stat().st_mtime > ck.stat().st_mtime:
        p = pd.read_csv(TYPE_CSV).set_index("flickr_id")["type_pred"]
        if te["flickr_id"].isin(p.index).all():
            return te["flickr_id"].map(p).to_numpy()
    import torch

    from flickrfocal.modeling import load_checkpoint, predict_probs
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, cfg = load_checkpoint(ck, dev)
    prob = predict_probs(m, cfg, te["image_path"], dev, 64, workers=2, flip=cfg.get("flip", False))
    out = np.array(cfg["classes"])[prob.argmax(1)]
    pd.DataFrame({"flickr_id": te["flickr_id"], "type_pred": out}).to_csv(TYPE_CSV, index=False)
    return out


def run_geocalib(te: pd.DataFrame) -> None:
    import torch
    from geocalib import GeoCalib  # noqa: import error here means: install it (see docstring)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeoCalib().to(dev)
    done = set(pd.read_csv(GEO_CSV)["flickr_id"]) if GEO_CSV.exists() else set()
    todo = te[~te["flickr_id"].isin(done)]
    rows, first_keys = [], None
    for fid, rel in tqdm(zip(todo["flickr_id"], todo["image_path"]), total=len(todo), unit="img", desc="GeoCalib"):
        img = model.load_image(str(paths.ROOT / rel)).to(dev)
        with torch.no_grad():
            res = model.calibrate(img)
        cam = res["camera"]
        if first_keys is None:
            first_keys = list(res.keys())
            print("GeoCalib result keys:", first_keys)
        f_px = float(cam.f.reshape(-1, 2)[0, 1])
        w, h = (float(v) for v in cam.size.reshape(-1, 2)[0])
        row = {"flickr_id": int(fid), "f35_pred": f_px * FF_DIAG / math.hypot(w, h),
               "vfov_geo_deg": float(torch.rad2deg(cam.vfov.reshape(-1)[0]))}
        rp = getattr(res.get("gravity"), "rp", None)
        if rp is not None:
            roll, pitch = (float(v) for v in torch.rad2deg(rp.reshape(-1, 2)[0]))
            row.update(roll_deg=roll, pitch_deg=pitch)
        rows.append(row)
        if len(rows) >= 200:
            _append(rows)
            rows = []
    _append(rows)


def _append(rows):
    if rows:
        pd.DataFrame(rows).to_csv(GEO_CSV, mode="a", header=not GEO_CSV.exists(), index=False)


def person_picks(person, B=B_BOOT, seed=0) -> list[np.ndarray]:
    """Row indices of B bootstrap samples that resample whole photographers (people)."""
    rng = np.random.default_rng(seed)
    codes = pd.factorize(person)[0]
    groups = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]


def med_pct(err) -> float:
    return float(2 ** np.median(err) - 1) * 100


def score(df: pd.DataFrame, picks=None) -> dict:
    f, p = df["f35"].to_numpy(), df["f35_pred"].to_numpy()
    signed = np.log2(p / f)
    err = np.abs(signed)
    yb, pb = bucket_index(f), bucket_index(p)
    d = {"n": int(len(df)), "n_photographers": int(df["person"].nunique()),
         "median_error_pct": round(med_pct(err), 2), "median_error_stops": round(float(np.median(err)), 3),
         "mean_error_stops": round(float(np.mean(err)), 3)}
    if picks is not None:
        boot = np.percentile([med_pct(err[i]) for i in picks], [2.5, 97.5])
        acc = np.percentile([np.mean((pb == yb)[i]) for i in picks], [2.5, 97.5])
        d["median_error_pct_ci"] = [round(float(v), 1) for v in boot]
        d["range_accuracy_ci"] = [round(float(v), 3) for v in acc]
    d |= {"within_10pct": round(float(np.mean(np.abs(p / f - 1) <= 0.10)), 3),
          "within_25pct": round(float(np.mean(np.abs(p / f - 1) <= 0.25)), 3),
          "within_50pct": round(float(np.mean(np.abs(p / f - 1) <= 0.50)), 3),
          "off_by_2x_or_more": round(float(np.mean(err >= 1)), 3),
          "range_accuracy": round(float(np.mean(pb == yb)), 3),
          "range_within_one": round(float(np.mean(np.abs(pb - yb) <= 1)), 3)}
    by = lambda fn, lab, keys: {k: fn(m) for k in keys if (m := lab == k).sum() >= 10}  # noqa: E731
    rng_lab = np.array(BUCKET_NAMES)[yb]
    d["n_by_true_range"] = by(lambda m: int(m.sum()), rng_lab, BUCKET_NAMES)
    d["median_error_pct_by_true_range"] = by(lambda m: round(med_pct(err[m]), 1), rng_lab, BUCKET_NAMES)
    d["bias_by_true_range_pct"] = by(lambda m: round(float(2 ** np.median(signed[m]) - 1) * 100, 1), rng_lab, BUCKET_NAMES)
    cam = df["camera_type"].to_numpy()
    d["median_error_pct_by_camera"] = by(lambda m: round(med_pct(err[m]), 1), cam, ("ilc", "compact", "phone"))
    d["range_accuracy_by_camera"] = by(lambda m: round(float(np.mean((pb == yb)[m])), 3), cam, ("ilc", "compact", "phone"))
    ty = df["type_label"].astype(str).to_numpy()
    d["median_error_pct_by_type"] = by(lambda m: round(med_pct(err[m]), 1), ty, paths.TYPE_CLASSES)
    st = {}
    for name, m in [("portrait, wide (<35mm) [counter-stereotype]", (ty == "portrait") & (f < 35)),
                    ("portrait, 70-134mm [stereotype]", (ty == "portrait") & (f >= 70) & (f < 135)),
                    ("landscape, 135mm+ [counter-stereotype]", (ty == "landscape") & (f >= 135)),
                    ("landscape, wide (<35mm) [stereotype]", (ty == "landscape") & (f < 35))]:
        if m.sum() >= 10:
            st[name] = {"n": int(m.sum()), "range_accuracy": round(float(np.mean((pb == yb)[m])), 3),
                        "median_error_pct": round(med_pct(err[m]), 1),
                        "bias_pct": round(float(2 ** np.median(signed[m]) - 1) * 100, 1)}
    d["stereotype_check"] = st
    # the same comparison for every telephoto photo, so a "landscape" effect can be told apart from a "long lens" effect
    for name, m in [("non-landscape, 135mm+", (ty != "landscape") & (f >= 135))]:
        d["stereotype_check"][name] = {"n": int(m.sum()), "range_accuracy": round(float(np.mean((pb == yb)[m])), 3),
                                       "median_error_pct": round(med_pct(err[m]), 1),
                                       "bias_pct": round(float(2 ** np.median(signed[m]) - 1) * 100, 1)}
    if {"f35_lo", "f35_hi"} <= set(df.columns) and df["f35_lo"].notna().all():
        w_cal = np.log2(df["f35_hi"] / df["f35_lo"]).to_numpy()
        rank = df["width_raw_stops"].to_numpy()  # confidence score: the raw range width
        sure = rank <= np.median(rank)
        d["interval_80_coverage"] = round(float(np.mean((f >= df["f35_lo"]) & (f <= df["f35_hi"]))), 3)
        d["interval_80_coverage_raw"] = round(float(np.mean((f >= df["f35_lo_raw"]) & (f <= df["f35_hi_raw"]))), 3)
        d["interval_80_median_width_x"] = round(float(2 ** np.median(w_cal)), 2)
        d["interval_80_median_width_x_raw"] = round(float(2 ** np.median(rank)), 2)
        d["coverage_by_true_range"] = by(lambda m: round(float(np.mean(((f >= df["f35_lo"]) & (f <= df["f35_hi"]))[m])), 3),
                                         rng_lab, BUCKET_NAMES)
        d["median_error_pct_confident_half"] = round(med_pct(err[sure]), 1)
        d["median_error_pct_unsure_half"] = round(med_pct(err[~sure]), 1)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-geocalib", action="store_true")
    args = ap.parse_args()
    PRED.mkdir(exist_ok=True)
    tr, te = test_rows()
    if args.run_geocalib:
        run_geocalib(te)

    med = float(tr["f35"].median())
    tt = tr[tr["type_label"].notna()]
    te["type_pred"] = predicted_types(te)
    type_median = tt.groupby("type_label")["f35"].median()
    methods = {CONST: te.assign(f35_pred=med),
               TYPE_ONLY: te.assign(f35_pred=te["type_pred"].map(type_median).astype(float))}
    for stem, label in MODELS.items():
        fpath = PRED / f"{stem}.csv"
        if fpath.exists():
            p = pd.read_csv(fpath).drop(columns=["f35"], errors="ignore")
            methods[label] = te.merge(p, on="flickr_id", how="inner")
            if len(methods[label]) != len(te):
                raise SystemExit(f"{fpath.name} covers {len(methods[label]):,} of {len(te):,} test photos - "
                                 f"re-run 13_calibrate_focal.py --name {stem}")
    if GEO_CSV.exists():
        g = pd.read_csv(GEO_CSV).drop_duplicates("flickr_id", keep="last")
        methods["GeoCalib (external benchmark)"] = te.merge(g[["flickr_id", "f35_pred"]], on="flickr_id", how="inner")

    common = set.intersection(*(set(m["flickr_id"]) for m in methods.values()))
    methods = {k: m[m["flickr_id"].isin(common)].sort_values("flickr_id").reset_index(drop=True)
               for k, m in methods.items()}
    base = methods[CONST]
    res = {"all_test_photos": {}, "clean_test_photos": {}, "within_geocalib_trained_range": {}, "range_baselines": {},
           "final_vs_others": {}}
    sets = {"all_test_photos": np.ones(len(base), bool), "clean_test_photos": base["clean"].to_numpy(),
            "within_geocalib_trained_range": base["in_geocalib_range"].to_numpy()}
    for key, mask in sets.items():
        picks = person_picks(base.loc[mask, "person"])
        for name, m in methods.items():
            res[key][name] = score(m[mask].reset_index(drop=True), picks)

    # range baselines: no mm estimate, just "which of the six ranges"
    y = bucket_index(base["f35"].to_numpy())
    maj = int(np.bincount(tr["focal_bucket"].astype(int), minlength=6).argmax())
    by_type = {c: int(np.bincount(g["focal_bucket"].astype(int), minlength=6).argmax()) for c, g in tt.groupby("type_label")}
    share = {c: round(float(np.bincount(g["focal_bucket"].astype(int), minlength=6).max() / len(g)), 3)
             for c, g in tt.groupby("type_label")}
    ty_ok = y == base["type_pred"].map(by_type).to_numpy()
    res["range_baselines"] = {
        "training_median_mm": round(med, 1),
        "majority_range": BUCKET_NAMES[maj],
        # the plain keys are for the clean photos (the set the documents quote); *_all is every test photo
        "majority_range_accuracy": round(float(np.mean((y == maj)[sets["clean_test_photos"]])), 3),
        "majority_range_accuracy_all": round(float(np.mean(y == maj)), 3),
        "type_only_range_accuracy": round(float(np.mean(ty_ok[sets["clean_test_photos"]])), 3),
        "type_only_range_accuracy_all": round(float(np.mean(ty_ok)), 3),
        "type_only_range_by_type": {c: BUCKET_NAMES[k] for c, k in by_type.items()}, "type_only_share_by_type": share,
        "type_only_median_mm_by_type": {c: round(float(v), 1) for c, v in type_median.items()}}

    # paired comparison on the clean photos: final model minus each other model
    fin = MODELS[FINAL]
    if fin in methods:
        mask = sets["clean_test_photos"]
        picks = person_picks(base.loc[mask, "person"])
        f = base.loc[mask, "f35"].to_numpy()
        e = {k: np.abs(np.log2(m.loc[mask, "f35_pred"].to_numpy() / f)) for k, m in methods.items()}
        ok = {k: bucket_index(m.loc[mask, "f35_pred"].to_numpy()) == bucket_index(f) for k, m in methods.items()}
        for k in methods:
            if k == fin:
                continue
            de = [med_pct(e[fin][i]) - med_pct(e[k][i]) for i in picks]
            da = [np.mean(ok[fin][i]) - np.mean(ok[k][i]) for i in picks]
            res["final_vs_others"][k] = {
                "median_error_points": round(med_pct(e[fin]) - med_pct(e[k]), 2),
                "median_error_points_ci": [round(float(v), 2) for v in np.percentile(de, [2.5, 97.5])],
                "range_accuracy_points": round(float(np.mean(ok[fin]) - np.mean(ok[k])) * 100, 1),
                "range_accuracy_points_ci": [round(float(v) * 100, 1) for v in np.percentile(da, [2.5, 97.5])]}
    (paths.REPORTS / "focal_benchmark.json").write_text(json.dumps(res, indent=2))

    def table(block, cols):
        return pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in block.items()}).T.to_markdown()

    head = ["median_error_pct", "median_error_pct_ci", "within_10pct", "within_25pct", "within_50pct",
            "off_by_2x_or_more", "range_accuracy", "range_within_one"]
    a = res["all_test_photos"]
    md = ["# Focal-length benchmark\n",
          f"The same {len(common):,} test photos for every method (photographer-level split, EXIF 35mm-equivalent ground "
          "truth, likely-cropped photos left out). Median error is in percent of the true focal length; brackets = "
          "95% CI (photographers resampled). 'Range accuracy' = the range containing the mm estimate is the true one.\n",
          f"## All {a[CONST]['n']:,} test photos ({a[CONST]['n_photographers']:,} photographers)\n", table(a, head) + "\n",
          f"Range baselines: always '{res['range_baselines']['majority_range']}' "
          f"{res['range_baselines']['majority_range_accuracy_all']:.1%}; most common range of the predicted type "
          f"{res['range_baselines']['type_only_range_accuracy_all']:.1%}.\n"]
    for title, col in [("Median error (%) by true focal range", "median_error_pct_by_true_range"),
                       ("Bias by true range (%; negative = guesses too short / too wide)", "bias_by_true_range_pct"),
                       ("Median error (%) by camera type", "median_error_pct_by_camera"),
                       ("Median error (%) by image type", "median_error_pct_by_type")]:
        md += [f"### {title}\n", pd.DataFrame({k: v[col] for k, v in a.items()}).T.to_markdown() + "\n"]
    iv = {k: v for k, v in a.items() if "interval_80_coverage" in v}
    if iv:
        md += ["### Range models: are the 80% intervals honest, and does confidence mean anything?\n",
               table(iv, ["interval_80_coverage_raw", "interval_80_coverage", "interval_80_median_width_x",
                          "median_error_pct_confident_half", "median_error_pct_unsure_half"]) + "\n"]
    c = res["clean_test_photos"]
    md += [f"## Clean photos only ({c[CONST]['n']:,}): photographers without linked accounts\n",
           "Use this set to compare models: the older ones were trained before linked accounts were found.\n",
           table(c, head) + "\n"]
    if res["final_vs_others"]:
        md += [f"### '{fin}' minus each other method (clean photos, paired bootstrap; negative error points = better)\n",
               pd.DataFrame(res["final_vs_others"]).T.to_markdown() + "\n"]
    if fin in c:
        md += ["### Stereotype check (final model, clean photos)\n",
               pd.DataFrame(c[fin]["stereotype_check"]).T.to_markdown() + "\n"]
    md += ["## Only photos inside GeoCalib's trained field-of-view range (vFoV 20-105 deg)\n",
           table(res["within_geocalib_trained_range"], ["n"] + head) + "\n"]
    if "GeoCalib (external benchmark)" not in methods:
        md += ["_GeoCalib not run yet: install it (see the script's docstring) and re-run with `--run-geocalib`._\n"]
    (paths.REPORTS / "focal_benchmark.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
