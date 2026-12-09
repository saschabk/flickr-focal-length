"""Step 13 - calibrate a focal model and write its test predictions.

For a range model (--head dist):
  1. Predict every VALIDATION photo (averaging the photo and its mirror image).
  2. Temperature: networks trained to convergence are over-confident, so the raw 80% ranges
     hold the truth too rarely. Softening the predicted distribution by one number T, picked
     so that the 80% range covers 80% of the validation photos, fixes that without retraining.
  3. Confidence words: the raw range width ranks photos by how sure the model is. The narrowest
     third of validation photos is called "confident", the widest third "unsure"; the typical
     error of each third is stored so the prediction tool can state it.
  4. Store T, the cut-offs and the mirror setting in the checkpoint (07_predict.py uses them).
  5. Predict the TEST photos and write reports/test_predictions/<name>.csv for 12_focal_benchmark.py.
Nothing is fitted or chosen on the test photos.

For the original one-number model (--head bucket) only step 5 applies.

Run:  python scripts/13_calibrate_focal.py --name focal_dino
"""
import argparse
import ctypes
import json

import numpy as np
import pandas as pd
import torch

from flickrfocal import data, paths
from flickrfocal import focal_dist as fd
from flickrfocal.focal import BUCKET_NAMES
from flickrfocal.modeling import ImageTable, build_transforms, load_checkpoint, predict_probs

PRED = paths.REPORTS / "test_predictions"


def rows(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The current validation / test photos for this kind of model."""
    t = data.load_table()
    t = t[t["focal_bucket"].ge(0)]
    if not cfg.get("all_aspects"):
        t = t[t["uncropped"]]
    if cfg.get("exclude_phones"):
        t = t[t["camera_type"].ne("phone")]
    va = t[t["split"].eq("val")]
    if cfg.get("open_licenses"):  # a shareable model is calibrated on open-licensed photos only; its test photos are the usual ones
        va = va[data.open_license(va)]
    return va.reset_index(drop=True), t[t["split"].eq("test")].reset_index(drop=True)


def soften(logp: np.ndarray, T: float) -> np.ndarray:
    z = logp / T
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def coverage(p, c, f_true, q=(0.1, 0.9)) -> float:
    lo_hi = 2.0 ** fd.quantiles_log2(p, c, q)
    return float(np.mean((f_true >= lo_hi[:, 0]) & (f_true <= lo_hi[:, 1])))


@torch.no_grad()
def one_number(model, cfg, image_paths, dev, bs) -> np.ndarray:
    """mm estimates of the original model (bucket head + regression)."""
    tf = build_transforms(cfg["task"], False, cfg["img_size"], cfg["mean"], cfg["std"])
    dl = torch.utils.data.DataLoader(ImageTable(image_paths, [0] * len(image_paths), None, tf), batch_size=bs, num_workers=2)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev) == "cuda"):
        out = [model(x.to(dev))[1].float().cpu() for x, _, _ in dl]
    return 2.0 ** (torch.cat(out).numpy() * cfg["f35_log2_sd"] + cfg["f35_log2_mu"])


def pct(err_stops) -> float:
    return round(float(2 ** np.median(err_stops) - 1) * 100, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="model name, e.g. focal_dino (models/<name>.pt)")
    ap.add_argument("--target", type=float, default=0.80, help="desired coverage of the 80%% interval")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-flip", action="store_true", help="do not average with the mirror image")
    args = ap.parse_args()
    try:  # below-normal priority, so the computer stays usable
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except (AttributeError, OSError):
        pass
    PRED.mkdir(exist_ok=True)
    ckpt_path = paths.MODELS / f"{args.name}.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(ckpt_path, dev)
    va, te = rows(cfg)
    print(f"validation {len(va):,} / test {len(te):,} photos")
    out = te[["flickr_id", "f35"]].copy()
    if cfg.get("head") != "dist":
        out["f35_pred"] = one_number(model, cfg, te["image_path"], dev, args.batch_size).round(2)
        out.to_csv(PRED / f"{args.name}.csv", index=False)
        print(f"wrote {args.name}.csv (one-number model: nothing to calibrate)")
        return

    c = np.array(cfg["bin_centers_log2"])
    flip = not args.no_flip

    def logp(df, fl):
        return np.log(np.clip(predict_probs(model, cfg, df["image_path"], dev, args.batch_size, workers=2, flip=fl), 1e-12, 1))

    logp_va = logp(va, flip)
    f_va = va["f35"].to_numpy()
    grid = np.round(np.arange(1.0, 8.01, 0.05), 2)
    covs = np.array([coverage(soften(logp_va, T), c, f_va) for T in grid])
    T = float(grid[np.argmin(np.abs(covs - args.target))])
    _, med_va, lo_va, hi_va = fd.summarize(soften(logp_va, 1.0), c)
    val_dir = paths.REPORTS / "val_predictions"  # read by 18_compare_steps.py
    val_dir.mkdir(exist_ok=True)
    va[["flickr_id"]].assign(f35_pred=med_va).to_csv(val_dir / f"{args.name}.csv", index=False)
    w_va = np.log2(hi_va / lo_va)
    e_va = np.abs(np.log2(med_va / f_va))
    cuts = [round(float(v), 3) for v in np.quantile(w_va, [1 / 3, 2 / 3])]
    thirds = [w_va <= cuts[0], (w_va > cuts[0]) & (w_va <= cuts[1]), w_va > cuts[1]]
    info = {"flip": flip, "temperature": T, "width_cuts": cuts,
            "val": {"n": len(va), "median_error_pct": pct(e_va), "coverage_raw": round(float(covs[0]), 3),
                    "coverage_calibrated": round(float(covs[grid == T][0]), 3),
                    "median_error_pct_by_confidence_third": [pct(e_va[m]) for m in thirds]}}

    # Best of both: the point estimate and the confidence ranking come from the RAW distribution
    # (sharper, and its width ranks photos by how sure the model is); the 80% interval comes from
    # the CALIBRATED one (so it really holds the truth about 80% of the time).
    logp_te = logp(te, flip)
    f_te = te["f35"].to_numpy()
    six, med, lo_raw, hi_raw = fd.summarize(soften(logp_te, 1.0), c)
    _, _, lo, hi = fd.summarize(soften(logp_te, T), c)
    out["f35_pred"], out["f35_lo"], out["f35_hi"] = med.round(2), lo.round(2), hi.round(2)
    out["f35_lo_raw"], out["f35_hi_raw"] = lo_raw.round(2), hi_raw.round(2)
    out["width_raw_stops"] = np.log2(hi_raw / lo_raw).round(4)  # smaller = more confident
    out["most_likely_range"] = [BUCKET_NAMES[i] for i in six.argmax(1)]
    out.to_csv(PRED / f"{args.name}.csv", index=False)
    info["test"] = {"n": len(te), "coverage_raw": round(coverage(soften(logp_te, 1.0), c, f_te), 3),
                    "coverage_calibrated": round(float(np.mean((f_te >= lo) & (f_te <= hi))), 3)}
    (paths.REPORTS / f"{args.name}_calibration.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck["config"].update(temperature=T, flip=flip, width_cuts=cuts,
                        conf_error_pct=info["val"]["median_error_pct_by_confidence_third"])
    torch.save(ck, ckpt_path)
    print(f"saved temperature, cut-offs and mirror setting into {ckpt_path.name}; wrote test_predictions/{args.name}.csv")


if __name__ == "__main__":
    main()
