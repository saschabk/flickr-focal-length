"""Step 17 - is a focal model memorising? Score training photos exactly like validation photos.

Takes a random sample of the model's training photos and all validation photos, scores both
without augmentation or dropout, and compares them. A much lower error on the training photos
means the model remembers them. Validation photos come from people who are not in training.
Never touches the test photos.

Run:  python scripts/17_check_overfitting.py --name focal_dino [--n 10000]
Output: reports/<name>_overfitting.json
"""
import argparse
import ctypes
import json

import numpy as np
import pandas as pd
import torch

from flickrfocal import data, paths
from flickrfocal import focal_dist as fd
from flickrfocal.focal import BUCKET_NAMES, bucket_index
from flickrfocal.modeling import load_checkpoint, predict_probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()
    try:  # below-normal priority, so the computer stays usable
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    except (AttributeError, OSError):
        pass
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(paths.MODELS / f"{args.name}.pt", dev)
    t = data.load_table()
    t = t[t["f35"].notna() & t["uncropped"]]
    tr, va = t[t["split"].eq("train")], t[t["split"].eq("val")]
    tr = tr.sample(min(args.n, len(tr)), random_state=0)
    c, out = np.array(cfg["bin_centers_log2"]), {"model": args.name}
    for key, d in (("train_sample", tr), ("validation", va)):
        p = predict_probs(model, cfg, d["image_path"], dev, args.batch_size, workers=1).astype(float)
        _, med, lo, hi = fd.summarize(p, c)
        f = d["f35"].to_numpy()
        err, yb, pb = np.abs(np.log2(med / f)), bucket_index(f), bucket_index(med)
        codes = pd.factorize(d["person"])[0]
        groups = [np.flatnonzero(codes == k) for k in range(codes.max() + 1)]
        rng = np.random.default_rng(0)
        boot = [np.median(err[np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])]) for _ in range(500)]
        pct = lambda e: round(float(2 ** e - 1) * 100, 1)  # noqa: E731
        out[key] = {"n": len(d), "people": len(groups), "median_error_pct": pct(np.median(err)),
                    "median_error_pct_ci": [pct(v) for v in np.percentile(boot, [2.5, 97.5])],
                    "range_accuracy": round(float(np.mean(yb == pb)), 3),
                    "raw_80_range_coverage": round(float(np.mean((f >= lo) & (f <= hi))), 3),
                    "median_error_pct_by_true_range": {b: pct(np.median(err[yb == k])) for k, b in enumerate(BUCKET_NAMES)},
                    "median_error_pct_by_camera": {k: pct(np.median(err[d["camera_type"].eq(k)])) for k in ("ilc", "compact", "phone")}}
        print(key, json.dumps(out[key]), flush=True)
    (paths.REPORTS / f"{args.name}_overfitting.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
