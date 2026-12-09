"""Step 21 - how much does training only on shareable photos cost? The open model against the main model.

The open model (focal_dino_open) uses the main model's recipe (DINOv2 ViT-B, 6 epochs at 224 px, then 3 at
392 px), but trains, picks its epochs and is calibrated only on photos whose license allows sharing a model
trained on them (data.OPEN_LICENSES: CC BY, CC BY-SA, public domain; no NonCommercial or NoDerivatives
clause). That is about a third of the photos. Both models are scored here on the same "clean" test photos as
in step 12, with paired person-level bootstrap intervals (photographers resampled, both models on the same draw).

Run (after training and 13_calibrate_focal.py --name focal_dino_open):
      python scripts/21_compare_open_model.py
Output: reports/open_model_comparison.json
"""
import importlib.util
import json

import numpy as np
import pandas as pd

from flickrfocal import data, paths
from flickrfocal.focal import BUCKET_NAMES, bucket_index

spec = importlib.util.spec_from_file_location("bench", paths.ROOT / "scripts" / "12_focal_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

OPEN, MAIN = "focal_dino_open", bench.FINAL
OUT = paths.REPORTS / "open_model_comparison.json"


def main() -> None:
    _, te = bench.test_rows()
    te = te[te["clean"]].reset_index(drop=True)
    preds = {}
    for name in (MAIN, OPEN):
        p = pd.read_csv(bench.PRED / f"{name}.csv").drop(columns="f35")
        preds[name] = te.merge(p, on="flickr_id", how="inner")
    assert preds[MAIN]["flickr_id"].tolist() == preds[OPEN]["flickr_id"].tolist(), "models scored on different photos"
    df = preds[MAIN]
    picks = bench.person_picks(df["person"].to_numpy())
    scores = {name: bench.score(d, picks) for name, d in preds.items()}

    f = df["f35"].to_numpy()
    err = {k: np.abs(np.log2(d["f35_pred"].to_numpy() / f)) for k, d in preds.items()}
    right = {k: bucket_index(d["f35_pred"].to_numpy()) == bucket_index(f) for k, d in preds.items()}
    d_err = [bench.med_pct(err[OPEN][i]) - bench.med_pct(err[MAIN][i]) for i in picks]
    d_rng = [100 * (right[OPEN][i].mean() - right[MAIN][i].mean()) for i in picks]
    diff = {"median_error_points": round(scores[OPEN]["median_error_pct"] - scores[MAIN]["median_error_pct"], 2),
            "median_error_points_ci": [round(float(v), 2) for v in np.percentile(d_err, [2.5, 97.5])],
            "range_accuracy_points": round(100 * (right[OPEN].mean() - right[MAIN].mean()), 1),
            "range_accuracy_points_ci": [round(float(v), 1) for v in np.percentile(d_rng, [2.5, 97.5])]}

    yb = np.array(BUCKET_NAMES)[bucket_index(f)]
    by_range = {r: {"n": int((m := yb == r).sum()),
                    "main_median_error_pct": round(bench.med_pct(err[MAIN][m]), 1),
                    "open_median_error_pct": round(bench.med_pct(err[OPEN][m]), 1),
                    "main_range_accuracy": round(float(right[MAIN][m].mean()), 3),
                    "open_range_accuracy": round(float(right[OPEN][m].mean()), 3)} for r in BUCKET_NAMES}
    lic = data.open_license(df)
    on_open = {k: {"n": int(lic.sum()), "median_error_pct": round(bench.med_pct(err[k][lic.to_numpy()]), 2)} for k in (MAIN, OPEN)}

    ck = __import__("torch").load(paths.MODELS / f"{OPEN}.pt", map_location="cpu", weights_only=False)["config"]
    res = {"test_photos": len(df), "photographers": int(df["person"].nunique()), "bootstrap_draws": len(picks),
           "open_model": {"n_train": ck.get("n_train"), "temperature": ck.get("temperature"),
                          "licenses": list(data.OPEN_LICENSES)},
           "main": {k: scores[MAIN][k] for k in ("median_error_pct", "median_error_pct_ci", "range_accuracy",
                                                 "range_accuracy_ci", "interval_80_coverage", "within_25pct")},
           "open": {k: scores[OPEN][k] for k in ("median_error_pct", "median_error_pct_ci", "range_accuracy",
                                                 "range_accuracy_ci", "interval_80_coverage", "within_25pct")},
           "open_minus_main": diff, "by_true_range": by_range, "on_open_licensed_test_photos": on_open}
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

    m, o = res["main"], res["open"]
    print(f"{len(df):,} clean test photos from {res['photographers']:,} photographers; open model trained on {ck.get('n_train'):,} photos")
    print(f"typical error: main {m['median_error_pct']:.1f}% {m['median_error_pct_ci']}, open {o['median_error_pct']:.1f}% "
          f"{o['median_error_pct_ci']}; open - main {diff['median_error_points']:+.2f} points {diff['median_error_points_ci']}")
    print(f"right range: main {m['range_accuracy']:.1%}, open {o['range_accuracy']:.1%}; open - main "
          f"{diff['range_accuracy_points']:+.1f} points {diff['range_accuracy_points_ci']}")
    print(f"80% range holds the truth: main {m['interval_80_coverage']:.1%}, open {o['interval_80_coverage']:.1%}")
    print(pd.DataFrame(by_range).T.to_string())
    print(f"wrote {OUT.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
