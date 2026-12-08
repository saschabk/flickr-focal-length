"""Step 16 - collect the numbers the documents quote into reports/facts.json.

Counts of photos, labels, splits and photographers are computed from the data itself, so the
report and guide never hardcode them. Scores live in the other result files (focal_benchmark.json,
type_metrics.json, teacher_metrics.json, method_comparison.json, eda_*.csv).

Run:  python scripts/16_collect_facts.py      (before 14_build_report.py)
"""
import json

import numpy as np
import pandas as pd

from flickrfocal import data, paths
from flickrfocal.focal import BUCKET_NAMES


def main() -> None:
    m = pd.read_parquet(paths.METADATA)
    F = {"rows": len(m), "accounts": int(m["owner"].nunique()), "people": int(m["person"].nunique()),
         "with_focal": int(m["focal_mm"].notna().sum()), "with_f35": int(m["f35"].notna().sum())}
    F["f35_share"] = round(F["with_f35"] / F["with_focal"], 4)
    r = m[m["f35"].notna()]
    F["f35_by_source"] = r["crop_source"].value_counts().to_dict()
    F["f35_by_camera"] = r["camera_type"].value_counts().to_dict()
    has = m[m["focal_mm"].notna()]
    F["phone_rows_with_focal"] = int(has["camera_type"].eq("phone").sum())
    F["unresolved_with_focal"] = int((has["f35"].isna()).sum())
    F["unresolved_phone"] = int((has["f35"].isna() & has["camera_type"].eq("phone")).sum())
    F["unresolved_no_source"] = int((has["f35"].isna() & has["crop_source"].eq("none")).sum())
    F["year_rows"] = int(m["year"].notna().sum())
    F["year_per_year"] = int(m["year"].value_counts().median())
    if paths.LINKED_ACCOUNTS.exists():
        la = pd.read_csv(paths.LINKED_ACCOUNTS)
        F["linked_accounts"], F["linked_people"] = len(la), int(la["person"].nunique())
    bad = paths.REPORTS / "eda_year_impossible_dates.csv"
    if bad.exists():
        b = pd.read_csv(bad).set_index("year")
        F["impossible_dates"] = {"total": int(b["impossible_date"].sum()), "ilc_2000": int(b.loc[2000, "ilc_impossible_date"]),
                                 "ilc_2000_of": int(b.loc[2000, "ilc_photos"])}

    d = pd.read_csv(paths.DOWNLOADS).drop_duplicates("flickr_id", keep="last")
    F["download_attempts"], F["downloaded"] = len(d), int(d["status"].eq("ok").sum())
    F["download_fail_share"] = round(1 - F["downloaded"] / F["download_attempts"], 4)

    t = data.load_table()
    F["downloaded_with_f35"] = int(t["f35"].notna().sum())
    F["downloaded_by_source"] = t.loc[t["f35"].notna(), "crop_source"].value_counts().to_dict()
    F["splits_downloaded"] = t["split"].value_counts().to_dict()
    f = t[t["f35"].notna()]
    F["dropped_by_aspect_filter"] = int((~f["uncropped"]).sum())
    f = f[f["uncropped"]]
    F["focal_n"] = f["split"].value_counts().to_dict()
    F["focal_people"] = f.groupby("split")["person"].nunique().to_dict()
    tr = f[f["split"].eq("train")]
    cnt = np.bincount(tr["focal_bucket"].astype(int), minlength=6)
    F["focal_train_by_range"] = dict(zip(BUCKET_NAMES, cnt.tolist()))
    w = (cnt.sum() / cnt) ** 0.5
    F["focal_loss_weights_power_half"] = dict(zip(BUCKET_NAMES, (w / w.mean()).round(2).tolist()))
    F["focal_train_by_camera"] = tr["camera_type"].value_counts(normalize=True).round(3).to_dict()
    F["focal_train_median_mm"] = round(float(tr["f35"].median()), 1)

    F["type_source"] = t["type_source"].value_counts().to_dict()
    F["type_share_final"] = t["type_label"].value_counts(normalize=True).round(3).to_dict()
    F["type_share_clip"] = t["pseudo_label"].value_counts(normalize=True).round(3).to_dict()
    ttr = t[t["split"].eq("train")]
    use = ttr[data.type_usable(ttr)]
    F["type_train_usable"] = len(use)
    F["type_train_all"] = len(ttr)
    F["type_train_by_class"] = use["type_label"].value_counts().to_dict()

    g = pd.read_csv(paths.GOLD_LABELS).drop_duplicates("flickr_id", keep="last")
    ok = g[g["label"].isin(paths.TYPE_CLASSES)]
    when = pd.to_datetime(g["labeled_at"], errors="coerce").sort_values()
    gaps = when.diff().dt.total_seconds()
    F["gold"] = {"made": len(g), "usable": len(ok), "by_class": ok["label"].value_counts().to_dict(),
                 "photographers": int(t.loc[t["gold_label"].notna(), "person"].nunique()),
                 "queue_modes": g["queue_mode"].value_counts().to_dict(),
                 "minutes_excluding_breaks": round(float(gaps[gaps < 60].sum() / 60), 1),
                 "median_seconds_per_label": round(float(gaps.median()), 1)}
    gg = t[t["gold_label"].notna()]
    for role, key in (("teacher_train", "teacher_train"), ("eval", "held_out")):
        s = gg[gg["gold_role"].eq(role)]
        F["gold"][key] = {"n": len(s), "photographers": int(s["person"].nunique()),
                          "by_class": s["gold_label"].value_counts().to_dict()}
    ex = paths.REPORTS / "f35_check_embedded_exif.csv"
    if ex.exists():
        e = pd.read_csv(ex)
        err = np.abs(e["f35"] / e["f35_camera_written"] - 1)
        F["embedded_exif_check"] = {"n": len(e), "median_error": round(float(err.median()), 4),
                                    "within_5pct": round(float((err <= .05).mean()), 3),
                                    "within_10pct": round(float((err <= .10).mean()), 3)}
        F["embedded_exif_check"]["by_camera"] = {
            c: {"n": int(k.sum()), "within_10pct": round(float((err[k] <= .10).mean()), 3)}
            for c in e["camera_type"].unique() if (k := e["camera_type"].eq(c)).any()}
    (paths.REPORTS / "facts.json").write_text(json.dumps(F, indent=1, default=str))
    print(json.dumps(F, indent=1, default=str))


if __name__ == "__main__":
    main()
