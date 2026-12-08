"""Step 8 (optional) - validate the 35mm-equivalent conversion against the camera's own value.

FlickrExif only stores the physical focal length, so step 1 *derives* f35 from crop
factors. Many cameras also write FocalLengthIn35mmFormat into EXIF; Flickr's resized
JPEGs strip it, but the Flickr API (flickr.photos.getExif) still returns it - plus the
LensModel, which FlickrExif lacks. This script samples ~2K photos stratified by
crop-factor source and camera type, fetches that EXIF, and reports how far our f35 is
from the camera-written value.

Needs your own (free, non-commercial) Flickr API key in an environment variable:
    $env:FLICKR_API_KEY = "<your key>"           # PowerShell, current window only
The key is only sent to api.flickr.com and is never printed or written to disk.
Flickr allows 3,600 calls/hour, so 2,000 photos take ~35 minutes. Resumable.

Run:  python scripts/08_validate_f35.py --dry-run        # show the sample, no API calls
      python scripts/08_validate_f35.py --n 2000
      python scripts/08_validate_f35.py --report-only    # rebuild the report from saved results
Output: data/processed/exif_api.csv, reports/f35_validation.md, reports/f35_validation.csv
"""
import argparse
import csv
import os
import time

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from flickrfocal import paths
from flickrfocal.focal import bucket_index, parse_mm

API = "https://api.flickr.com/services/rest/"
FIELDS = ["flickr_id", "stat", "error", "camera_api", "focal_api", "f35_camera", "lens_model", "fetched_at"]
TAGS_35 = {"FocalLengthIn35mmFormat", "FocalLengthIn35mmFilm"}
TAGS_LENS = ["LensModel", "Lens", "LensID", "LensType"]


def parse_exif(payload: dict) -> dict:
    """Extract the fields we need from a flickr.photos.getExif JSON response."""
    if payload.get("stat") != "ok":
        return {"stat": "fail", "error": f"{payload.get('code')}:{payload.get('message', '')}"[:120]}
    photo = payload.get("photo", {})
    tags = {}
    for e in photo.get("exif", []):
        val = (e.get("clean") or e.get("raw") or {}).get("_content", "")
        tags.setdefault(e.get("tag"), val)
    f35 = next((parse_mm(tags[t] if "mm" in str(tags[t]) else f"{tags[t]} mm") for t in TAGS_35 if t in tags), np.nan)
    lens = next((tags[t] for t in TAGS_LENS if tags.get(t)), "")
    return {"stat": "ok", "error": "", "camera_api": photo.get("camera", ""),
            "focal_api": parse_mm(tags.get("FocalLength", "")), "f35_camera": f35, "lens_model": str(lens)[:120]}


def sample(meta: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Stratify by (crop_source, camera_type, phone_module) so small groups get checked too."""
    m = meta[meta["focal_mm"].notna()].copy()
    m["stratum"] = m["crop_source"].astype(str) + " | " + m["camera_type"].astype(str) + \
        np.where(m["camera_type"].eq("phone"), " | " + m["phone_module"].astype(str), "")
    groups = m.groupby("stratum")
    per = max(1, n // groups.ngroups)
    parts = [g.sample(min(len(g), per), random_state=seed) for _, g in groups]
    s = pd.concat(parts)
    if len(s) < n:  # top up proportionally from the rest
        rest = m.drop(s.index)
        s = pd.concat([s, rest.sample(min(len(rest), n - len(s)), random_state=seed)])
    return s


def fetch(ids, key: str) -> None:
    new = not paths.EXIF_API.exists()
    sess = requests.Session()
    sess.headers["User-Agent"] = "flickrfocal-research/0.1 (non-commercial dataset study)"
    with open(paths.EXIF_API, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for pid in tqdm(ids, unit="photo"):
            t0 = time.time()
            row = {"flickr_id": int(pid), "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            try:
                r = sess.get(API, timeout=30, params={"method": "flickr.photos.getExif", "api_key": key,
                                                      "photo_id": int(pid), "format": "json", "nojsoncallback": 1})
                if r.status_code == 429:
                    time.sleep(60)
                row.update(parse_exif(r.json()) if r.status_code == 200 else
                           {"stat": "fail", "error": f"http_{r.status_code}"})
            except Exception as e:  # never log the exception text: it can contain the request URL (and key)
                row.update({"stat": "fail", "error": type(e).__name__})
            w.writerow({k: row.get(k, "") for k in FIELDS})
            fh.flush()
            time.sleep(max(0.0, 1.02 - (time.time() - t0)))  # stay under 3,600 calls/hour


def report(meta: pd.DataFrame) -> None:
    res = pd.read_csv(paths.EXIF_API).drop_duplicates("flickr_id", keep="last")
    d = res.merge(meta, on="flickr_id", how="left")
    ok = d[d["stat"].eq("ok")]
    both = ok[ok["f35"].notna() & ok["f35_camera"].gt(0)].copy()
    both["ratio"] = both["f35"] / both["f35_camera"]
    both["same_bucket"] = bucket_index(both["f35"]) == bucket_index(both["f35_camera"])

    def agg(g):
        return pd.Series({"n_compared": len(g), "median_ratio_ours_over_camera": round(g["ratio"].median(), 3),
                          "within_5pct": round((abs(g["ratio"] - 1) <= .05).mean(), 3),
                          "within_10pct": round((abs(g["ratio"] - 1) <= .10).mean(), 3),
                          "same_focal_range": round(g["same_bucket"].mean(), 3)})

    def cover(g):
        return pd.Series({"fetched_ok": int(g["stat"].eq("ok").sum()),
                          "camera_35mm_value_present": round(g["f35_camera"].gt(0).mean(), 3),
                          "lens_model_present": round(g["lens_model"].fillna("").astype(str).str.len().gt(0).mean(), 3)})

    by_src = both.groupby(["crop_source", "camera_type"]).apply(agg).reset_index()
    cov = d.groupby(["crop_source", "camera_type"]).apply(cover).reset_index()
    unresolved = ok[ok["f35"].isna() & ok["f35_camera"].gt(0)]
    lenses = ok["lens_model"].fillna("").astype(str)
    lenses = lenses[lenses.str.len() > 0].value_counts().head(15)
    by_src.to_csv(paths.REPORTS / "f35_validation.csv", index=False)
    md = ["# Validation of the 35mm-equivalent conversion\n",
          f"Fetched {len(res):,} photos via flickr.photos.getExif; {len(ok):,} returned EXIF "
          f"(owners can hide EXIF). Compared on {len(both):,} photos where both values exist.\n",
          f"**Overall:** median ours/camera = {both['ratio'].median():.3f}; within 10% = "
          f"{(abs(both['ratio'] - 1) <= .10).mean():.1%}; same focal range = {both['same_bucket'].mean():.1%}.\n"
          if len(both) else "No overlapping values yet.\n",
          "## Error by crop-factor source and camera type\n", by_src.to_markdown(index=False) + "\n",
          "## How often the camera writes the values\n", cov.to_markdown(index=False) + "\n",
          f"## Recoverable\n{len(unresolved):,} photos we could not resolve have a camera-written 35mm value.\n",
          "## Most common lens models in the sample\n",
          (lenses.rename("photos").to_markdown() if len(lenses) else "none") + "\n"]
    (paths.REPORTS / "f35_validation.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:3]))
    print(f"wrote {paths.REPORTS / 'f35_validation.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    paths.ensure_dirs()
    meta = pd.read_parquet(paths.METADATA)
    if args.report_only:
        return report(meta)

    s = sample(meta, args.n, args.seed)
    done = set(pd.read_csv(paths.EXIF_API)["flickr_id"]) if paths.EXIF_API.exists() else set()
    todo = s[~s["flickr_id"].isin(done)]
    print(f"sample {len(s):,} photos in {s['stratum'].nunique()} strata | already fetched {len(s) - len(todo):,} "
          f"| to fetch {len(todo):,} (~{len(todo) / 3500:.1f} h)")
    if args.dry_run:
        print(s["stratum"].value_counts().to_string())
        return
    key = os.environ.get("FLICKR_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set FLICKR_API_KEY first (free non-commercial key: https://www.flickr.com/services/apps/create/).")
    fetch(todo["flickr_id"].tolist(), key)
    report(meta)


if __name__ == "__main__":
    main()
