"""Step 2 - download a sample of the FlickrExif images.

FlickrExif ships photo *page* URLs. Flickr's public oEmbed endpoint turns a page
URL into a static image URL (no API key needed); we then fetch a resized JPEG.

The sample is a fixed, seeded shuffle of all photos with a known 35mm-equivalent
focal length PLUS smartphone photos whose module could not be resolved (selfie
cameras, non-Apple tele / ultra-wide). Those have no f35, but downloading them
lets the EDA count, per image type, what the focal analysis had to leave out
(dropping them silently would bias e.g. portraits away from selfies).
`--n 5000` today and `--n 40000` tomorrow extends the same sample.
Already-attempted photos are skipped, so the script is safe to re-run / resume.

Run:  python scripts/02_download_images.py --n 40000
      python scripts/02_download_images.py --n 300          # quick smoke test

Sizes (longest edge): n=320, z=640 (default), c=800, b=1024.
"""
import argparse
import csv
import io
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from flickrfocal import paths

OEMBED = "https://www.flickr.com/services/oembed/"
FIELDS = ["flickr_id", "status", "image_path", "width", "height", "license", "license_id",
          "title", "image_url", "attempted_at"]
_SIZE_RE = re.compile(r"(_[a-z])?\.(jpg|jpeg|png|gif)$", re.I)
_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        s = requests.Session()
        s.headers["User-Agent"] = "flickrfocal-research/0.1 (non-commercial dataset study)"
        _local.s = s
    return _local.s


def get(url, **kw) -> requests.Response:
    """GET with polite exponential backoff on 429/5xx."""
    for attempt in range(5):
        r = session().get(url, timeout=30, **kw)
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt + random.random()))
            continue
        return r
    return r


def fetch_one(flickr_id: int, page_url: str, size: str) -> dict:
    row = {"flickr_id": flickr_id, "status": "error", "image_path": "", "width": "", "height": "",
           "license": "", "license_id": "", "title": "", "image_url": "",
           "attempted_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        r = get(OEMBED, params={"format": "json", "url": page_url})
        if r.status_code == 404:
            row["status"] = "gone"  # deleted / made private since the dataset was built
            return row
        if r.status_code != 200:
            row["status"] = f"oembed_{r.status_code}"
            return row
        meta = r.json()
        if meta.get("type") != "photo" or not meta.get("url"):
            row["status"] = "not_photo"
            return row
        img_url = _SIZE_RE.sub(lambda m: f"_{size}.{m.group(2)}", meta["url"])
        row.update(license=meta.get("license", ""), license_id=meta.get("license_id", ""),
                   title=str(meta.get("title", ""))[:200], image_url=img_url)
        ir = get(img_url)
        if ir.status_code != 200 or not ir.headers.get("content-type", "").startswith("image"):
            row["status"] = f"image_{ir.status_code}"
            return row
        im = Image.open(io.BytesIO(ir.content))
        im.load()
        out = paths.IMAGES / f"{flickr_id}.jpg"
        if im.format == "JPEG":
            out.write_bytes(ir.content)
        else:
            im.convert("RGB").save(out, quality=92)
        row.update(status="ok", image_path=out.relative_to(paths.ROOT).as_posix(),
                   width=im.width, height=im.height)
    except Exception as e:  # network hiccups, corrupt images, etc.
        row["status"] = f"error:{type(e).__name__}"
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40000, help="sample size (photos to attempt)")
    ap.add_argument("--size", default="z", choices=list("nzcb"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retry-errors", action="store_true", help="re-attempt rows that errored")
    args = ap.parse_args()
    paths.ensure_dirs()

    meta = pd.read_parquet(paths.METADATA, columns=["flickr_id", "url", "f35", "focal_mm", "camera_type"])
    if paths.DOWNLOAD_ORDER.exists():  # frozen order: correcting labels later must not reshuffle the sample
        order = pd.read_parquet(paths.DOWNLOAD_ORDER)["flickr_id"]
    else:
        eligible = meta["f35"].notna() | (meta["camera_type"].eq("phone") & meta["focal_mm"].notna())
        ids = meta.loc[eligible, "flickr_id"].sort_values().reset_index(drop=True)
        order = ids.iloc[np.random.default_rng(args.seed).permutation(len(ids))]
        order.to_frame().to_parquet(paths.DOWNLOAD_ORDER, index=False)
    sample = meta.set_index("flickr_id").loc[order.iloc[: args.n].to_numpy()].reset_index()

    done = set()
    if paths.DOWNLOADS.exists():
        log = pd.read_csv(paths.DOWNLOADS)
        keep = log if not args.retry_errors else log[~log["status"].astype(str).str.startswith("error")]
        done = set(keep["flickr_id"].astype("int64"))
        if args.retry_errors and len(keep) < len(log):
            keep.to_csv(paths.DOWNLOADS, index=False)
    todo = sample[~sample["flickr_id"].isin(done)]
    print(f"sample {len(sample):,} | already attempted {len(sample) - len(todo):,} | to fetch {len(todo):,}")
    if todo.empty:
        return

    new_file = not paths.DOWNLOADS.exists()
    lock = threading.Lock()
    counts: dict[str, int] = {}
    with open(paths.DOWNLOADS, "a", newline="", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        futs = [pool.submit(fetch_one, int(i), u, args.size) for i, u in zip(todo["flickr_id"], todo["url"])]
        bar = tqdm(as_completed(futs), total=len(futs), unit="img")
        for k, f in enumerate(bar):
            row = f.result()
            with lock:
                w.writerow(row)
                counts[row["status"]] = counts.get(row["status"], 0) + 1
                if k % 50 == 0:
                    fh.flush()
                    bar.set_postfix(ok=counts.get("ok", 0), gone=counts.get("gone", 0))
    print("status counts:", counts)


if __name__ == "__main__":
    main()
