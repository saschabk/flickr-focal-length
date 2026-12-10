"""Publish the shareable focal model and its in-browser demo on Hugging Face.

Builds two folders under release/ (not in git), then uploads them:
  release/model -> huggingface.co/<user>/flickr-focal-length
                   model.safetensors + config.json (the weights of models/focal_dino_open.pt), a model card,
                   credits.csv (every training and validation photo, with its photographer's Flickr account,
                   its page and its license), and onnx/focal_int8.onnx: a compressed copy for browsers
  release/space -> huggingface.co/spaces/<user>/flickr-focal-length
                   a static Space (free hosting): demo/web and demo/examples. The page downloads the ONNX file
                   and runs it in the visitor's browser, so photos never leave their device.

The ONNX file takes the normalised 392 px image and returns the 48 bin probabilities, already averaged with the
mirror image as predict_image does. Its weights are stored in 8 bits (90 MB instead of 345 MB) but the arithmetic
is full-precision; before that, the script checks that the full-precision export gives PyTorch's probabilities.

Run:  python scripts/22_publish_hf.py                    build only, to check the folders
      python scripts/22_publish_hf.py --check 500        also compare the 8-bit copy with the full model on 500
                                                         test photos (reports/browser_model_check.json, ~20 min)
      python scripts/22_publish_hf.py --upload           build, then upload (log in first: hf auth login)
      python -m http.server 7870 --bind 127.0.0.1 --directory release
          then http://127.0.0.1:7870/space/?model=../model/onnx/focal_int8.onnx tries the page before uploading
The Hugging Face user name comes from the saved login, or --user. Needs: pip install onnx onnxruntime
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from flickrfocal import data, paths
from flickrfocal.browser import BrowserModel, weights_to_8bit
from flickrfocal.focal import BUCKET_LABELS, BUCKET_NAMES
from flickrfocal.modeling import Letterbox, load_model

NAME = "flickr-focal-length"
GITHUB = "https://github.com/saschabk/flickr-focal-length"
CHECKPOINT = paths.MODELS / "focal_dino_open.pt"
OUT = paths.ROOT / "release"
STATS = paths.REPORTS / "open_model_comparison.json"
BROWSER_CHECK = paths.REPORTS / "browser_model_check.json"  # written by --check
ONNX_FILE = "onnx/focal_int8.onnx"
WEB = paths.ROOT / "demo" / "web"
EXAMPLES = {"sunset_city_1.jpg": "A city at sunset", "sunset_city_2.jpg": "A city at sunset, another view"}


def plain(v):
    """config values as JSON (numpy numbers and arrays become plain numbers and lists)."""
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    return v


def photos_used(cfg: dict) -> pd.DataFrame:
    """Every photo the model learned from (train) or was tuned and calibrated on (val): the same selection as
    05_train.py and 13_calibrate_focal.py for a model trained with --open-licenses."""
    t = data.load_table()
    t = t[t["focal_bucket"].ge(0)]
    if not cfg.get("all_aspects"):
        t = t[t["uncropped"]]
    if cfg.get("exclude_phones"):
        t = t[t["camera_type"].ne("phone")]
    t = t[t["split"].isin(["train", "val"]) & data.open_license(t)]
    n_train = int(t["split"].eq("train").sum())
    if n_train != cfg["n_train"]:
        raise SystemExit(f"{n_train:,} training photos selected but the model saw {cfg['n_train']:,}; the data changed.")
    url = pd.read_parquet(paths.METADATA, columns=["flickr_id", "url"])
    title = pd.read_csv(paths.DOWNLOADS, usecols=["flickr_id", "title"], dtype={"title": str}).drop_duplicates("flickr_id")
    t = t.merge(url, on="flickr_id", how="left").merge(title, on="flickr_id", how="left")
    out = pd.DataFrame({
        "photo_id": t["flickr_id"],
        "title": t["title"].fillna(""),
        "photographer": t["url"].str.extract(r"flickr\.com/photos/([^/]+)/", expand=False),  # the account's Flickr path
        "photo_page": t["url"],
        "license": t["license"],
        "used_for": t["split"].map({"train": "training", "val": "validation"}),
    })
    return out.sort_values(["used_for", "photo_id"]).reset_index(drop=True)


def export_onnx(model, cfg: dict, out: Path, tmp: Path) -> None:
    """Full-precision ONNX export, checked against PyTorch, then the weights stored in 8 bits."""
    import onnxruntime as ort

    if not cfg.get("flip"):
        raise SystemExit("The browser model averages each photo with its mirror image; this model wasn't calibrated so.")
    net = BrowserModel(model).eval()
    x = torch.randn(1, 3, cfg["img_size"], cfg["img_size"], generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        lp = model(x)[0].log_softmax(1)
        ref = ((lp + model(x.flip(3))[0].log_softmax(1)) / 2).softmax(1)
        if (net(x) - ref).abs().max() > 1e-5:
            raise SystemExit("BrowserModel does not reproduce predict_image")
    fp32 = tmp / "focal_fp32.onnx"
    torch.onnx.export(net, (x,), str(fp32), input_names=["image"], output_names=["probs"], opset_version=17,
                      dynamo=False, do_constant_folding=True)
    got = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(got - ref.numpy()).max())
    if diff > 1e-5:
        raise SystemExit(f"The ONNX export differs from PyTorch by {diff:.2g}")
    n = weights_to_8bit(fp32, out)
    print(f"onnx: export matches PyTorch (max difference {diff:.1g}); {n} weight matrices in 8 bits, "
          f"{out.stat().st_size / 1e6:.1f} MB")


def check_browser_model(cfg: dict, fp32: Path, int8: Path, n: int) -> dict:
    """The 8-bit copy against the full-precision export (= PyTorch) and the camera-recorded focal lengths, on n
    random test photos, prepared as in predict_image."""
    import onnxruntime as ort

    from flickrfocal.estimate import error_pct, estimate
    from flickrfocal.focal import bucket_index
    from flickrfocal.modeling import build_transforms, open_upright

    tf = build_transforms("focal", False, cfg["img_size"], cfg["mean"], cfg["std"])
    pred = pd.read_csv(paths.REPORTS / "test_predictions" / "focal_dino_open.csv")
    s = pred.merge(data.load_table()[["flickr_id", "image_path"]], on="flickr_id").sample(n, random_state=0)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4  # leave the rest of the computer free
    sess = {k: ort.InferenceSession(str(f), opt, providers=["CPUExecutionProvider"])
            for k, f in (("full", fp32), ("browser", int8))}
    rows = []
    for i, r in enumerate(s.itertuples()):
        x = tf(open_upright(paths.ROOT / r.image_path)).unsqueeze(0).numpy()
        row = {"flickr_id": r.flickr_id, "true": r.f35}
        for k, ss in sess.items():
            e = estimate(cfg, ss.run(None, {"image": x})[0][0])
            row |= {k: e.mm, f"{k}_lo": e.lo, f"{k}_hi": e.hi, f"{k}_conf": e.confidence,
                    f"{k}_range": int(e.ranges.argmax())}
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} of {n} photos", flush=True)
    d = pd.DataFrame(rows)
    err = {k: np.array([error_pct(a, b) for a, b in zip(d[k], d["true"])]) for k in ("full", "browser")}
    gap = np.array([error_pct(a, b) for a, b in zip(d["browser"], d["full"])])
    true_range = bucket_index(d["true"].to_numpy())
    rng = np.random.default_rng(0)
    boot = [np.median(err["browser"][ix]) - np.median(err["full"][ix]) for ix in rng.integers(0, n, (1000, n))]
    res = {
        "photos": n,
        "median_error_pct": {k: round(float(np.median(v)), 2) for k, v in err.items()},
        "range_accuracy": {k: round(float((d[f"{k}_range"] == true_range).mean()), 3) for k in err},
        "interval_80_coverage": {k: round(float(d["true"].between(d[f"{k}_lo"], d[f"{k}_hi"]).mean()), 3) for k in err},
        "browser_minus_full_error_points": round(float(np.median(err["browser"]) - np.median(err["full"])), 2),
        "browser_minus_full_error_points_ci95": [round(float(np.percentile(boot, q)), 2) for q in (2.5, 97.5)],
        "estimate_gap_pct": {"median": round(float(np.median(gap)), 2), "p90": round(float(np.percentile(gap, 90)), 2),
                             "max": round(float(gap.max()), 1)},
        "same_range": round(float((d["browser_range"] == d["full_range"]).mean()), 3),
        "same_confidence": round(float((d["browser_conf"] == d["full_conf"]).mean()), 3),
    }
    BROWSER_CHECK.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


def browser_text(check: dict | None) -> str:
    """One or two sentences on how the 8-bit copy compares with the full model (from --check)."""
    if not check:
        return ""
    c = check
    lo, hi = c["browser_minus_full_error_points_ci95"]
    return (f"On {c['photos']:,} random test photos it was typically {c['median_error_pct']['browser']:.2f}% off, against "
            f"{c['median_error_pct']['full']:.2f}% for the full model (difference {c['browser_minus_full_error_points']:+.2f} "
            f"points, 95% CI {lo:+.1f} to {hi:+.1f}). Its estimates were typically {c['estimate_gap_pct']['median']:.1f}% "
            f"from the full model's, and it picked the same focal range for {c['same_range']:.1%} of the photos.")


def browser_section(user: str, cfg: dict, check: dict | None) -> str:
    s = cfg["img_size"]
    return f"""
## In a browser

[`{ONNX_FILE}`]({ONNX_FILE}) is a compressed copy that [the demo](https://huggingface.co/spaces/{user}/{NAME}) runs in
the visitor's browser with ONNX Runtime Web. Its weights are stored in 8 bits, so it is 90 MB instead of 345 MB;
the arithmetic is still done in 32-bit floats.

- **Input** `image`, 1 x 3 x {s} x {s}: the whole photo, its longest side resized to {s} px (Pillow's bicubic), centred on a
  square filled with RGB {tuple(Letterbox(s).fill)}, scaled to 0-1 and normalised with mean {cfg['mean']} and standard
  deviation {cfg['std']}.
- **Output** `probs`, 1 x {cfg['n_outputs']}: the probability of each focal length, already averaged with the mirror
  image. The estimate, 80% range and confidence come from these as in the Python code (`flickrfocal.estimate`).

{browser_text(check)}
"""


def model_card(user: str, cfg: dict, credits: pd.DataFrame, s: dict, check: dict | None) -> str:
    o, m, d, br = s["open"], s["main"], s["open_minus_main"], s["by_true_range"]
    n_tr, n_va = (credits["used_for"] == "training").sum(), (credits["used_for"] == "validation").sum()
    lic = credits["license"].value_counts()
    lic_rows = "\n".join(f"| {k} | {v:,} |" for k, v in lic.items())
    label = dict(zip(BUCKET_NAMES, BUCKET_LABELS))
    rng = "\n".join(f"| {label[k]} | {v['n']:,} | {v['open_median_error_pct']:.1f}% | {v['open_range_accuracy']:.0%} |"
                    for k, v in br.items())
    ci = lambda v: f"{v[0]:.1f}-{v[1]:.1f}"  # noqa: E731
    return f"""---
license: cc-by-sa-4.0
base_model: timm/vit_base_patch14_dinov2.lvd142m
datasets:
  - CTU-OU/FlickrExif
tags:
  - photography
  - focal-length
  - camera
  - dinov2
  - vision
---

# Focal length from pixels

Estimates the focal length a photo was taken at, in 35mm-equivalent millimetres, from the pixels alone. The model
outputs a probability for each of {cfg['n_outputs']} focal lengths from 8 to 2000 mm; from those it gives one estimate,
an 80% range and how sure it is.

- **Try it:** [the demo](https://huggingface.co/spaces/{user}/{NAME})
- **Code, report and how it was trained:** [{GITHUB.removeprefix('https://')}]({GITHUB})

This is the shareable version of the project's focal model. It was trained only on photos whose licenses allow
sharing, so it can be published; the main model also learned from non-commercial and no-derivatives photos and is
not published.

## How well it works

On {s['test_photos']:,} test photos by {s['photographers']:,} photographers it never saw (no photographer appears in
both training and test):

| | This model | Main model (not published) |
|---|---|---|
| Typical error (median) | {o['median_error_pct']:.1f}% (95% CI {ci(o['median_error_pct_ci'])}) | {m['median_error_pct']:.1f}% |
| Right focal range (one of six) | {o['range_accuracy']:.1%} | {m['range_accuracy']:.1%} |
| 80% ranges holding the true value | {o['interval_80_coverage']:.1%} | {m['interval_80_coverage']:.1%} |

The difference in typical error is {d['median_error_points']:+.1f} points (95% CI {d['median_error_points_ci'][0]:+.1f}
to {d['median_error_points_ci'][1]:+.1f}, from resampling whole photographers). By the photo's true focal range:

| True range | Test photos | Typical error | Right range |
|---|---|---|---|
{rng}

## Limitations

- **35mm-equivalent field of view**, not the millimetres printed on the lens: on a camera with a smaller sensor, the
  same lens gives a longer 35mm-equivalent value.
- **Cropped photos and digital zoom** look longer than the focal length the camera recorded.
- **Long lenses are the weak spot**, and there the 80% ranges hold the true value less often than promised.
- **Flat subjects** (a sign, a wall) look the same at any focal length; the model then gives a wide range.
- Trained on Creative Commons Flickr photos from 2000 to 2025, which lean toward enthusiast photography.

## Use

```python
# pip install torch torchvision timm safetensors huggingface_hub pillow
# pip install git+{GITHUB}
from huggingface_hub import snapshot_download
from flickrfocal.estimate import estimate
from flickrfocal.modeling import load_model, open_upright, predict_image

model, cfg = load_model(snapshot_download("{user}/{NAME}"))
probs, _ = predict_image(model, cfg, open_upright("photo.jpg"), "cpu")
print(estimate(cfg, probs).text())   # e.g. ~52mm (35mm-equivalent), 80% range 44-70mm (confident: ...)
```

`config.json` holds the settings the code needs: input size ({cfg['img_size']} px), the focal lengths behind each
output, the temperature for the 80% range ({cfg['temperature']}) and the cut-offs for the confidence words.
{browser_section(user, cfg, check)}
## Training

- **Starting point:** DINOv2 ViT-B/14 (`timm/vit_base_patch14_dinov2.lvd142m`, Apache-2.0), fine-tuned as a whole.
- **Photos:** {n_tr:,} for training and {n_va:,} for validation from [FlickrExif](https://huggingface.co/datasets/CTU-OU/FlickrExif)
  (Ramos et al., ICCV 2025), with the focal length the camera recorded converted to 35mm-equivalent. Photos whose
  shape shows they were cropped were left out.
- **Recipe:** 6 passes at 224 px, then 3 at 392 px; the validation photos chose the round to keep and calibrated the
  80% ranges. Each photo is also read mirrored, and the two answers averaged.
- **Test photos:** the same as the main model's, for a fair comparison; never used for training or choices.

## License and credits

The weights are shared under **CC BY-SA 4.0**: some of the photos they learned from are CC BY-SA, and the weights may
count as derived from them. Every photo used is listed in [`credits.csv`](credits.csv) with its title, the
photographer's Flickr account, the photo's page (where the photographer's name is shown) and its license:

| License | Photos |
|---|---|
{lic_rows}

## Sources

- Ramos et al. (2025). FlickrExif. ICCV 2025. [arXiv:2508.10637](https://arxiv.org/abs/2508.10637)
- Oquab et al. (2023). DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193
"""


def space_readme(user: str, onnx_mb: float) -> str:
    return f"""---
title: How long was the lens?
emoji: 📷
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
models:
  - {user}/{NAME}
short_description: Estimate a photo's focal length, in your browser
---

Upload a photo and a model estimates the focal length it was taken at (35mm-equivalent), from the pixels alone, with
an 80% range and how sure it is.

Your photo never leaves your device: the page downloads the model once ({onnx_mb:.0f} MB; the browser keeps it) and
runs it in your browser with ONNX Runtime Web, loaded from jsDelivr. Nothing is uploaded and there is no server-side
code.

- Model, its results and credits for the photos it learned from: [{user}/{NAME}](https://huggingface.co/{user}/{NAME})
- Code and the full report: [{GITHUB.removeprefix('https://')}]({GITHUB}) (this page is `demo/web`)

The example photos are not from the training data.
"""


def page_config(user: str, cfg: dict, stats: dict, check: dict | None, onnx: Path) -> dict:
    """What demo/web/app.js reads: where the model is, the settings estimate.py uses, and the test results."""
    keys = ["img_size", "mean", "std", "bin_centers_log2", "temperature", "width_cuts", "conf_error_pct", "n_train"]
    o = stats["open"]
    return {
        "model_url": f"https://huggingface.co/{user}/{NAME}/resolve/main/{ONNX_FILE}",
        "model_bytes": onnx.stat().st_size,
        "model_sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "model_page": f"https://huggingface.co/{user}/{NAME}",
        "github": GITHUB,
        **{k: cfg[k] for k in keys},
        "fill": list(Letterbox(cfg["img_size"]).fill),
        "stats": {"test_photos": stats["test_photos"], "photographers": stats["photographers"],
                  **{k: o[k] for k in ("median_error_pct", "range_accuracy", "interval_80_coverage")}},
        "browser_check": browser_text(check),
        "examples": [{"file": f"examples/{f}", "title": t} for f, t in EXAMPLES.items()],
    }


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def build(user: str, check_n: int = 0) -> tuple[Path, Path]:
    if OUT.exists():
        shutil.rmtree(OUT)
    mdir, sdir = OUT / "model", OUT / "space"
    mdir.mkdir(parents=True)

    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    cfg = plain(ck["config"])
    if not cfg.get("open_licenses"):
        raise SystemExit(f"{CHECKPOINT.name} was not trained with --open-licenses; it cannot be published.")
    save_file({k: v.contiguous() for k, v in ck["state_dict"].items()}, str(mdir / "model.safetensors"))
    write(mdir / "config.json", json.dumps(cfg, indent=2) + "\n")
    model, _ = load_model(mdir)  # the published files must give back exactly the same network
    same = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), ck["state_dict"].values()))
    if not same:
        raise SystemExit("model.safetensors does not match the checkpoint")

    onnx = mdir / ONNX_FILE
    with tempfile.TemporaryDirectory() as tmp:
        export_onnx(model, cfg, onnx, Path(tmp))
        if check_n:
            check_browser_model(cfg, Path(tmp) / "focal_fp32.onnx", onnx, check_n)
    check = json.loads(BROWSER_CHECK.read_text()) if BROWSER_CHECK.exists() else None

    credits = photos_used(cfg)
    credits.to_csv(mdir / "credits.csv", index=False, encoding="utf-8", lineterminator="\n")
    stats = json.loads(STATS.read_text())
    write(mdir / "README.md", model_card(user, cfg, credits, stats, check))

    shutil.copytree(WEB, sdir)
    # ?v=<hash of the page's code> on the links, so a browser holding an older copy fetches the new files together
    version = hashlib.sha256(b"".join((WEB / f).read_bytes() for f in ("app.js", "worker.js", "style.css"))).hexdigest()[:10]
    page = (sdir / "index.html").read_text(encoding="utf-8")
    for link in ('href="style.css"', 'src="app.js"'):
        if page.count(link) != 1:
            raise SystemExit(f"demo/web/index.html should contain {link} once")
        page = page.replace(link, link[:-1] + f'?v={version}"')
    write(sdir / "index.html", page)
    shutil.copytree(paths.ROOT / "demo" / "examples", sdir / "examples")
    write(sdir / "README.md", space_readme(user, onnx.stat().st_size / 1e6))
    write(sdir / "config.json", json.dumps(page_config(user, cfg, stats, check, onnx), indent=1) + "\n")
    print(f"model: {len(credits):,} photos credited ({(credits.used_for == 'training').sum():,} training), "
          f"weights {sum(t.numel() for t in ck['state_dict'].values()) / 1e6:.1f}M parameters")
    for d in (mdir, sdir):
        files = sorted(p for p in d.rglob("*") if p.is_file())
        print(f"{d.relative_to(paths.ROOT)}: " + ", ".join(f"{p.relative_to(d)} ({p.stat().st_size / 1e6:.1f} MB)" for p in files))
    return mdir, sdir


def upload(user: str, mdir: Path, sdir: Path) -> None:
    from huggingface_hub import HfApi
    api = HfApi()
    model_id, space_id = f"{user}/{NAME}", f"{user}/{NAME}"
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(mdir), repo_id=model_id, repo_type="model",
                      commit_message="Shareable focal-length model, model card, photo credits and a copy for browsers")
    api.create_repo(space_id, repo_type="space", space_sdk="static", exist_ok=True)  # static Spaces are free
    api.upload_folder(folder_path=str(sdir), repo_id=space_id, repo_type="space",
                      commit_message="Focal-length demo that runs in the browser")
    print(f"model: https://huggingface.co/{model_id}\nspace: https://huggingface.co/spaces/{space_id}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", help="Hugging Face user name (default: the logged-in account)")
    ap.add_argument("--check", type=int, default=0, metavar="N",
                    help="compare the 8-bit browser copy with the full model on N test photos")
    ap.add_argument("--upload", action="store_true", help="upload after building (needs: hf auth login)")
    args = ap.parse_args()
    user = args.user
    if not user:
        from huggingface_hub import whoami
        try:
            user = whoami()["name"]
        except Exception:
            raise SystemExit("Not logged in to Hugging Face: run  hf auth login  or pass --user NAME")
    mdir, sdir = build(user, args.check)
    if args.upload:
        upload(user, mdir, sdir)


if __name__ == "__main__":
    main()
