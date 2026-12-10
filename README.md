# Can a photo tell you what lens took it?

[![tests](https://github.com/saschabk/flickr-focal-length/actions/workflows/tests.yml/badge.svg)](https://github.com/saschabk/flickr-focal-length/actions/workflows/tests.yml)

Estimating a photo's focal length from its pixels, and testing whether the kind of photo (portrait, landscape, a mix of the two, or something else) predicts the lens, on 133,213 Flickr photos.

**[Live demo](https://huggingface.co/spaces/saschabk/flickr-focal-length)** · **[Two-page summary (PDF)](reports/Flickr_Focal_Length_Summary.pdf)** · **[Full report (PDF, 30 pages)](reports/Flickr_Focal_Length_Report.pdf)** · [Method history](reports/method_decision.md) · [Exploratory analysis notebook](notebooks/eda_results.ipynb)

## Findings

- **Photographers do choose different lenses for different subjects, but loosely.** On interchangeable-lens cameras, portraits have a median of 64 mm and landscapes 43 mm (35mm-equivalent), but their middle halves overlap (37-105 and 28-81 mm).
- **So the type of photo barely predicts the lens.** Naming the most common focal range for a photo's type is right 35% of the time, against 34% for always guessing "wide". The gain (+1.1 [-1.1 to +3.3] points, 95% CI) could be zero.
- **The pixels do.** A fine-tuned DINOv2 model names the right range (one of six) 73% of the time and is typically 12.2% off the true 35mm-equivalent focal length.

![Share of test photos given the right focal range: always the most common range 34%, the most common range of the photo's type 35%, the final model 73%](reports/figures/report_type_vs_pixels.png)

*Share of test photos given the right focal range, with 95% intervals. Test photos come from 1,421 photographers the models never saw.*

| Result | Compared with |
|---|---|
| **12.2%** typical (median) focal-length error [95% CI 11.2–13.1%] | 62% for always guessing the median focal length |
| **73%** right focal range | 35% from the photo's type alone |
| **81%** of the calibrated "80% ranges" contain the true focal length | 71% before calibration |
| **85%** image-type accuracy on 505 held-out hand labels (population-weighted) | 59% for zero-shot CLIP |
| **90%** of 100 hand labels repeated when I labeled the photos again, blind, a week later (Cohen's kappa 0.87) | the type model's 85% against my first labels |

## What I did

1. **Built the ground truth.** Converted camera metadata for 285,649 photos to 35mm-equivalent focal length with rules and lookup tables (lensfun, a sensor database, phone tables), then downloaded 133,213 images.
2. **Defined and labeled photo types.** Wrote type definitions that never use what a lens does (framing, blur, how wide the view looks), hand-labeled 1,409 photos, trained a "teacher" on frozen CLIP and DINOv2 features to relabel every photo, and trained my own ConvNeXt type model on the teacher's labels.
3. **Trained the focal-length model.** Fine-tuned DINOv2 ViT-B to output a probability distribution over 48 focal lengths from 8 to 2000 mm. It reports an estimate, an 80% range calibrated by temperature scaling, and how sure it is.
4. **Evaluated it carefully.** Splits by photographer, with several accounts of the same person found and kept together; paired person-level bootstrap intervals; methods chosen on validation photos and scored on test photos; a rule for adopting the larger model fixed before seeing the result; every subgroup claim retested on a second set of photographers.

![Typical focal-length error of every model version on the same test photos, from 61.5% for a constant guess to 12.2% for the final model](reports/figures/report_focal_progress.png)

## What went wrong, and what I changed

- **The automatic labeler was biased by the lens.** Zero-shot CLIP was right on 51% of my hand-labeled photos under 35 mm but 75% at 135 mm or longer. Labels like that would have built the answer into the question, so hand labels and the teacher replaced them; their gaps are not clearly different from zero.
- **A camera rule mislabeled 3,633 photos.** Nikon Coolpix compacts were treated as phones and given 26 mm. A review caught it, and the model itself was the best evidence for the fix: the previous model was typically 37% away from the old values but 15% from the corrected ones.
- **Bigger images helped overall, not everywhere.** At 392 pixels the right range fell for short-telephoto photos and wide-angle portraits, on both test and validation photos. The report says so and withdraws earlier claims that did not survive retesting.

## Built with

Python, PyTorch, timm (DINOv2, ConvNeXt), open_clip (CLIP ViT-L/14), scikit-learn, pandas, matplotlib, reportlab, Gradio and ONNX Runtime Web, on one NVIDIA RTX 3080 (10 GB).

## Repository layout

| Folder | Contents |
|---|---|
| `src/flickrfocal/` | Library code: crop factors, data loading, models, labeling, plots |
| `scripts/` | The pipeline, numbered in the order it was built (see Pipeline) |
| `demo/` | Web demo: upload a photo, get its focal length with an 80% range. `web/` is the online version, which runs the model in the browser; `app.py` runs it on this computer (Gradio); `examples/` holds two photos that are not from the dataset |
| `notebooks/` | Exploratory data analysis with charts |
| `reports/` | Report and two-page summary PDFs, figures, result files (JSON, CSV) and per-photo test and validation predictions |
| `data/labels/` | My hand labels and the machine labels used for training |
| `data/reference/` | Camera tables written for this project (corrections, overrides, phone cameras, release years) |
| `tests/` | Unit tests (pytest), run on every push by GitHub Actions |

Model weights and photos are not included (see Licenses).

---

## Dataset: FlickrExif (ICCV 2025)

[FlickrExif](https://huggingface.co/datasets/CTU-OU/FlickrExif) ([paper](https://arxiv.org/abs/2508.10637)): 356K CC-licensed, safe-for-work Flickr photos sampled evenly **every month from Jan 2000 to Aug 2025** (2–4K per month, max 10 per photographer per month), with camera make, model, exposure, aperture, ISO and focal length. Metadata is a 13 MB parquet; images are fetched from Flickr.

| Candidate | Why not (or not alone) |
|---|---|
| YFCC100M | Photos stop in 2014 (pre-smartphone era), EXIF is a separate 100M-row bz2 behind AWS/Webscope access. FlickrExif is effectively its modern, curated successor. |
| Unsplash Lite | Good quality and has `exif_focal_length`, but only 25K photos, a curated "stock" style, and the same raw (non-35mm) focal length. Useful later as an out-of-distribution test set. |
| RAISE / MIT-Adobe FiveK | Full EXIF in RAW files, but 5–8K photos from a handful of cameras: too narrow for "what do photographers use". |
| Flickr API scrape | Returns `FocalLengthIn35mmFormat` and lens model, but needs an API key and runs at 3,600 calls/hour. Step 8 is written to use it to *validate* the crop-factor conversion; not run yet. |

### Why a separate EXIF table instead of images-with-metadata?

The resized images Flickr serves keep almost no EXIF: 103 of the 133,213 downloaded files still contain a focal length. So the table is the only place the camera data survives. The upside is that the population study (285,649 photos) runs on metadata alone; pixels are only needed for image-type labels and the models. The cost: 5.0% of links have died, and only 5 EXIF fields exist, so 35mm values must be derived (step 8 would validate them against the Flickr API; not run yet).

---

## Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

### Tests

With the environment active, `python -m pytest` runs 66 tests in a few seconds, without photos, model weights or a GPU. They cover the crop-factor rules (with a regression test for the Coolpix bug), the six focal ranges and crop checks, the focal model's output distribution and how one photo's estimate is read from it, the rule that type prompts never describe lens effects, the hand-label split by photographer and the open-licence filter. GitHub Actions runs them on every push.

### Data (not included in this repository)

The camera metadata and the two camera databases are downloaded into `data/raw/`; the photos themselves are fetched from Flickr by step 2.

```powershell
New-Item -ItemType Directory -Force data\raw\lensfun
curl.exe -L "https://huggingface.co/datasets/CTU-OU/FlickrExif/resolve/main/data/train-00000-of-00001.parquet" -o data\raw\flickrexif.parquet
curl.exe -L "https://huggingface.co/datasets/CTU-OU/FlickrExif/resolve/main/split_data/split_data_target_attribute%3DYear.json" -o data\raw\flickrexif_year.json
curl.exe -L "https://raw.githubusercontent.com/openMVG/CameraSensorSizeDatabase/master/sensor_database_detailed.csv" -o data\raw\sensor_database_detailed.csv
git clone --depth 1 https://github.com/lensfun/lensfun $env:TEMP\lensfun
Copy-Item $env:TEMP\lensfun\data\db\*.xml data\raw\lensfun\
```

Newer copies of lensfun and the sensor database may resolve a few more cameras than the copies used here, so counts can differ slightly.

## Demo

**[Try it online](https://huggingface.co/spaces/saschabk/flickr-focal-length).** The page runs the model in your browser, so your photo never leaves your device: it downloads a compressed copy of the model once (90 MB) and runs it on the graphics card where the browser allows (a tenth of a second per photo on an RTX 3080), otherwise on the processor (about 11 seconds on the same computer). `python demo/app.py` starts the same demo on this computer at http://127.0.0.1:7860. Upload a photo and it shows the estimated focal length, the 80% range, how sure the model is, the chance of each focal range and, when the photo's metadata has one, the focal length the camera recorded. The estimate comes from the pixels only. `--examples <folder>` adds clickable example photos.

![The demo: a photo of a city at sunset is estimated at about 52 mm (35mm-equivalent), 80% range 44 to 70 mm, confident](demo/demo.gif)

The demo uses a copy of the focal model trained the same way on only the 31,534 training photos whose licences allow sharing (CC BY, CC BY-SA and public domain), so that it can be published. On the same 10,294 test photos it is typically 12.9% off, against 12.2% for the main model (+0.7 points, 95% CI +0.2 to +1.3), and names the right range 71% of the time against 73%. Its weights are on [Hugging Face](https://huggingface.co/saschabk/flickr-focal-length), with credits for every photo it learned from, not in this repository; the commands under Pipeline rebuild it in about an hour and a half on an RTX 3080, and step 22 publishes it. The online page uses a copy whose weights are stored in 8 bits: on 500 test photos its estimates were typically 0.2% from the full model's, and it named the same focal range for 99.8% of them.

## Pipeline

| Step | Command | What it does |
|---|---|---|
| 1 | `python scripts/01_prepare_metadata.py` | Parse focal length, resolve crop factor, compute **f35**, bucket it, add year, split train/val/test **by person** (linked accounts together; people who straddled the splits are excluded). → `data/processed/metadata.parquet` |
| 2 | `python scripts/02_download_images.py --n 140000` | Fetch a seeded random sample via Flickr oEmbed (no API key). Includes unresolved phone shots (selfies etc.) so their exclusion can be counted. Resumable; logs licenses. |
| 3 | `python scripts/03_pseudo_label.py` | Zero-shot CLIP (ViT-L/14) with **content-only prompts** labels each image (starting point only). → `data/labels/pseudo_labels.parquet` |
| 4 | `python scripts/04_label_tool.py` (+ `--mode random`) | Desktop app: hand-label test-split images with keys 1–4. These **gold labels** define the types, train the teacher (70%) and score the type model (30%). |
| 4, 20 | `python scripts/04_label_tool.py --relabel 100`, then `python scripts/20_label_agreement.py` | Blind second pass over 100 labeled photos (25 per type, earlier label hidden, saved to `data/labels/relabels.csv`), then agreement, kappa and per-type changes with person-bootstrap intervals (`reports/label_agreement.json`). |
| 11 | `python scripts/11_train_teacher.py` | **Run after labeling.** Trains a "teacher" (average of logistic regression and RBF-SVM on frozen CLIP + DINOv2 features) on 70% of my hand labels, scores it on the held-out 30% (by person), and relabels all images. Re-run whenever you add hand labels. |
| 15 | `python scripts/15_find_linked_accounts.py` | Finds accounts of the same person (same photo, same EXIF, two accounts). Needs the cached embeddings from step 11; then re-run step 1. |
| 10 | `python scripts/10_vlm_label.py` (optional, not used) | Relabel with a vision-language model instead: `--backend local` (free, hours on the GPU) or `--backend claude` (Anthropic API, paid; `--dry-run` estimates cost). |
| 5 | `python scripts/05_train.py --task type ...` / `--task focal --head dist ...` | Fine-tune an image network on the pixels. `--gentle` keeps RAM, CPU and GPU use low enough to keep working on the computer. `--no-test` reports validation only. Commands used are below. |
| 13 | `python scripts/13_calibrate_focal.py --name focal_dino` | Fits a temperature on validation photos so the "80% range" holds about 80% of true values, sets the confidence cut-offs, writes test predictions. |
| 17 | `python scripts/17_check_overfitting.py --name focal_dino` | Scores training photos exactly like validation photos: is the model memorising? |
| 12 | `python scripts/12_focal_benchmark.py` (`--run-geocalib`) | Scores every focal model on the same test photos (all, and "clean": without linked accounts) with paired comparisons, and, once you install it, **GeoCalib as an external yardstick only**. |
| 18 | `python scripts/18_compare_steps.py` | Compares the 224 px and 392 px steps on every group (focal range, camera, type by lens), on test **and** validation photos, with paired person-bootstrap intervals; also the type-only gain and labeller accuracy by lens. |
| 9 | `python scripts/09_compare_methods.py` | Alternatives: models on frozen CLIP / DINOv2 features, prompt variants, probes on CLIP's labels. |
| 6 | `python scripts/06_eda.py`, then `notebooks/eda_results.ipynb` | Figures and tables split by camera type, year trends (impossible dates removed), bootstrap CIs, gold-vs-teacher check, phone exclusions. The notebook reads the CSVs: *Run All* after step 6. |
| 7 | `python scripts/07_predict.py photo.jpg` | Type, mm estimate, 80% range, confidence, focal ranges and the "type-only" guess for comparison. |
| 8 | `python scripts/08_validate_f35.py` (optional, not run) | With your own `FLICKR_API_KEY`, fetch camera-written 35mm focal lengths + lens model for ~2K photos and report the conversion error. |
| 16, 14 | `python scripts/16_collect_facts.py`, `report_charts.py`, `14_build_report.py` | Builds the report PDF. Counts and scores are read from the result files. |
| 19 | `python scripts/19_build_summary.py` | Builds the two-page summary PDF from the same result files. |
| 5, 13, 21 | `05_train.py ... --open-licenses`, `13_calibrate_focal.py --name focal_dino_open`, `21_compare_open_model.py` | Trains the same focal model on openly licensed photos only, so it can be published, and compares it with the main model on the same test photos with paired person-bootstrap intervals (`reports/open_model_comparison.json`). |
| demo | `python demo/app.py` | Web demo of the open model on this computer (see Demo). |
| 22 | `python scripts/22_publish_hf.py --check 500 --upload` | Publishes the open model (weights, model card, photo credits and an 8-bit copy for browsers) and the online demo on Hugging Face; `--check` first compares the 8-bit copy with the full model on 500 test photos. Log in first with `hf auth login`. |

Commands behind the current models:

```powershell
python scripts/01_prepare_metadata.py
python scripts/02_download_images.py   (133,213 photos, downloaded in stages)
python scripts/03_pseudo_label.py
python scripts/04_label_tool.py   (by hand, 1,409 labels)
python scripts/04_label_tool.py --relabel 100   (by hand, blind second pass)
python scripts/20_label_agreement.py
python scripts/11_train_teacher.py
python scripts/15_find_linked_accounts.py   (then re-run steps 1 and 11)
python scripts/05_train.py --task type --soft-labels --epochs 6 --gentle
python scripts/05_train.py --task focal --head dist --arch vit_base_patch14_dinov2.lvd142m --img-size 224 --batch-size 48 --lr 1e-4 --epochs 6 --llrd 0.75 --clip 1.0 --gentle --no-test --name focal_dino224
python scripts/05_train.py --task focal --head dist --arch vit_base_patch14_dinov2.lvd142m --img-size 392 --batch-size 16 --lr 3e-5 --epochs 3 --llrd 0.75 --clip 1.0 --gentle --no-test --init-from focal_dino224 --name focal_dino
python scripts/13_calibrate_focal.py --name focal_dino   (and again with --name focal_dino224)
python scripts/17_check_overfitting.py --name focal_dino
python scripts/12_focal_benchmark.py
python scripts/18_compare_steps.py
python scripts/09_compare_methods.py
python scripts/06_eda.py
python scripts/16_collect_facts.py
python scripts/report_charts.py
python scripts/14_build_report.py
python scripts/19_build_summary.py
python scripts/05_train.py --task focal --head dist --arch vit_base_patch14_dinov2.lvd142m --img-size 224 --batch-size 48 --lr 1e-4 --epochs 6 --llrd 0.75 --clip 1.0 --gentle --no-test --open-licenses --name focal_dino224_open   (open model: openly licensed photos only)
python scripts/05_train.py --task focal --head dist --arch vit_base_patch14_dinov2.lvd142m --img-size 392 --batch-size 16 --lr 3e-5 --epochs 3 --llrd 0.75 --clip 1.0 --gentle --no-test --open-licenses --init-from focal_dino224_open --name focal_dino_open
python scripts/13_calibrate_focal.py --name focal_dino_open
python scripts/21_compare_open_model.py
python demo/app.py
python scripts/22_publish_hf.py --check 500 --upload   (after: hf auth login)
```

## Labeling rules (CLIP prompts and my gold labels follow the same rules)

Label by **subject and intent**. Ignore framing, crop, background blur and how wide the view looks. The question is whether type and focal length are related, so the labels must not be defined by what a lens does.

- **portrait**: people are the reason the photo was taken; any scenery is incidental (selfies and groups included)
- **landscape**: the place is the subject (nature, sea, countryside, skylines); people absent or incidental
- **mix**: people *and* place are both deliberately the subject (hiker on a summit, someone at a landmark)
- **other**: animals, food, plants, objects, buildings, interiors, vehicles, events, documents, …

**Building the gold set.** Aim for about **150 per class**. Use the default stratified queue so rare "mix" images get enough labels. Also label a few hundred with `--mode random`: only that queue gives an unbiased overall accuracy, and it catches portraits and mixes that CLIP filed under "other". The app hides camera, focal length and (unless `--show-guess`) CLIP's guess, so the labels stay independent of optics and of CLIP.

## Key design decisions

- **35mm-equivalent focal length** = EXIF focal × crop factor. Smartphones go to a phone table first. For other cameras the first source that knows it wins: a corrections list (`camera_corrections.csv`), the [lensfun](https://github.com/lensfun/lensfun) camera DB (exact, then fuzzy), the [openMVG sensor DB](https://github.com/openMVG/CameraSensorSizeDatabase) (compacts), and pattern overrides (`camera_overrides.csv`). Result: **285,649 photos (92.6% of those with a focal length)**. Checked on 69 files that still contain a camera-written value: 80% agree within 10% (interchangeable-lens 91%, phones 63%). Step 8 would measure this properly.
- **Phones.** The main camera's physical focal length is the model's most common value, mapped to its known equivalent for Apple models; **every other brand's main camera is assumed to be 26mm**. iPhone telephoto modules use Apple's published equivalents (52, 56, 65, 77, 120mm); iPhone ultra-wides resolve to 13mm. Selfie cameras and non-Apple tele/ultra-wide modules are **counted but not guessed**.
- **Content-only CLIP prompts.** Prompts like "headshot", "blurred background", "wide view" would leak lens signatures into the labels.
- **My hand labels drive the type labels.** Priority: my hand labels > vision-model labels (if run) > teacher > CLIP. Against 505 held-out hand labels CLIP was right 59% of the time (population-weighted), 52% on wide-angle and 73% on telephoto photos, and found only 46% of landscapes and 19% of mixes. The teacher, trained on the other 904 labels, gets 86.2%. The type model is scored only on the held-out labels, which neither has seen.
- **Split by camera type everywhere.** Interchangeable-lens cameras are the headline for "what do photographers choose". FlickrExif samples evenly per month, so a pooled answer would mostly reflect that sampling; none is reported.
- **Photographer bootstrap CIs.** People are resampled, not photos. Model comparisons use a paired bootstrap on the same photos.
- **Honest type-only baseline**: uses the type model's *predicted* type.
- **Stereotype check**: wide-angle portraits and telephoto landscapes are scored separately, to catch a model that guesses from the subject.
- **No cropping for the focal model.** Images are letterboxed, and 22,253 photos that are squarer than, or shaped differently from, their camera's native frame are excluded.
- **Person-level splits** keep the same person out of both train and test; 58 linked accounts (13 people) are tied together.
- **Choose on validation, report on test.** Methods and settings were chosen on validation photos (or on the teacher's share of the hand labels). The test photos were nevertheless scored for each model version, so slight optimism is possible.

## Limitations

- **No lens model** in FlickrExif, so primes can't be separated from zooms. Read ranges and distributions, not single peaks.
- **Crops that keep the native shape, and digital zoom, go undetected**, and non-Apple phones' 26mm is an assumption: all of this adds label noise.
- **Hand labels are one person's.** Labeling 100 again blind a week later gave the same type 90% of the time (kappa 0.87), most changes involving mix; nobody else labeled them, and all came from the type-balanced queue, so population-weighted scores rely on reweighting.
- **Capture years come from camera clocks.** Photos dated before their camera existed are dropped from the year charts; other wrong dates cannot be detected. Read trends from about 2004.
- **Population**: safe-for-work, Creative Commons Flickr photos lean towards enthusiasts; this is not "all photography".
- **Pixels only reveal the 35mm-equivalent field of view**, never physical mm or sensor size. Phone photos mostly share one assumed label (26mm), which flatters phone scores.
- **Some groups got worse at 392 px** (report, sections 5.3 and C.4). Right range, test / validation: short telephoto -5.1 [-6.9 to -3.2] / -3.8 [-5.9 to -1.8]; portraits under 35 mm -5.5 [-8.8 to -2.6] / -4.6 [-7.3 to -1.8]; wide -2.1 [-3.6 to -0.7] / -2.5 [-3.8 to -1.3]. Portraits at 70-134 mm fell clearly only on the test photos (-7.0 [-9.8 to -4.3] / -2.5 [-5.9 to +1.2]). Overall the score improved.
- **Super-telephoto** photos are still guessed too short (-20%); telephoto bias is now small (-1%). **"Mix"** is the hardest type (65% found).

## Licenses & attribution

- **Code and my hand labels:** MIT, see `LICENSE`.
- **FlickrExif metadata:** CC BY 4.0. Cite Ramos et al., ICCV 2025. Not included; see Setup.
- **Photos:** not included (the photos in `demo/` are not from the dataset). Each keeps its own Creative Commons license (recorded in `data/processed/downloads.csv` when you download them). Some are non-commercial or no-derivatives, so neither the photos nor the main model's weights are published here.
- **Shareable model:** its weights are on [Hugging Face](https://huggingface.co/saschabk/flickr-focal-length) under CC BY-SA 4.0. It learned only from CC BY, CC BY-SA and public-domain photos, and `credits.csv` there lists every one with its photographer and license.
- **lensfun** database: CC BY-SA 3.0. **openMVG** sensor database: see its repository. Neither is included.
- **Left out for privacy:** `data/reference/linked_accounts.csv`, which records which Flickr accounts belong to the same person. Step 15 rebuilds it locally.
