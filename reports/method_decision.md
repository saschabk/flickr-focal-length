# Method decision

## Full methods review (2026-12-02): current state of everything

Everything above the line "History" is current and computed on corrected labels and splits. **The history below is kept as a log: its numbers were measured on the older labels, splits and crop filter, so they are not comparable with this section, and some of its interpretations turned out to be too strong (marked).**

### What was wrong and is fixed

- Nikon Coolpix compacts treated as phones (3,633 photos, false 26mm); other crop factors. 6,341 of 356,459 values changed.
- The same person under several accounts could be in train and test (740 test photos affected; Phase B error 9.3% on them against 15.2% elsewhere).
- The crop filter accepted square, 5:4 and 4:3-from-3:2 crops; 22,253 photos are now dropped.
- Raw and population-weighted accuracies were mixed; confidence intervals were attached to the wrong one.
- `07_predict.py` ignored EXIF rotation; its "confident" cut-off could not be reached. Year charts contained impossible dates.

### Focal length (10,294 clean test photos, 1,421 photographers)

| Model | Typical error [95% CI] | ±10% | ±25% | Off by ≥2× | Right range |
|---|---|---|---|---|---|
| Always the training median | 61.5% [61.5–61.5] | 7% | 27% | 28.3% | 30% |
| Type only (median of the predicted type) | 61.3% [55.2–68.9] | 11% | 21% | 29.4% | 30% |
| Original: ConvNeXt-T 224, one number | 23.1% [21.9–24.4] | 28% | 57% | 10.5% | 58% |
| Phase A: ConvNeXt-T 224, range output | 20.6% [19.1–21.9] | 34% | 60% | 10.5% | 61% |
| Phase A: ConvNeXt-S 384, range output | 18.9% [17.4–20.0] | 36% | 63% | 9.0% | 63% |
| Phase B: same, 3.5x more photos | 14.8% [13.6–16.0] | 42% | 68% | 6.5% | 68% |
| Phase C, first step: DINOv2 ViT-B 224 px | 12.8% [11.9–13.8] | 45% | 72% | 5.0% | 72% |
| **Phase C: DINOv2 ViT-B 392, corrected labels (current)** | 12.2% [11.2–13.1] | 46% | 73% | 4.5% | 73% |

- Phase C minus Phase B on the same photos: -2.6 points typical error (95% CI -3.2 to -2.0), +5.3 points right range. Older models were *trained* on uncorrected labels, so this is not a pure architecture comparison; the validation table is. Phase C minus its own 224 px first step: -0.62 points (-1.10 to -0.28), +1.3 points right range.
- Calibrated 80% range holds 81% of true values (uncalibrated 71%); confident half 6.4%, unsure half 22.3% typical error.
- Type-only right range 35% against 34% for always "wide": +1.1 [-1.1 to +3.3] points, so possibly no gain (interchangeable-lens only: +1.2 [-1.0 to +3.3]).

### Every group, 224 px step against the final 392 px model (retested 2026-12-03)

**Not every group improved over the 224 px step.** All 18 groups the benchmark reports were compared, on the test photos and again on the validation photos (other people), so none was picked for its number. In both sets (95% intervals in brackets) the share given the right range **rose** for standard, telephoto and super-telephoto photos and **fell** for short telephoto (test 70.3% to 65.2%, -5.1 points [-6.9 to -3.2]; validation -3.8 [-5.9 to -1.8]), for portraits under 35 mm (test 72.5% to 67.0%, -5.5 points [-8.8 to -2.6]; validation -4.6 [-7.3 to -1.8]) and slightly for wide photos (test 79.0% to 76.9%, -2.1 points [-3.6 to -0.7]; validation -2.5 [-3.8 to -1.3]). Portraits at 70-134 mm fell on test photos but not clearly on validation photos (test 73.9% to 66.9%, -7.0 points [-9.8 to -4.3]; validation -2.5 [-5.9 to +1.2]).

The drops are mostly about range borders, not about much larger misses: typical error for short telephoto changed by +1.3 points [0.0 to +2.6] on test photos and +0.3 [-1.3 to +1.8] on validation photos. The final model names 'standard' for 34% of test photos, when 30% are standard (the 224 px model: 30%). Wide photos called 'standard' went from 14.8% to 18.6%; short-telephoto photos moved about equally to 'standard' (19.0% to 21.5%) and 'telephoto' (8.7% to 11.4%).

| Group | Photos (test / val) | Right range, test | Change, test [95% CI] | Change, val | Typical error change, test | Typical error change, val |
|---|---|---|---|---|---|---|
| All photos | 10,294 / 10,748 | 71.8% → 73.1% | +1.3 [+0.5 to +2.1] | +1.9 [+1.0 to +2.8] | -0.62 [-1.10 to -0.24] | -0.83 [-1.27 to -0.38] |
| ultra-wide | 300 / 352 | 62.3% → 62.7% | +0.3 [-1.7 to +2.8] | -2.0 [-5.7 to +1.6] | -0.87 [-4.16 to +1.93] | +0.98 [-1.16 to +3.16] |
| wide | 3,459 / 3,444 | 79.0% → 76.9% | -2.1 [-3.6 to -0.7] | -2.5 [-3.8 to -1.3] | +0.02 [-0.26 to +0.39] | +0.08 [-0.21 to +0.37] |
| standard | 3,069 / 3,339 | 70.2% → 77.8% | +7.6 [+6.3 to +8.9] | +8.2 [+6.7 to +9.8] | -2.05 [-2.95 to -1.04] | -1.55 [-2.34 to -0.80] |
| short tele | 2,009 / 2,004 | 70.3% → 65.2% | -5.1 [-6.9 to -3.2] | -3.8 [-5.9 to -1.8] | +1.26 [-0.01 to +2.59] | +0.25 [-1.27 to +1.82] |
| telephoto | 924 / 989 | 60.6% → 65.5% | +4.9 [+2.1 to +7.9] | +5.8 [+2.8 to +8.7] | -1.74 [-4.13 to +0.49] | -1.80 [-5.49 to +0.95] |
| super-tele | 533 / 620 | 64.0% → 69.6% | +5.6 [+2.5 to +9.2] | +7.3 [+3.4 to +10.5] | -5.29 [-8.71 to -2.14] | -7.91 [-17.07 to -1.44] |
| portrait | 3,461 / 3,151 | 70.7% → 70.8% | +0.1 [-1.3 to +1.6] | +2.3 [+0.4 to +4.0] | -0.15 [-0.92 to +0.70] | -0.57 [-1.54 to +0.27] |
| landscape | 2,338 / 3,005 | 73.9% → 74.9% | +0.9 [-0.5 to +2.4] | +2.2 [+0.8 to +3.6] | -0.65 [-1.57 to -0.02] | -0.95 [-1.68 to -0.45] |
| mix | 1,058 / 1,082 | 75.9% → 79.2% | +3.3 [+0.9 to +5.7] | +1.4 [-1.2 to +3.9] | -0.85 [-1.72 to +0.15] | -0.48 [-1.03 to +0.58] |
| other | 3,437 / 3,510 | 70.1% → 72.2% | +2.2 [+0.8 to +3.5] | +1.5 [+0.1 to +2.9] | -0.45 [-1.39 to +0.59] | -0.35 [-1.52 to +0.77] |
| ilc | 5,491 / 5,335 | 69.9% → 71.2% | +1.3 [+0.3 to +2.3] | +1.6 [+0.3 to +2.8] | -0.93 [-1.72 to -0.26] | -0.44 [-1.33 to +0.25] |
| compact | 3,341 / 3,902 | 68.0% → 69.4% | +1.4 [-0.1 to +3.0] | +2.7 [+1.0 to +4.6] | -0.06 [-0.76 to +0.60] | -0.72 [-1.23 to +0.02] |
| phone | 1,462 / 1,511 | 87.3% → 88.5% | +1.2 [+0.1 to +2.3] | +1.1 [-0.3 to +2.5] | -0.01 [-0.35 to +0.30] | -0.41 [-0.83 to -0.02] |
| portrait, under 35 mm | 1,090 / 851 | 72.5% → 67.0% | -5.5 [-8.8 to -2.6] | -4.6 [-7.3 to -1.8] | +0.70 [-0.42 to +1.51] | +0.11 [-0.68 to +0.94] |
| portrait, 70-134 mm | 829 / 706 | 73.9% → 66.9% | -7.0 [-9.8 to -4.3] | -2.5 [-5.9 to +1.2] | +1.82 [+0.04 to +4.16] | -0.17 [-2.93 to +3.15] |
| landscape, 135 mm+ | 186 / 286 | 54.3% → 56.5% | +2.2 [-4.2 to +8.8] | +9.8 [+4.7 to +14.6] | -0.89 [-6.49 to +4.16] | -7.49 [-14.43 to -1.78] |
| landscape, under 35 mm | 1,011 / 1,324 | 79.8% → 80.0% | +0.2 [-1.5 to +1.9] | -0.2 [-1.9 to +1.5] | -0.48 [-1.12 to +0.17] | -0.02 [-0.57 to +0.43] |
| not landscape, 135 mm+ | 1,271 / 1,323 | 62.9% → 68.5% | +5.6 [+3.2 to +8.0] | +5.6 [+2.9 to +8.1] | -3.12 [-5.36 to -0.96] | -3.39 [-6.55 to +0.23] |

Changes are in percentage points (right range: higher is better; typical error: lower is better). Intervals are 95%, paired, by person (10,000 draws), and not corrected for the number of groups; the corrected ones are in `reports/focal_step_comparison.json`. The "All photos" error interval differs slightly from the one above because it comes from its own set of random draws.

Guessing from the subject: scoring wide portraits against longer ones mixes the subject with the lens. A fairer test holds the lens fixed. Among photos under 35 mm, the share of portraits given the right range differs from other subjects' by -12 points on test photos [95% CI -19 to -6] and -5 [-10 to 0] on validation photos. Among photos at 135 mm or longer, landscapes differ by -12 [-21 to -3] and -2 [-11 to +5]. Portraits at 70-134 mm (+3 and +3) and landscapes under 35 mm (+6 and +1) do not score worse than other subjects. So some guessing from the subject probably remains for wide portraits and telephoto landscapes, but the two sets disagree on how much.

Corrections to the first 392 px write-up: the telephoto typical error is not shown to have improved; the drop for portraits at 70-134 mm is not confirmed on validation photos; and "still partly assumes landscapes are wide" rested on 186 test photos and is now stated as uncertain.

### What was tested to improve it (validation photos, n=10,748)

| Method | Typical error | Right range | Verdict |
|---|---|---|---|
| Frozen CLIP + DINOv2 features, linear | 21.4% | 56.0% | Baseline |
| Frozen CLIP + DINOv2 features, small network | 17.2% | 63.8% | Beaten by fine-tuning |
| Pilot: fine-tuned ConvNeXt-Tiny, 224 px, 30,000 photos | 20.0% | 59.4% | Starting point |
| Pilot: fine-tuned DINOv2 ViT-B, 224 px, 30,000 photos | 14.2% | 66.0% | Chosen for full training |
|   same, different random seed | 14.6% | 66.0% | Shows luck: 0.4 points |
|   same, no long-lens weighting | 14.3% | 66.5% | Within luck; weighting kept |
|   same, wider target (0.25) | 14.9% | 65.2% | Worse |
|   same, drop-path 0.2 | 15.5% | 64.8% | Worse |
|   same, moving average of weights | 14.0% | 67.0% | Within luck; not used |
|   same, half learning rate | 14.0% | 66.1% | Within luck; not used |
| Phase B (ConvNeXt-S 384 px, 93,213 photos), mirror averaging | 15.2% | 65.5% | Replaced |
| Full: DINOv2 ViT-B 224 px, 86,396 photos, 6 rounds | 13.0% | 67.8% | Start of the 392 px run |
|   same, mirror averaging | 12.8% | 68.6% | Replaced by 392 px |
| DINOv2 ViT-B 392 px, continued for 3 rounds (round 2 kept) | 12.2% | 69.6% | Final network |
|   same, mirror averaging | 12.0% | 70.2% | Final model |
|   same, plus small network on frozen features (20%) | 11.7% | 70.7% | Option only; not in the predict tool |

In this table 'right range' means the named range with the most probability (as the training script reports it), so it differs slightly from the test tables, which use the range that contains the mm estimate.

The final model uses 392 px images. It was trained in two steps: 6 rounds at 224 px (round 5 kept), then 3 more rounds at 392 px starting from those weights (round 2 kept). On the validation photos, with mirror averaging, the 392 px model's typical error is -0.83 points against the 224 px one (95% CI -1.26 to -0.38) and it names the right range +1.6 points more often (+0.9 to +2.5). The rule, set before the results were seen, was to adopt it only if that whole interval was below zero. On the clean test photos the difference is -0.62 points (-1.10 to -0.28). Larger images and extra rounds came together, so their shares are not separated: the kept weights had 5 rounds at 224 px plus 2 at 392 px. A 392 px photo has three times the patches of a 224 px one, and the 392 px rounds took about 44 minutes each against 13 at 224 px.

### Image type (505 held-out hand labels, 156 photographers)

| Method | Raw [95% CI] | Population-weighted [95% CI] | Weighted macro-F1 |
|---|---|---|---|
| CLIP zero-shot | 67.3% [63–71%] | 59.3% [54–66%] | 0.54 |
| Teacher | 86.7% [83–90%] | 86.2% [82–90%] | 0.84 |
| **Type model (ConvNeXt-Tiny)** | **87.3% [83–91%]** | **84.8% [80–89%]** | **0.83** |

Type model minus teacher (paired): -1.5 points weighted (95% CI -4.4 to +0.8).

Students compared by how often they agree with the teacher on 13,080 validation photos, which the teacher never learned from. (The 904 hand labels first set aside for choosing were not used: the teacher learned from them, so a student copying it scores too high there: teacher 98.7% on them against 88.4% cross-validated.)

| Student | Trained on | Agrees with teacher [95% CI] | Macro-F1 | Verdict |
|---|---|---|---|---|
| ConvNeXt-Tiny | Teacher's best guess | 89.9% [89–91%] | 0.871 | Not chosen |
| ConvNeXt-Tiny | Teacher's probabilities (soft labels) | 91.6% [91–92%] | 0.891 | Chosen |
| DINOv2 ViT-B | Teacher's best guess | 91.2% [90–92%] | 0.888 | Not chosen |

The soft-label ConvNeXt-Tiny agrees with the teacher most often (91.6%; DINOv2 91.2%, hard-label ConvNeXt 89.9%; the gap to the hard-label ConvNeXt is 1.7 points, 95% CI 1.3 to 2.2). The lead over DINOv2 is only 0.4 points and was not tested. Mirror averaging did not help. Agreement with the teacher is a proxy: on the 505 held-out hand labels the new model scores 84.8% weighted against 84.4% for the previous one (difference +0.3 points, 95% CI -3.2 to +4.1), so no improvement in accuracy on my labels can be claimed.

Accuracy by lens on the held-out hand labels (201 photos under 35 mm, 62 at 135 mm or longer; population-weighted). CLIP: 51% under 35 mm, 75% at 135 mm or longer, gap +24 [+4 to +40]. Teacher: 86% under 35 mm, 89% at 135 mm or longer, gap +3 [-6 to +11]. Type model: 84% under 35 mm, 91% at 135 mm or longer, gap +7 [-2 to +17]. Only CLIP's gap clearly differs from zero.

---

# History (older labels, splits and crop filter: see the note at the top)

## Focal model, Phase B (2026-12-01): superseded

Same model as Phase A (range output, ConvNeXt-S 384, calibrated) trained on **93,213** photos instead of 26,830 (133,213 downloaded in total). Scored on the same 3,271 test photos as every earlier model:

| Model | Median error | ±10% | ±25% | Off by ≥2× | Range accuracy |
|---|---|---|---|---|---|
| Original (ConvNeXt-T 224, one number) | 22.9% [21.5-24.5] | 29% | 58% | 10.7% | 58% |
| Phase A (range model, S 384, 27K photos) | 18.1% [16.0-19.9] | 38% | 64% | 8.7% | 63% |
| **Phase B (same, 93K photos)** | **15.3% [13.9-16.3]** | **41%** | **69%** | **6.3%** | **67%** |

- On its full, larger test set (11,523 photos) Phase B gives the same picture: 15.5% median error, 40% within ±10%, 67% within ±25%.
- **More data mainly fixed long lenses:** telephoto error 47% -> 35% and super-tele 56% -> 38%. The bias toward guessing too short shrank from −27% / −35% to −17% / −22%.
- By camera: interchangeable-lens 24.0% -> 20.1%, compacts 17.2% -> 14.0%, phones 4.2% -> 3.6%.
- Calibrated 80% ranges hold 82% of true values and are tighter (×1.98 vs ×2.28). Confident half of photos: 7.8% median error; unsure half: 25.4%.
- Stereotype check (full test set): wide-angle portraits are predicted as well as 70–134mm portraits (66% vs 66%). Telephoto landscapes are still harder (44% vs 75% for wide landscapes, n=254), though much less wrong than before (median error 0.45 stops vs 0.67).
- The EDA results are stable on 3.5× more data: interchangeable-lens portraits have a median of 64mm (37–105), landscapes 41mm (28–80), mix 39mm, other 89mm.

## Focal model, Phase A (2026-12-01)

Same 3,271 test photos, EXIF ground truth. Full tables: `reports/focal_benchmark.md`.

| Model | Median error | ±10% | ±25% | Off by ≥2× | Range accuracy |
|---|---|---|---|---|---|
| Constant (training median) | 64% | 7% | 28% | 25% | 31% |
| Previous: ConvNeXt-T 224, one number | 22.9% [21.5-24.5] | 29% | 58% | 10.7% | 58% |
| Range model, ConvNeXt-T 224 | 20.9% [19.0-22.8] | 33% | 60% | 11.2% | 60% |
| **Range model, ConvNeXt-S 384 (current)** | **18.1% [16.0-19.9]** | **38%** | **64%** | **8.7%** | **63%** |

- *(Too strong: method, network size and resolution changed together, so their shares were not separated.)* About half the gain comes from predicting a distribution (fine log bins, soft targets, long lenses up-weighted), the other half from resolution and model size (384 px, ConvNeXt-Small).
- Every focal range improved: wide 12.3 -> 7.9%, standard 25 -> 20%, short tele 35 -> 27%, telephoto 51 -> 47%, super-tele 71 -> 56%. Phones 8.4 -> 4.2%, interchangeable-lens cameras 27.4 -> 24.0%.
- **Calibrated 80% intervals** (temperature 2.5 fitted on validation photos) hold the truth 82% of the time on test; typical width ×2.28.
- **Confidence is informative.** On the half of photos where the model is surest, the median error is **9.3%**; on the other half it's 28.8%.
- **Long-lens bias is reduced but not gone** (telephoto −32% -> −27%, super-tele −41% -> −35%). When a long-lens photo gives few clues, guessing toward common focal lengths is the statistically best bet.
- GeoCalib benchmark: pending installation (`scripts/12_focal_benchmark.py --run-geocalib`).

## Hand labels + teacher (2026-12-01): superseded by the review's teacher and type model

1,409 hand labels; a teacher trained on 70% of them (911 images); scores on the held-out 30% (498 images, 156 photographers).

| Method (held-out hand labels) | Accuracy | Population-weighted | Macro-F1 | Mix P / R |
|---|---|---|---|---|
| CLIP zero-shot (previous labels) | 0.68 | 0.60 | 0.63 | 0.47 / 0.45 |
| Teacher (logistic regression on CLIP + DINOv2 features, my labels) | 0.86 | 0.84 | 0.83 | 0.68 / 0.64 |
| **Type CNN trained on teacher labels (current)** | **0.86 [0.82-0.89]** | **0.84** | **0.84** | **0.71 / 0.72** |

- Type-model accuracy no longer collapses on wide shots: 0.83-0.96 across focal ranges with n >= 45, where CLIP had 0.62-0.80.
- Focal mixes for hand-labeled vs teacher-labeled ILC portraits and landscapes agree within ~4 points per range, so the teacher labels show no large distortion. *(The check is too small to exclude modest ones.)*
- The focal model is unchanged (it doesn't use type labels). The type-only baseline is still barely above majority (35% vs 34%). The telephoto-landscape weakness persists (37% vs 72% for wide landscapes, n=63).

## Full run (2026-11-30): 38,306 images, 3,271 focal test photos from 854 photographers

**Focal length (EXIF ground truth)**

| Method | Accuracy | Macro-F1 | Within one range | Median error (stops) |
|---|---|---|---|---|
| Always the most common range | 0.34 | 0.08 | 0.68 | - |
| Type-only prior (predicted type → its usual range) | 0.36 | 0.14 | 0.74 | - |
| Linear probe, CLIP + DINOv2 (best frozen features) | 0.52 [0.49-0.54] | 0.47 | 0.92 | 0.37 |
| **Fine-tuned ConvNeXt-Tiny** | **0.59 [0.57-0.61]** | **0.55** | **0.95** | **0.30** |

- The pilot's prediction held. With 6× more data the fine-tuned CNN gained 10 points while the frozen probe gained 4, and the CNN now wins with non-overlapping CIs. Its mm estimate is within ±25% for 58% of photos and within ±50% for 82%.
- By camera: phones 81% (mostly one focal length), interchangeable-lens 56%, compacts 53%. By type: portraits 54%, landscapes 62%, mix 62%, other 60%.
- **Image type alone predicts almost nothing** (36% vs 34% for always guessing the most common range). The pixels add about 23 points.
- **Stereotype check.** Wide-angle portraits are predicted *better* than 70–134mm portraits (61% vs 56%), so no collapse there. **Telephoto landscapes are clearly harder** (38% vs 71% for wide landscapes, n=42). Telephoto is the hardest range overall (48% recall), but the extra drop suggests the model partly assumes "landscape → wide". Treat its guesses on long-lens landscapes with caution.

**Image type (185 review labels; CIs are wide at this size)**

| Method | Accuracy | Macro-F1 |
|---|---|---|
| CLIP zero-shot (pseudo-labels) | 0.69 | 0.67 |
| Linear probe on pseudo-labels, DINOv2 | 0.75 | 0.70 |
| **Fine-tuned ConvNeXt-Tiny** | **0.75** | **0.72** |

- The student still beats its CLIP teacher (+6 points) but did **not** improve from 4.6K to 29K training images (0.77 → 0.75, within noise). **Label quality, not model or data size, is now the limit.** Next lever: my gold labels, or a VLM labeler.
- It still over-calls portraits (precision 0.60, recall 0.86).

**Decision confirmed:** keep the fine-tuned CNNs. Next improvements, in order: (1) gold labels to measure and correct type labels; (2) a better teacher (VLM) for type; (3) GeoCalib / ordinal loss / ensembling for focal length.

---

## Pilot test (5,750 images)

Pilot: 5,750 downloaded images (first slice of the seeded 40K sample), photographer-level splits.
Raw tables: `reports/method_comparison.md` (regenerate with `scripts/09_compare_methods.py`).

## Focal length (507 test photos, 291 photographers, EXIF ground truth)

| Method | Accuracy | Macro-F1 | Within one range | Median error (stops) |
|---|---|---|---|---|
| Always the most common range | 0.36 | 0.09 | 0.69 | - |
| Type-only prior (predicted type → its usual range) | 0.37 | 0.14 | 0.75 | - |
| Linear probe, CLIP ViT-L/14 features | 0.47 | 0.42 | 0.85 | 0.43 |
| Linear probe, DINOv2 ViT-B/14 features | 0.44 | 0.38 | 0.87 | 0.42 |
| Linear probe, CLIP + DINOv2 | 0.48 | 0.40 | 0.89 | 0.39 |
| **Fine-tuned ConvNeXt-Tiny (current)** | **0.49** | 0.40 | **0.90** | **0.39** |

- Fine-tuning and the best frozen-feature probe are **statistically tied at 4K training images** (overlapping 95% CIs).
- The probe's learning curve is flat (macro-F1 0.40 / 0.38 / 0.42 at 1K / 2K / 4K images). The CNN overfits by epoch 5, so it is limited by data, and the full 40K sample should help it more.
- **Image type alone barely predicts focal range** (37% vs 36% for always guessing the most common range); the pixels add about 12 points.
- Stereotype check: wide-angle portraits are predicted about as well as 70–134mm portraits (51% vs 55%). Telephoto landscapes look worse (14%), but n=7 is too small to conclude anything. Re-check at full scale.

## Image type (185 blind review labels by Claude, a stand-in for my gold labels)

| Method | Accuracy | Macro-F1 |
|---|---|---|
| CLIP zero-shot, content-only prompts (pseudo-labels) | 0.69 | 0.67 |
| CLIP zero-shot, original framing prompts | 0.69 | 0.65 |
| Linear probe on pseudo-labels, CLIP / DINOv2 | 0.70 / 0.72 | 0.68 / 0.68 |
| **Fine-tuned ConvNeXt-Tiny on pseudo-labels (current)** | **0.77** | **0.73** |

- The fine-tuned student beats its CLIP teacher by about 8 points *(against 185 labels written by Claude, not mine)*: training on 4.6K noisy labels averages out much of the noise.
- Content-only prompts over-call **portrait** (precision 0.48): people at events, sports and work get labeled portrait. Framing prompts had the opposite problem (portrait recall 0.40, landscape recall 0.38).
- Three prompt revisions were tried. None improved macro-F1 beyond noise (0.65–0.68), so prompts are unchanged. The remaining error is a definitional boundary (people at events: portrait or other?) that **my gold labels** should settle.
- CLIP-vs-reference agreement varies little across focal ranges with n ≥ 20 (0.65–0.72), so no strong optics leakage is visible.

## Decision

Keep the pipeline: **CLIP pseudo-labels → fine-tuned ConvNeXt for type; EXIF labels → fine-tuned ConvNeXt for focal length.** It is the best type method tested and ties for best on focal length, with the most room to grow at 40K images. The CLIP + DINOv2 probe stays in `09_compare_methods.py` as a standing baseline for the full run.

## Alternatives considered but not run here

| Alternative | Why not (yet) |
|---|---|
| **GeoCalib** (ECCV 2024, single-image calibration from geometry) | Install from GitHub was blocked by this session's permission settings. It's the most interesting untested option: it measures field of view from lines and perspective, so it cannot use the subject shortcut. Expected to be weak on scenes without straight lines (portraits with blurred backgrounds, nature). Worth testing as an extra input. |
| **VLM labeling** (e.g. Claude or a local Qwen2-VL) | The review labels here *are* VLM labels and disagree with CLIP on about 30% of images, so a VLM teacher would likely give better pseudo-labels. Costs API spend (or ~6–10 h locally on the RTX 3080) for 40K images. A good next step once my gold labels confirm the definitions. |
| Person-detector + scene rules | Rejected by design: "person box covers X% of the frame" is framing, which is exactly what the focal analysis must not bake into the type labels. |
| Ordinal loss (CORN/CORAL) for the ordered ranges | Small expected gain (within-one accuracy is already 0.90); easy to add later. |
| Ensemble (CNN + probe) | Likely +1–3 points; revisit after the full run. |
