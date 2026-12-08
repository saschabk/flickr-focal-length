# Method comparison

## Focal length (10,956 test photos, 1,424 photographers; EXIF ground truth)

Brackets: 95% CI, photographers resampled.

|                                                    |   median_error_pct | median_error_pct_ci   |   range_accuracy | range_accuracy_ci   |   within_one_range | note                                     |   validation_median_error_pct |
|:---------------------------------------------------|-------------------:|:----------------------|-----------------:|:--------------------|-------------------:|:-----------------------------------------|------------------------------:|
| Always the training median                         |               61.5 | [61.5, 61.5]          |            0.305 | [0.279, 0.329]      |              0.828 | always 'wide' gets 33.0% of ranges right |                         nan   |
| Frozen features, linear: CLIP ViT-L/14             |               25.9 | [23.7, 28.3]          |            0.555 | [0.536, 0.572]      |              0.928 | nan                                      |                          24.8 |
| Frozen features, MLP: CLIP ViT-L/14                |               19.8 | [18.2, 21.4]          |            0.61  | [0.592, 0.628]      |              0.965 | nan                                      |                          19.9 |
| Frozen features, linear: DINOv2 ViT-B/14           |               27.9 | [25.9, 29.6]          |            0.541 | [0.526, 0.557]      |              0.934 | nan                                      |                          26   |
| Frozen features, MLP: DINOv2 ViT-B/14              |               20.8 | [19.5, 22.2]          |            0.599 | [0.585, 0.617]      |              0.964 | nan                                      |                          20.7 |
| Frozen features, linear: CLIP + DINOv2             |               21.3 | [19.8, 23.1]          |            0.593 | [0.575, 0.611]      |              0.948 | nan                                      |                          21.4 |
| Frozen features, MLP: CLIP + DINOv2                |               17.2 | [15.6, 18.6]          |            0.645 | [0.629, 0.663]      |              0.976 | nan                                      |                          17.3 |
| Fine-tuned ConvNeXt-T 224, one number (27K photos) |               22.7 | [21.6, 24.1]          |            0.583 | [0.57, 0.597]       |              0.959 | nan                                      |                         nan   |
| Fine-tuned ConvNeXt-S 384, Phase B (93K photos)    |               14.3 | [13.0, 15.6]          |            0.679 | [0.664, 0.694]      |              0.977 | nan                                      |                         nan   |
| Fine-tuned DINOv2 ViT-B, Phase C (86K photos)      |               11.9 | [11.0, 12.9]          |            0.731 | [0.717, 0.746]      |              0.985 | nan                                      |                         nan   |

Learning curve of 'Frozen features, MLP: CLIP + DINOv2' (median error % by training photos): {'21,599': 19.8, '43,198': 17.8, '86,396': 17.2}

## Image type (my 505 held-out hand labels, 156 photographers)

Raw = on the labels as sampled (CLIP's guesses in equal parts); weighted = reweighted to the natural mix of CLIP's guesses. Brackets: 95% CI, photographers resampled.

|                                                         |   raw_accuracy | raw_accuracy_ci   |   weighted_accuracy | weighted_accuracy_ci   |   raw_macro_f1 |   weighted_macro_f1 |
|:--------------------------------------------------------|---------------:|:------------------|--------------------:|:-----------------------|---------------:|--------------------:|
| CLIP zero-shot, content-only prompts                    |          0.673 | [0.628, 0.713]    |               0.593 | [0.539, 0.662]         |          0.626 |               0.542 |
| CLIP zero-shot, framing prompts (original)              |          0.475 | [0.427, 0.538]    |               0.475 | [0.41, 0.557]          |          0.472 |               0.417 |
| Linear probe on CLIP's labels: CLIP ViT-L/14 features   |          0.671 | [0.628, 0.711]    |               0.593 | [0.537, 0.662]         |          0.624 |               0.546 |
| Linear probe on CLIP's labels: DINOv2 ViT-B/14 features |          0.693 | [0.65, 0.731]     |               0.649 | [0.594, 0.71]          |          0.648 |               0.613 |
| Teacher (trained on my hand labels)                   |          0.867 | [0.829, 0.897]    |               0.862 | [0.821, 0.901]         |          0.838 |               0.839 |
| Type model (05_train, trained on the teacher's labels)  |          0.873 | [0.828, 0.906]    |               0.848 | [0.796, 0.892]         |          0.843 |               0.826 |

Weighted precision / recall per class:

|                                                         | portrait     | landscape    | mix          | other        |
|:--------------------------------------------------------|:-------------|:-------------|:-------------|:-------------|
| CLIP zero-shot, content-only prompts                    | [0.65, 0.73] | [0.93, 0.46] | [0.47, 0.19] | [0.48, 0.78] |
| CLIP zero-shot, framing prompts (original)              | [0.79, 0.39] | [0.94, 0.26] | [0.4, 0.14]  | [0.37, 0.91] |
| Linear probe on CLIP's labels: CLIP ViT-L/14 features   | [0.64, 0.72] | [0.9, 0.46]  | [0.52, 0.21] | [0.48, 0.78] |
| Linear probe on CLIP's labels: DINOv2 ViT-B/14 features | [0.73, 0.77] | [0.93, 0.54] | [0.41, 0.34] | [0.55, 0.8]  |
| Teacher (trained on my hand labels)                   | [0.86, 0.91] | [0.92, 0.91] | [0.8, 0.61]  | [0.84, 0.89] |
| Type model (05_train, trained on the teacher's labels)  | [0.91, 0.92] | [0.88, 0.9]  | [0.71, 0.65] | [0.82, 0.82] |

Weighted agreement with my labels by focal range (does labeling depend on optics?):

|            |   n |   CLIP_content_prompts |   CLIP_framing_prompts |   teacher |
|:-----------|----:|-----------------------:|-----------------------:|----------:|
| ultra-wide |  21 |                   0.45 |                   0.35 |      0.95 |
| wide       | 180 |                   0.52 |                   0.46 |      0.85 |
| standard   | 147 |                   0.57 |                   0.43 |      0.85 |
| short tele |  87 |                   0.68 |                   0.49 |      0.85 |
| telephoto  |  45 |                   0.73 |                   0.5  |      0.96 |
| super-tele |  17 |                   0.79 |                   0.7  |      0.78 |
| unresolved |   8 |                   0.86 |                   0.86 |      0.96 |
