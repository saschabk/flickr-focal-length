# Focal-length benchmark

The same 10,956 test photos for every method (photographer-level split, EXIF 35mm-equivalent ground truth, likely-cropped photos left out). Median error is in percent of the true focal length; brackets = 95% CI (photographers resampled). 'Range accuracy' = the range containing the mm estimate is the true one.

## All 10,956 test photos (1,424 photographers)

|                                             |   median_error_pct | median_error_pct_ci   |   within_10pct |   within_25pct |   within_50pct |   off_by_2x_or_more |   range_accuracy |   range_within_one |
|:--------------------------------------------|-------------------:|:----------------------|---------------:|---------------:|---------------:|--------------------:|-----------------:|-------------------:|
| Constant: always the training median        |              61.54 | [61.5, 61.5]          |          0.07  |          0.273 |          0.514 |               0.28  |            0.305 |              0.828 |
| Type only: the median of the predicted type |              60.33 | [52.6, 68.0]          |          0.119 |          0.215 |          0.553 |               0.294 |            0.305 |              0.828 |
| Original: ConvNeXt-T 224, one number        |              22.69 | [21.6, 24.2]          |          0.286 |          0.579 |          0.825 |               0.103 |            0.583 |              0.959 |
| Phase A: range output, ConvNeXt-T 224       |              20.1  | [18.4, 21.5]          |          0.348 |          0.606 |          0.827 |               0.103 |            0.614 |              0.959 |
| Phase A: range output, ConvNeXt-S 384       |              18    | [16.5, 19.7]          |          0.368 |          0.636 |          0.851 |               0.088 |            0.631 |              0.969 |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |              14.27 | [13.0, 15.7]          |          0.424 |          0.687 |          0.88  |               0.064 |            0.679 |              0.977 |
| Phase C first step: DINOv2 ViT-B at 224 px  |              12.45 | [11.4, 13.6]          |          0.457 |          0.722 |          0.904 |               0.048 |            0.717 |              0.984 |
| Phase C: DINOv2 ViT-B, corrected labels     |              11.86 | [11.0, 12.9]          |          0.463 |          0.733 |          0.902 |               0.044 |            0.731 |              0.985 |

Range baselines: always 'wide' 33.0%; most common range of the predicted type 34.1%.

### Median error (%) by true focal range

|                                             |   ultra-wide |   wide |   standard |   short tele |   telephoto |   super-tele |
|:--------------------------------------------|-------------:|-------:|-----------:|-------------:|------------:|-------------:|
| Constant: always the training median        |        133.3 |   54.4 |       18.1 |        109.5 |       364   |        928.6 |
| Type only: the median of the predicted type |        137.2 |   58.7 |       22   |        102.8 |       300   |        823.8 |
| Original: ConvNeXt-T 224, one number        |         28.3 |   11.8 |       22.9 |         33.9 |        54.3 |         77.5 |
| Phase A: range output, ConvNeXt-T 224       |         26   |    8.5 |       21.9 |         28.6 |        52.2 |         71.8 |
| Phase A: range output, ConvNeXt-S 384       |         20.6 |    7.7 |       19.1 |         26.7 |        46.8 |         62.3 |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |         15.8 |    6.6 |       15   |         24.8 |        33.2 |         45.7 |
| Phase C first step: DINOv2 ViT-B at 224 px  |         12.6 |    6.1 |       13.3 |         19   |        27.4 |         37.9 |
| Phase C: DINOv2 ViT-B, corrected labels     |         13.7 |    6.2 |       11.7 |         20.3 |        25.3 |         32.8 |

### Bias by true range (%; negative = guesses too short / too wide)

|                                             |   ultra-wide |   wide |   standard |   short tele |   telephoto |   super-tele |
|:--------------------------------------------|-------------:|-------:|-----------:|-------------:|------------:|-------------:|
| Constant: always the training median        |        133.3 |   54.4 |        0   |        -52.3 |       -78.5 |        -90.3 |
| Type only: the median of the predicted type |        137.2 |   58.7 |       -0.8 |        -50.7 |       -75   |        -89.2 |
| Original: ConvNeXt-T 224, one number        |         28.3 |    6.5 |       -1.1 |        -13.6 |       -32.3 |        -43.3 |
| Phase A: range output, ConvNeXt-T 224       |         25.7 |    3.7 |       -0.4 |         -7.8 |       -30   |        -41.5 |
| Phase A: range output, ConvNeXt-S 384       |         20.4 |    3.2 |       -0.6 |         -9.3 |       -28.2 |        -37   |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |         14.2 |    2.7 |       -1.4 |         -6.8 |       -15.1 |        -26.5 |
| Phase C first step: DINOv2 ViT-B at 224 px  |         10.5 |    2.3 |       -0.4 |         -3.3 |       -11.2 |        -22.6 |
| Phase C: DINOv2 ViT-B, corrected labels     |         10.5 |    3.1 |        2.2 |         -2.1 |        -2.5 |        -19.2 |

### Median error (%) by camera type

|                                             |   ilc |   compact |   phone |
|:--------------------------------------------|------:|----------:|--------:|
| Constant: always the training median        |  75   |      41.9 |    61.5 |
| Type only: the median of the predicted type |  72.4 |      43.3 |    78.6 |
| Original: ConvNeXt-T 224, one number        |  28.2 |      22.7 |     8.7 |
| Phase A: range output, ConvNeXt-T 224       |  26.7 |      19   |     4.2 |
| Phase A: range output, ConvNeXt-S 384       |  24   |      17.1 |     4.1 |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |  19.9 |      13.3 |     3.6 |
| Phase C first step: DINOv2 ViT-B at 224 px  |  17.5 |      11.2 |     3.3 |
| Phase C: DINOv2 ViT-B, corrected labels     |  16.6 |      11.3 |     3.3 |

### Median error (%) by image type

|                                             |   portrait |   landscape |   mix |   other |
|:--------------------------------------------|-----------:|------------:|------:|--------:|
| Constant: always the training median        |       61.5 |        53.3 |  58.5 |    61.5 |
| Type only: the median of the predicted type |       70   |        37.3 |  37.9 |    79.9 |
| Original: ConvNeXt-T 224, one number        |       24.9 |        19.8 |  18.2 |    25.5 |
| Phase A: range output, ConvNeXt-T 224       |       22.7 |        16.2 |  15.1 |    22.6 |
| Phase A: range output, ConvNeXt-S 384       |       20   |        13.9 |  12.6 |    21.6 |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |       16.1 |        11.7 |   9.7 |    17.6 |
| Phase C first step: DINOv2 ViT-B at 224 px  |       13.9 |        10.3 |   9.3 |    14.5 |
| Phase C: DINOv2 ViT-B, corrected labels     |       13.8 |         9.8 |   8.4 |    14.3 |

### Range models: are the 80% intervals honest, and does confidence mean anything?

|                                            |   interval_80_coverage_raw |   interval_80_coverage |   interval_80_median_width_x |   median_error_pct_confident_half |   median_error_pct_unsure_half |
|:-------------------------------------------|---------------------------:|-----------------------:|-----------------------------:|----------------------------------:|-------------------------------:|
| Phase A: range output, ConvNeXt-T 224      |                      0.549 |                  0.804 |                         2.26 |                              10.7 |                           31.3 |
| Phase A: range output, ConvNeXt-S 384      |                      0.554 |                  0.807 |                         2.14 |                               9.6 |                           29.4 |
| Phase B: ConvNeXt-S 384, 3.5x more photos  |                      0.668 |                  0.804 |                         1.89 |                               7.4 |                           26.5 |
| Phase C first step: DINOv2 ViT-B at 224 px |                      0.716 |                  0.81  |                         1.74 |                               6.4 |                           24.4 |
| Phase C: DINOv2 ViT-B, corrected labels    |                      0.717 |                  0.816 |                         1.74 |                               6.3 |                           22.1 |

## Clean photos only (10,294): photographers without linked accounts

Use this set to compare models: the older ones were trained before linked accounts were found.

|                                             |   median_error_pct | median_error_pct_ci   |   within_10pct |   within_25pct |   within_50pct |   off_by_2x_or_more |   range_accuracy |   range_within_one |
|:--------------------------------------------|-------------------:|:----------------------|---------------:|---------------:|---------------:|--------------------:|-----------------:|-------------------:|
| Constant: always the training median        |              61.54 | [61.5, 61.5]          |          0.072 |          0.268 |          0.511 |               0.283 |            0.298 |              0.829 |
| Type only: the median of the predicted type |              61.29 | [55.2, 68.9]          |          0.114 |          0.21  |          0.547 |               0.294 |            0.298 |              0.829 |
| Original: ConvNeXt-T 224, one number        |              23.11 | [21.9, 24.4]          |          0.285 |          0.574 |          0.821 |               0.105 |            0.582 |              0.958 |
| Phase A: range output, ConvNeXt-T 224       |              20.65 | [19.1, 21.9]          |          0.342 |          0.598 |          0.823 |               0.105 |            0.613 |              0.958 |
| Phase A: range output, ConvNeXt-S 384       |              18.85 | [17.4, 20.0]          |          0.36  |          0.628 |          0.847 |               0.09  |            0.631 |              0.968 |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |              14.82 | [13.6, 16.0]          |          0.416 |          0.68  |          0.876 |               0.065 |            0.678 |              0.977 |
| Phase C first step: DINOv2 ViT-B at 224 px  |              12.8  | [11.9, 13.8]          |          0.449 |          0.715 |          0.901 |               0.05  |            0.718 |              0.983 |
| Phase C: DINOv2 ViT-B, corrected labels     |              12.18 | [11.2, 13.1]          |          0.457 |          0.726 |          0.899 |               0.045 |            0.731 |              0.985 |

### 'Phase C: DINOv2 ViT-B, corrected labels' minus each other method (clean photos, paired bootstrap; negative error points = better)

|                                             |   median_error_points | median_error_points_ci   |   range_accuracy_points | range_accuracy_points_ci   |
|:--------------------------------------------|----------------------:|:-------------------------|------------------------:|:---------------------------|
| Constant: always the training median        |                -49.35 | [-50.33, -48.39]         |                    43.3 | [40.4, 46.3]               |
| Type only: the median of the predicted type |                -49.11 | [-57.06, -43.1]          |                    43.3 | [40.4, 46.3]               |
| Original: ConvNeXt-T 224, one number        |                -10.93 | [-11.69, -10.1]          |                    14.9 | [13.6, 16.1]               |
| Phase A: range output, ConvNeXt-T 224       |                 -8.47 | [-9.19, -7.57]           |                    11.8 | [10.5, 13.0]               |
| Phase A: range output, ConvNeXt-S 384       |                 -6.67 | [-7.4, -5.78]            |                    10   | [8.9, 11.2]                |
| Phase B: ConvNeXt-S 384, 3.5x more photos   |                 -2.63 | [-3.21, -2.05]           |                     5.3 | [4.3, 6.3]                 |
| Phase C first step: DINOv2 ViT-B at 224 px  |                 -0.62 | [-1.1, -0.28]            |                     1.3 | [0.5, 2.1]                 |

### Stereotype check (final model, clean photos)

|                                             |    n |   range_accuracy |   median_error_pct |   bias_pct |
|:--------------------------------------------|-----:|-----------------:|-------------------:|-----------:|
| portrait, wide (<35mm) [counter-stereotype] | 1090 |            0.67  |                9   |        6   |
| portrait, 70-134mm [stereotype]             |  829 |            0.669 |               19   |       -0   |
| landscape, 135mm+ [counter-stereotype]      |  186 |            0.565 |               28.4 |      -10.5 |
| landscape, wide (<35mm) [stereotype]        | 1011 |            0.8   |                5.6 |        2.1 |
| non-landscape, 135mm+                       | 1271 |            0.685 |               28.3 |       -8.6 |

## Only photos inside GeoCalib's trained field-of-view range (vFoV 20-105 deg)

|                                             |    n |   median_error_pct | median_error_pct_ci   |   within_10pct |   within_25pct |   within_50pct |   off_by_2x_or_more |   range_accuracy |   range_within_one |
|:--------------------------------------------|-----:|-------------------:|:----------------------|---------------:|---------------:|---------------:|--------------------:|-----------------:|-------------------:|
| Constant: always the training median        | 7533 |              44.83 | [39.3, 46.9]          |          0.102 |          0.397 |          0.653 |               0.047 |            0.438 |              0.957 |
| Type only: the median of the predicted type | 7533 |              38.89 | [37.3, 41.7]          |          0.174 |          0.312 |          0.692 |               0.083 |            0.438 |              0.957 |
| Original: ConvNeXt-T 224, one number        | 7533 |              17    | [16.1, 18.0]          |          0.352 |          0.669 |          0.866 |               0.051 |            0.639 |              0.978 |
| Phase A: range output, ConvNeXt-T 224       | 7533 |              14.32 | [13.0, 15.8]          |          0.424 |          0.686 |          0.864 |               0.057 |            0.657 |              0.976 |
| Phase A: range output, ConvNeXt-S 384       | 7533 |              12.54 | [11.5, 13.8]          |          0.453 |          0.721 |          0.884 |               0.047 |            0.674 |              0.983 |
| Phase B: ConvNeXt-S 384, 3.5x more photos   | 7533 |              10.01 | [9.3, 11.0]           |          0.515 |          0.768 |          0.907 |               0.034 |            0.715 |              0.987 |
| Phase C first step: DINOv2 ViT-B at 224 px  | 7533 |               9.03 | [8.3, 9.9]            |          0.543 |          0.792 |          0.922 |               0.031 |            0.742 |              0.988 |
| Phase C: DINOv2 ViT-B, corrected labels     | 7533 |               8.7  | [7.9, 9.5]            |          0.552 |          0.803 |          0.924 |               0.027 |            0.765 |              0.99  |

_GeoCalib not run yet: install it (see the script's docstring) and re-run with `--run-geocalib`._
