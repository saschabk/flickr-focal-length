# EDA summary

All focal lengths are 35mm-equivalent. Brackets are 95% bootstrap intervals that resample photographers (a person with several accounts counts once).

Phone rows: every non-Apple main camera is assumed to be 26mm and digital zoom is invisible in the metadata, so phone shares partly reflect that assumption.

## 1. Population: focal-length range by camera type

| camera_type          |      n |   owners | ultra-wide   | wide          | standard      | short tele    | telephoto     | super-tele   |
|:---------------------|-------:|---------:|:-------------|:--------------|:--------------|:--------------|:--------------|:-------------|
| Compact / bridge     |  89411 |     8238 | 3% [2%-5%]   | 26% [24%-28%] | 44% [42%-46%] | 17% [16%-17%] | 6% [5%-7%]    | 4% [3%-4%]   |
| Interchangeable-lens | 159468 |    12588 | 4% [4%-5%]   | 21% [20%-22%] | 27% [26%-28%] | 25% [24%-26%] | 13% [12%-14%] | 10% [9%-11%] |
| Smartphone           |  36768 |     5189 | 4% [4%-5%]   | 91% [90%-92%] | 4% [4%-5%]    | 1% [1%-1%]    | 0% [0%-0%]    | 0% [0%-0%]   |

## 2. Most common 35mm-equivalent focal lengths, interchangeable-lens cameras

Zoom-end spikes inflate some values; no lens model is available to separate primes from zooms.

|   f35 (mm) |   % of ILC photos |
|-----------:|------------------:|
|         24 |              5.49 |
|         28 |              4.37 |
|         50 |              3.29 |
|         29 |              2.98 |
|         27 |              2.98 |
|         70 |              2.96 |
|         35 |              2.64 |
|        200 |              1.7  |
|         40 |              1.5  |
|         84 |              1.46 |
|         85 |              1.42 |
|         34 |              1.41 |

## 3. Change over time (balanced Year subset)

Years come from each camera's own clock, and many early dates are wrong: 1,894 of the 1,994 interchangeable-lens photos dated 2000 come from cameras released later (mostly the Nikon D90 of 2008). Photos dated before their camera's release were dropped from this section where the release year is known (4,092 photos); some wrong dates remain, so read trends from about 2004 on.

Camera-type share by year:

|   year | Interchangeable-lens   | Compact / bridge   | Smartphone   |
|-------:|:-----------------------|:-------------------|:-------------|
|   2000 | 6%                     | 94%                | 0%           |
|   2001 | 8%                     | 92%                | 0%           |
|   2002 | 10%                    | 89%                | 1%           |
|   2003 | 10%                    | 90%                | 0%           |
|   2004 | 20%                    | 80%                | 0%           |
|   2005 | 30%                    | 70%                | 0%           |
|   2006 | 40%                    | 60%                | 0%           |
|   2007 | 46%                    | 54%                | 0%           |
|   2008 | 51%                    | 48%                | 1%           |
|   2009 | 55%                    | 43%                | 2%           |
|   2010 | 56%                    | 41%                | 3%           |
|   2011 | 59%                    | 36%                | 4%           |
|   2012 | 61%                    | 30%                | 9%           |
|   2013 | 62%                    | 27%                | 10%          |
|   2014 | 68%                    | 22%                | 10%          |
|   2015 | 67%                    | 21%                | 12%          |
|   2016 | 67%                    | 18%                | 16%          |
|   2017 | 65%                    | 17%                | 18%          |
|   2018 | 65%                    | 15%                | 21%          |
|   2019 | 66%                    | 11%                | 23%          |
|   2020 | 64%                    | 14%                | 22%          |
|   2021 | 64%                    | 12%                | 24%          |
|   2022 | 64%                    | 12%                | 25%          |
|   2023 | 65%                    | 11%                | 23%          |
|   2024 | 68%                    | 10%                | 22%          |

## 4. Focal-length range by image type, per camera type

**Headline = interchangeable-lens cameras** (lens choice). Phones are shown for completeness.

| camera_type          | type_label   |     n |   owners | ultra-wide   | wide          | standard      | short tele    | telephoto     | super-tele    |
|:---------------------|:-------------|------:|---------:|:-------------|:--------------|:--------------|:--------------|:--------------|:--------------|
| Interchangeable-lens | portrait     | 24209 |     4132 | 3% [2%-3%]   | 18% [17%-19%] | 32% [31%-33%] | 30% [29%-31%] | 14% [13%-15%] | 4% [3%-5%]    |
| Interchangeable-lens | other        | 24039 |     4926 | 3% [2%-3%]   | 14% [13%-15%] | 21% [20%-23%] | 25% [23%-26%] | 17% [15%-18%] | 21% [18%-24%] |
| Interchangeable-lens | mix          |  4437 |     1829 | 6% [5%-8%]   | 36% [34%-38%] | 29% [27%-31%] | 19% [17%-21%] | 7% [6%-8%]    | 4% [3%-4%]    |
| Interchangeable-lens | landscape    | 14253 |     3379 | 7% [6%-9%]   | 33% [31%-35%] | 28% [27%-30%] | 21% [19%-22%] | 7% [6%-8%]    | 4% [3%-4%]    |
| Smartphone           | portrait     |  2594 |      981 | 4% [3%-5%]   | 92% [90%-93%] | 4% [3%-5%]    | 1% [0%-2%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | other        |  6995 |     2021 | 3% [2%-4%]   | 92% [91%-94%] | 4% [3%-5%]    | 1% [0%-1%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | mix          |  1270 |      674 | 5% [4%-7%]   | 91% [88%-93%] | 3% [2%-5%]    | 1% [0%-1%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | landscape    |  4651 |     1585 | 4% [4%-5%]   | 90% [88%-91%] | 5% [4%-6%]    | 1% [1%-2%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Compact / bridge     | portrait     |  7708 |     1734 | 2% [1%-3%]   | 27% [24%-29%] | 50% [47%-52%] | 16% [14%-18%] | 4% [3%-5%]    | 1% [1%-2%]    |
| Compact / bridge     | other        | 14407 |     3023 | 3% [2%-4%]   | 25% [23%-29%] | 39% [37%-42%] | 18% [16%-19%] | 7% [6%-8%]    | 7% [6%-9%]    |
| Compact / bridge     | mix          |  2926 |     1183 | 4% [3%-6%]   | 30% [27%-33%] | 45% [42%-48%] | 16% [14%-18%] | 4% [3%-5%]    | 2% [1%-3%]    |
| Compact / bridge     | landscape    | 11797 |     2495 | 5% [3%-8%]   | 26% [23%-28%] | 45% [42%-47%] | 17% [16%-18%] | 6% [5%-7%]    | 2% [1%-2%]    |

## 6. Summary per camera type and image type

| camera_type          | type_label   |     n |   owners |   median_mm | IQR_mm   | most_common_range   | top_focal_lengths_mm         |
|:---------------------|:-------------|------:|---------:|------------:|:---------|:--------------------|:-----------------------------|
| Interchangeable-lens | portrait     | 24209 |     4132 |        64   | 37-105   | standard (32%)      | 24 (5%), 50 (5%), 70 (5%)    |
| Interchangeable-lens | landscape    | 14253 |     3379 |        42.6 | 28-81    | wide (33%)          | 24 (8%), 28 (8%), 27 (6%)    |
| Interchangeable-lens | mix          |  4437 |     1829 |        38.7 | 28-76    | wide (36%)          | 24 (10%), 28 (7%), 27 (5%)   |
| Interchangeable-lens | other        | 24039 |     4926 |        90   | 46-215   | short tele (25%)    | 24 (4%), 28 (3%), 50 (3%)    |
| Compact / bridge     | portrait     |  7708 |     1734 |        37.8 | 35-62    | standard (50%)      | 35 (14%), 38 (10%), 36 (7%)  |
| Compact / bridge     | landscape    | 11797 |     2495 |        37.8 | 33-69    | standard (45%)      | 35 (11%), 28 (7%), 38 (7%)   |
| Compact / bridge     | mix          |  2926 |     1183 |        37.3 | 31-61    | standard (45%)      | 35 (11%), 38 (9%), 24 (8%)   |
| Compact / bridge     | other        | 14407 |     3023 |        39   | 34-90    | standard (39%)      | 35 (10%), 38 (7%), 28 (6%)   |
| Smartphone           | portrait     |  2594 |      981 |        26   | 26-28    | wide (92%)          | 26 (62%), 28 (11%), 29 (10%) |
| Smartphone           | landscape    |  4651 |     1585 |        26   | 26-28    | wide (90%)          | 26 (64%), 28 (11%), 29 (8%)  |
| Smartphone           | mix          |  1270 |      674 |        26   | 26-28    | wide (91%)          | 26 (65%), 28 (11%), 29 (9%)  |
| Smartphone           | other        |  6995 |     2021 |        26   | 26-28    | wide (92%)          | 26 (62%), 28 (12%), 29 (10%) |

## 7. Robustness: by label source (gold = my hand labels, teacher = trained on them, pseudo = CLIP)

1389 images with gold labels. 
| camera_type          | type_label   | type_source   |     n |   owners | ultra-wide   | wide           | standard      | short tele    | telephoto     | super-tele    |
|:---------------------|:-------------|:--------------|------:|---------:|:-------------|:---------------|:--------------|:--------------|:--------------|:--------------|
| Interchangeable-lens | portrait     | teacher       | 23950 |     4113 | 3% [2%-3%]   | 18% [17%-19%]  | 32% [30%-33%] | 30% [29%-31%] | 14% [13%-15%] | 4% [3%-5%]    |
| Interchangeable-lens | portrait     | gold          |   259 |      145 | 3% [1%-6%]   | 21% [16%-26%]  | 33% [28%-39%] | 26% [20%-32%] | 14% [9%-19%]  | 2% [1%-4%]    |
| Interchangeable-lens | other        | teacher       | 23875 |     4906 | 3% [2%-3%]   | 14% [13%-15%]  | 21% [20%-23%] | 25% [23%-26%] | 17% [15%-18%] | 21% [19%-23%] |
| Interchangeable-lens | other        | gold          |   164 |      117 | 1% [0%-2%]   | 13% [8%-19%]   | 29% [21%-37%] | 24% [17%-33%] | 10% [6%-16%]  | 23% [12%-33%] |
| Interchangeable-lens | mix          | teacher       |  4341 |     1800 | 6% [5%-8%]   | 36% [34%-39%]  | 29% [27%-31%] | 19% [17%-21%] | 7% [6%-8%]    | 4% [3%-4%]    |
| Interchangeable-lens | mix          | gold          |    96 |       73 | 4% [0%-9%]   | 31% [21%-42%]  | 27% [17%-37%] | 20% [12%-29%] | 15% [8%-22%]  | 3% [0%-7%]    |
| Interchangeable-lens | landscape    | teacher       | 14055 |     3346 | 8% [6%-9%]   | 33% [31%-35%]  | 28% [27%-30%] | 20% [19%-22%] | 7% [6%-8%]    | 4% [3%-4%]    |
| Interchangeable-lens | landscape    | gold          |   198 |      125 | 4% [1%-6%]   | 34% [27%-42%]  | 31% [24%-38%] | 23% [15%-30%] | 7% [3%-12%]   | 2% [0%-3%]    |
| Smartphone           | portrait     | teacher       |  2563 |      975 | 4% [3%-5%]   | 92% [90%-93%]  | 4% [3%-5%]    | 1% [0%-2%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | portrait     | gold          |    31 |       21 | 3% [0%-12%]  | 97% [88%-100%] | 0% [0%-0%]    | 0% [0%-0%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | other        | teacher       |  6954 |     2013 | 3% [2%-4%]   | 92% [91%-94%]  | 4% [3%-5%]    | 1% [0%-1%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | other        | gold          |    41 |       32 | 5% [0%-14%]  | 90% [79%-98%]  | 5% [0%-13%]   | 0% [0%-0%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | mix          | teacher       |  1233 |      665 | 5% [4%-7%]   | 91% [88%-93%]  | 3% [2%-4%]    | 1% [0%-1%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | mix          | gold          |    37 |       26 | 0% [0%-0%]   | 89% [71%-100%] | 8% [0%-25%]   | 3% [0%-9%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | landscape    | teacher       |  4577 |     1573 | 4% [4%-5%]   | 90% [88%-91%]  | 5% [4%-6%]    | 1% [1%-2%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Smartphone           | landscape    | gold          |    74 |       45 | 3% [0%-7%]   | 91% [81%-98%]  | 7% [0%-15%]   | 0% [0%-0%]    | 0% [0%-0%]    | 0% [0%-0%]    |
| Compact / bridge     | portrait     | teacher       |  7618 |     1725 | 2% [1%-3%]   | 27% [24%-29%]  | 50% [47%-52%] | 16% [14%-18%] | 4% [3%-5%]    | 1% [1%-2%]    |
| Compact / bridge     | portrait     | gold          |    90 |       47 | 7% [0%-23%]  | 32% [19%-48%]  | 38% [27%-48%] | 14% [5%-24%]  | 8% [2%-14%]   | 1% [0%-4%]    |
| Compact / bridge     | other        | teacher       | 14288 |     3009 | 3% [2%-4%]   | 25% [23%-28%]  | 39% [37%-42%] | 18% [16%-19%] | 7% [7%-9%]    | 7% [6%-9%]    |
| Compact / bridge     | other        | gold          |   119 |       68 | 4% [1%-8%]   | 32% [20%-44%]  | 44% [33%-53%] | 12% [7%-18%]  | 4% [1%-10%]   | 4% [1%-8%]    |
| Compact / bridge     | mix          | teacher       |  2867 |     1168 | 4% [3%-6%]   | 30% [27%-32%]  | 45% [42%-48%] | 16% [14%-18%] | 4% [3%-5%]    | 2% [1%-3%]    |
| Compact / bridge     | mix          | gold          |    59 |       38 | 10% [0%-23%] | 31% [16%-44%]  | 47% [31%-65%] | 12% [4%-22%]  | 0% [0%-0%]    | 0% [0%-0%]    |
| Compact / bridge     | landscape    | teacher       | 11576 |     2472 | 5% [3%-8%]   | 26% [23%-28%]  | 45% [42%-47%] | 17% [16%-18%] | 6% [5%-7%]    | 2% [1%-2%]    |
| Compact / bridge     | landscape    | gold          |   221 |       82 | 2% [0%-3%]   | 29% [23%-38%]  | 37% [30%-44%] | 22% [15%-26%] | 8% [4%-12%]   | 3% [1%-5%]    |

## 8. Phone photos excluded from the focal analysis, by image type

| type_label   |   front |   front_or_ultrawide |   resolved (in analysis) |   tele |   excluded_share |
|:-------------|--------:|---------------------:|-------------------------:|-------:|-----------------:|
| portrait     |     288 |                  167 |                     2594 |     52 |            0.163 |
| landscape    |       3 |                  160 |                     4651 |    107 |            0.055 |
| mix          |       0 |                   48 |                     1270 |     24 |            0.054 |
| other        |      13 |                  114 |                     6995 |    110 |            0.033 |


Figures: `reports/figures/eda_*.png`. Every figure has a CSV with its numbers in `reports/`.
