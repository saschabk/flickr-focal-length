"""Step 20 - how consistent are the hand labels? Compare a blind second pass with the first labels.

Step 4 --relabel shows already labeled photos again (an equal number per first label, in random order,
without the earlier label) and saves the second labels to data/labels/relabels.csv. This script compares
the two passes:
  * agreement: share of photos given the same type twice (photos marked unsure in either pass are left out)
  * population-weighted agreement: the sample has an equal number per first label, so each photo is weighted
    by (share of its type among all photos) / (number re-labeled with that type)
  * Cohen's kappa: agreement beyond what the two passes' label shares would give by chance
  * per type: of the photos first labeled X, the share labeled X again; and the full table of first x second
Intervals are 95% person-level bootstrap intervals (photographers resampled), as elsewhere in the project.
It measures one person's consistency over time, not agreement between different people.

Run:  python scripts/04_label_tool.py --relabel 100   (by hand), then  python scripts/20_label_agreement.py
"""
import json

import numpy as np
import pandas as pd

from flickrfocal import paths

DRAWS, SEED = 10_000, 0
OUT = paths.REPORTS / "label_agreement.json"


def kappa(a: np.ndarray, b: np.ndarray, classes) -> float:
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in classes)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def main() -> None:
    classes = paths.TYPE_CLASSES
    first = pd.read_csv(paths.GOLD_LABELS).drop_duplicates("flickr_id", keep="last")
    second = pd.read_csv(paths.RELABELS).drop_duplicates("flickr_id", keep="last")
    owners = pd.read_csv(paths.GOLD_SPLIT)[["flickr_id", "owner", "gold_role"]]
    d = (second[["flickr_id", "label", "labeled_at"]].rename(columns={"label": "second", "labeled_at": "t2"})
         .merge(first[["flickr_id", "label", "labeled_at"]].rename(columns={"label": "first", "labeled_at": "t1"}),
                on="flickr_id", how="left")
         .merge(owners, on="flickr_id", how="left"))
    n_shown = len(d)
    unsure = int(d["second"].eq("skip").sum())
    d = d[d["first"].isin(classes) & d["second"].isin(classes)].reset_index(drop=True)
    days = (pd.to_datetime(d["t2"]) - pd.to_datetime(d["t1"])).dt.total_seconds() / 86400

    share = json.loads((paths.REPORTS / "facts.json").read_text(encoding="utf-8"))["type_share_final"]
    n_by_first = d["first"].value_counts()
    w = d["first"].map(lambda c: share[c] / n_by_first[c]).to_numpy(float)
    agree = (d["first"] == d["second"]).to_numpy()
    a, b = d["first"].to_numpy(), d["second"].to_numpy()

    def stats(idx):
        out = {"agreement": agree[idx].mean(), "weighted_agreement": np.sum(w[idx] * agree[idx]) / np.sum(w[idx]),
               "kappa": kappa(a[idx], b[idx], classes)}
        for c in classes:
            m = a[idx] == c
            out[f"again_{c}"] = agree[idx][m].mean() if m.any() else np.nan
        return out

    point = stats(np.arange(len(d)))
    groups = d.groupby("owner").indices
    keys = list(groups)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(DRAWS):
        pick = rng.integers(0, len(keys), len(keys))
        boot.append(stats(np.concatenate([groups[keys[i]] for i in pick])))
    boot = pd.DataFrame(boot)
    ci = {k: [round(float(np.nanpercentile(boot[k], 2.5)), 4), round(float(np.nanpercentile(boot[k], 97.5)), 4)]
          for k in point}

    table = pd.crosstab(d["first"], d["second"]).reindex(index=classes, columns=classes, fill_value=0)
    res = {
        "photos_shown": n_shown,
        "unsure_in_second_pass": unsure,
        "compared": len(d),
        "photographers": int(d["owner"].nunique()),
        "by_first_label": {c: int(n_by_first.get(c, 0)) for c in classes},
        "by_role": d["gold_role"].value_counts().to_dict(),
        "median_days_between_passes": round(float(days.median()), 1),
        "population_shares_used": share,
        **{k: round(float(v), 4) for k, v in point.items()},
        "ci95": ci,
        "first_by_second": {r: {c: int(table.loc[r, c]) for c in classes} for r in classes},
        "changed": [{"first": f, "second": s, "n": int(n)} for (f, s), n in
                    d.loc[~agree].groupby(["first", "second"]).size().sort_values(ascending=False).items()],
        "draws": DRAWS,
    }
    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

    pc = lambda x: f"{x:.0%}"  # noqa: E731
    print(f"{len(d)} photos compared ({unsure} marked unsure in the second pass), {res['photographers']} photographers, "
          f"median {res['median_days_between_passes']} days apart")
    print(f"same label twice: {pc(point['agreement'])} [{pc(ci['agreement'][0])}-{pc(ci['agreement'][1])}]; "
          f"population-weighted {pc(point['weighted_agreement'])} [{pc(ci['weighted_agreement'][0])}-{pc(ci['weighted_agreement'][1])}]; "
          f"kappa {point['kappa']:.2f} [{ci['kappa'][0]:.2f}-{ci['kappa'][1]:.2f}]")
    for c in classes:
        print(f"  first labeled {c:<9} {n_by_first.get(c, 0):>3}: same again {pc(point[f'again_{c}'])} "
              f"[{pc(ci[f'again_{c}'][0])}-{pc(ci[f'again_{c}'][1])}]")
    print("first (rows) x second (columns):")
    print(table.to_string())
    print(f"wrote {OUT.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
