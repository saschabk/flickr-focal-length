"""Step 11 - train a "teacher" on YOUR hand labels and relabel every image with it.

A small classifier on frozen CLIP + DINOv2 features, trained on your hand labels, matches
your definitions far better than CLIP's zero-shot labels (see reports/teacher_metrics.json).
This script:
  1. splits your hand labels by photographer: 70% train the teacher, 30% are held out
     (saved to data/labels/gold_split.csv; the type model is later scored on the held-out 30% only,
     which neither the teacher nor the type model has seen). A person with several accounts
     (scripts/15) counts as one photographer;
  2. trains the teacher (src/flickrfocal/teacher.py; settings picked by CV grouped by person);
  3. scores it on the held-out labels (population-weighted, see data.gold_weights);
  4. labels every downloaded image -> data/labels/teacher_labels.parquet.
Downstream steps use the labels automatically (priority: your labels > teacher > CLIP).

Re-run it whenever you add hand labels (the split is by photographer hash, so it stays stable).

Run:  python scripts/11_train_teacher.py
Then: python scripts/05_train.py --task type   (and re-run 06_eda.py / the notebook)
"""
import argparse
import hashlib
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from flickrfocal import data, paths
from flickrfocal.embeddings import type_features
from flickrfocal.teacher import Teacher

C_TYPES = paths.TYPE_CLASSES


def gold_role(owner: str, eval_frac: float) -> str:
    h = int(hashlib.md5(f"gold-eval:{owner}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_frac else "teacher_train"


def scores(y, pred, w) -> dict:
    ok = pred == y
    rec = {C_TYPES[k]: round(float(np.average(ok[y == k], weights=w[y == k])), 3) for k in range(4) if (y == k).any()}
    prec = {}
    for k in range(4):
        m = pred == k
        if m.any():
            prec[C_TYPES[k]] = round(float(np.average((y == k)[m], weights=w[m])), 3)
    return {"n": int(len(y)), "weighted_accuracy": round(float(np.average(ok, weights=w)), 3),
            "raw_accuracy": round(float(ok.mean()), 3),
            "macro_f1": round(float(f1_score(y, pred, labels=range(4), average="macro", zero_division=0)), 3),
            "weighted_macro_f1": round(float(f1_score(y, pred, labels=range(4), average="macro", zero_division=0,
                                                      sample_weight=w)), 3),
            "weighted_recall": rec, "weighted_precision": prec}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-frac", type=float, default=0.3, help="share of photographers held out for scoring")
    ap.add_argument("--min-labels", type=int, default=200)
    args = ap.parse_args()
    paths.ensure_dirs()

    t = data.load_table()
    g = t[t["gold_label"].notna()].copy()
    if len(g) < args.min_labels:
        raise SystemExit(f"Only {len(g)} hand labels - label at least {args.min_labels} with scripts/04_label_tool.py.")
    g["gold_role"] = g["owner"].map(lambda o: gold_role(o, args.eval_frac))
    # one person with several accounts (scripts/15) must not be on both sides: held out wins
    held = set(g.loc[g["gold_role"].eq("eval"), "person"])
    g.loc[g["person"].isin(held), "gold_role"] = "eval"
    g[["flickr_id", "owner", "gold_role"]].to_csv(paths.GOLD_SPLIT, index=False)
    tr, ev = g[g["gold_role"].eq("teacher_train")], g[g["gold_role"].eq("eval")]
    print(f"{len(g):,} hand labels -> {len(tr):,} train the teacher, {len(ev):,} held out "
          f"({tr['person'].nunique():,} / {ev['person'].nunique():,} photographers)")

    X_all = type_features(t)  # cached embeddings; computes any missing ones
    pos = pd.Index(t["flickr_id"])
    Xtr, Xev = X_all[pos.get_indexer(tr["flickr_id"])], X_all[pos.get_indexer(ev["flickr_id"])]
    lab = {c: i for i, c in enumerate(C_TYPES)}
    ytr, yev = tr["gold_label"].map(lab).to_numpy(), ev["gold_label"].map(lab).to_numpy()

    # pick regularisation with photographer-grouped CV on the training part only
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xtr, ytr, tr["person"]))
    best_c, best = None, -1
    for c in [(lr, sv) for lr in (0.3, 0.6, 1.0) for sv in (0.7, 1.0, 1.5)]:
        pred = np.zeros_like(ytr)
        for a, b in folds:
            pred[b] = Teacher(*c).fit(Xtr[a], ytr[a]).predict(Xtr[b])
        f1 = f1_score(ytr, pred, average="macro")
        print(f"  logistic C={c[0]:<4} SVM C={c[1]:<4} CV macro-F1 {f1:.3f}")
        if f1 > best:
            best_c, best = c, f1
    model = Teacher(*best_c).fit(Xtr, ytr)

    # held-out scores, next to CLIP on the same images
    w = data.gold_weights(ev, t)
    p_ev = model.predict(Xev)
    clip_ev = ev["pseudo_label"].map(lab).fillna(-1).astype(int).to_numpy()
    report = {"method": "average of logistic regression and RBF-SVM on unit-length CLIP + DINOv2 features",
              "C_logistic": best_c[0], "C_svm": best_c[1], "cv_macro_f1": round(float(best), 3), "n_teacher_train": int(len(tr)), "n_eval": int(len(ev)),
              "teacher_on_heldout": scores(yev, p_ev, w), "clip_on_heldout": scores(yev, clip_ev, w)}
    print(json.dumps({k: report[k] for k in ("teacher_on_heldout", "clip_on_heldout")}, indent=1))

    # label everything
    prob = np.concatenate([model.predict_proba(X_all[i:i + 20000]) for i in range(0, len(X_all), 20000)])
    out = pd.DataFrame({"flickr_id": t["flickr_id"], "teacher_label": [C_TYPES[i] for i in prob.argmax(1)],
                        "teacher_conf": prob.max(1).round(4)})
    for j, c in enumerate(C_TYPES):
        out[f"teacher_p_{c}"] = prob[:, j].round(4)
    out.to_parquet(paths.TEACHER_LABELS, index=False)
    with open(paths.MODELS / "teacher_probe.pkl", "wb") as fh:
        pickle.dump({"model": model, "classes": C_TYPES, "features": "CLIP lb+center + DINOv2"}, fh)
    shares = out["teacher_label"].value_counts(normalize=True).reindex(C_TYPES).round(3)
    report["teacher_label_shares_all_images"] = shares.to_dict()
    report["clip_label_shares_all_images"] = (t["pseudo_label"].value_counts(normalize=True)
                                              .reindex(C_TYPES).round(3).to_dict())
    (paths.REPORTS / "teacher_metrics.json").write_text(json.dumps(report, indent=2))
    print("label shares (teacher vs CLIP):")
    print(pd.DataFrame({"teacher": shares, "CLIP": report["clip_label_shares_all_images"]}).to_string())
    print(f"wrote {paths.TEACHER_LABELS} ({len(out):,} images)")


if __name__ == "__main__":
    main()
