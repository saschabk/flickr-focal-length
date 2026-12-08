"""Step 9 (experiment) - compare alternative methods on the downloaded photos.

Focal length (labels = EXIF, photographer-level split, likely-cropped photos left out):
  * constant / majority baselines
  * "frozen feature" models: a linear model or a small neural network (MLP) on FROZEN CLIP ViT-L/14
    and DINOv2 ViT-B/14 features, predicting the same 48 bins as the fine-tuned models
  * the fine-tuned models (read from reports/test_predictions/, written by 13_calibrate_focal.py)
  * learning curve of the best frozen-feature model (25/50/100% of the training photos)
Every setting (epoch, network) is chosen on the validation photos; the test photos only give the score.

Image type (reference: my held-out hand labels), raw AND population-weighted:
  * CLIP zero-shot, content-only prompts (pseudo-labels) and the original framing prompts
  * linear probes on CLIP / DINOv2 features trained on CLIP's labels
  * the teacher and the type model

Features are cached in data/processed/emb_*.npz, so re-runs are fast.
Output: reports/method_comparison.md, reports/method_comparison.json

Run:  python scripts/09_compare_methods.py
"""
import argparse
import copy
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from flickrfocal import data, paths
from flickrfocal import focal_dist as fd
from flickrfocal.embeddings import clip_model, embed_clip, embed_dino
from flickrfocal.focal import BUCKET_NAMES, bucket_index
from flickrfocal.labeling import PROMPTS
from flickrfocal.modeling import load_checkpoint, predict_probs

C_TYPES = paths.TYPE_CLASSES
# The project's ORIGINAL prompts (framing / optics words). Kept only to measure how much
# lens-signature leakage they caused compared with the content-only prompts.
FRAMING_PROMPTS = {
    "portrait": ["a portrait photo of a person", "a close-up portrait of a person's face", "a headshot of a person",
                 "a portrait of a person with a blurred background", "a studio portrait photograph", "a selfie",
                 "a portrait of a child", "a fashion portrait of a model", "a posed group portrait of a few people"],
    "landscape": ["a landscape photograph with no people", "a scenic view of mountains",
                  "a seascape with the ocean and sky", "a wide view of a valley and hills", "a sunset over a lake",
                  "a forest landscape", "a city skyline", "a desert landscape", "a waterfall in nature"],
    "mix": ["a person standing in a vast landscape", "a small figure of a hiker in the mountains",
            "an environmental portrait of a person outdoors with scenery behind them",
            "a person on a beach with the ocean in the background", "a traveler posing in front of a scenic view",
            "people walking through a wide landscape", "a person looking out over a city skyline"],
    "other": PROMPTS["other"],
}
PRED = paths.REPORTS / "test_predictions"
B_BOOT = 1000


# ---------------------------------------------------------------- metrics
def person_picks(person, B=B_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    codes = pd.factorize(person)[0]
    groups = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
    return [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]


def ci(fn, picks, d=3):
    return [round(float(v), d) for v in np.percentile([fn(i) for i in picks], [2.5, 97.5])]


def focal_scores(f, mm, picks) -> dict:
    err = np.abs(np.log2(mm / f))
    y, p = bucket_index(f), bucket_index(mm)
    med = lambda i: float(2 ** np.median(err[i]) - 1) * 100  # noqa: E731
    return {"median_error_pct": round(med(slice(None)), 1), "median_error_pct_ci": ci(med, picks, 1),
            "range_accuracy": round(float(np.mean(p == y)), 3), "range_accuracy_ci": ci(lambda i: np.mean((p == y)[i]), picks),
            "within_one_range": round(float(np.mean(np.abs(p - y) <= 1)), 3)}


def type_scores(y, p, w, picks) -> dict:
    ok = (p == y).astype(float)
    L = list(range(len(C_TYPES)))
    d = {"raw_accuracy": round(float(ok.mean()), 3), "raw_accuracy_ci": ci(lambda i: ok[i].mean(), picks),
         "weighted_accuracy": round(float(np.average(ok, weights=w)), 3),
         "weighted_accuracy_ci": ci(lambda i: np.average(ok[i], weights=w[i]), picks),
         "raw_macro_f1": round(f1_score(y, p, labels=L, average="macro", zero_division=0), 3),
         "weighted_macro_f1": round(f1_score(y, p, labels=L, average="macro", zero_division=0, sample_weight=w), 3)}
    d["weighted_precision_recall"] = {
        c: [round(float(np.average(y[p == k] == k, weights=w[p == k])), 2) if (p == k).any() else None,
            round(float(np.average(p[y == k] == k, weights=w[y == k])), 2)] for k, c in enumerate(C_TYPES)}
    return d


def probe(Xtr, ytr, Xva, yva, Xte):
    """Standardised logistic regression; regularisation picked on the validation split (macro-F1)."""
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best, best_s = None, -np.inf
    for g in (0.0005, 0.002, 0.01, 0.05):
        m = LogisticRegression(C=g, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        s = f1_score(yva, m.predict(Xva), average="macro")
        if s > best_s:
            best, best_s = m, s
    return best.predict(Xte)


def unit(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def frozen_model(X, f, tr, va, te, kind, dev, sigma=0.15, seed=0):
    """Linear / MLP model over the 48 focal bins on frozen features; epoch chosen on validation."""
    torch.manual_seed(seed)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    T = lambda m: torch.tensor((X[m] - mu) / sd, device=dev)  # noqa: E731
    Xt, Xv, Xe = T(tr), T(va), T(te)
    cen = fd.centers(48)
    tgt = fd.soft_targets(torch.tensor(np.log2(f[tr]), dtype=torch.float32, device=dev),
                          torch.tensor(cen, dtype=torch.float32, device=dev), sigma)
    d = X.shape[1]
    net = (nn.Linear(d, 48) if kind == "linear" else
           nn.Sequential(nn.Linear(d, 1024), nn.GELU(), nn.Dropout(0.5), nn.Linear(1024, 48))).to(dev)
    epochs, bs = 15, 1024
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01 if kind == "linear" else 0.05)
    steps = epochs * (len(Xt) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps + 1, pct_start=0.1)
    med = lambda x: fd.summarize(net(x).softmax(1).cpu().numpy(), cen)[1]  # noqa: E731
    best = None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(len(Xt) // bs):
            b = perm[i * bs:(i + 1) * bs]
            loss = -(tgt[b] * net(Xt[b]).log_softmax(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            v = float(np.median(np.abs(np.log2(med(Xv) / f[va]))))
        if best is None or v < best[0]:
            best = (v, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    with torch.no_grad():
        return best[0], med(Xe)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out, md = {}, ["# Method comparison\n"]

    t = data.load_table()
    E_clip = embed_clip(t, dev, args.batch_size, args.workers)
    E_dino = embed_dino(t, dev, args.batch_size, args.workers)
    feats = {"CLIP ViT-L/14": np.hstack([unit(E_clip["letterbox"]), unit(E_clip["center"])]),
             "DINOv2 ViT-B/14": unit(E_dino["letterbox"])}
    feats["CLIP + DINOv2"] = np.hstack([feats["CLIP ViT-L/14"], feats["DINOv2 ViT-B/14"]])

    # ------------------------------------------------ focal
    fm = (t["f35"].notna() & t["uncropped"]).to_numpy()
    f = t[fm].reset_index(drop=True)
    tr, va, te = (f["split"].eq(s).to_numpy() for s in ("train", "val", "test"))
    f35 = f["f35"].to_numpy()
    picks = person_picks(f.loc[te, "person"])
    res = {}
    maj = int(np.bincount(bucket_index(f35[tr]), minlength=6).argmax())
    y_te = bucket_index(f35[te])
    res["Always the training median"] = focal_scores(f35[te], np.full(te.sum(), np.median(f35[tr])), picks)
    res["Always the training median"]["note"] = f"always '{BUCKET_NAMES[maj]}' gets {np.mean(y_te == maj):.1%} of ranges right"
    best_name, best_v = None, np.inf
    for name, X in feats.items():
        for kind in ("linear", "MLP"):
            v, mm = frozen_model(X[fm], f35, tr, va, te, kind, dev)
            key = f"Frozen features, {kind}: {name}"
            res[key] = focal_scores(f35[te], mm, picks) | {"validation_median_error_pct": round((2 ** v - 1) * 100, 1)}
            print(key, res[key], flush=True)
            if v < best_v:
                best_name, best_v, best_kind, best_feat = key, v, kind, name
    for stem, label in [("focal", "Fine-tuned ConvNeXt-T 224, one number (27K photos)"),
                        ("focal_dist_s384_b", "Fine-tuned ConvNeXt-S 384, Phase B (93K photos)"),
                        ("focal_dino", "Fine-tuned DINOv2 ViT-B, Phase C (86K photos)")]:
        if (PRED / f"{stem}.csv").exists():
            c = f.loc[te, ["flickr_id"]].merge(pd.read_csv(PRED / f"{stem}.csv").drop(columns="f35"), on="flickr_id", how="left")
            if c["f35_pred"].notna().all():
                res[label] = focal_scores(f35[te], c["f35_pred"].to_numpy(), picks)
    out["focal"] = res
    out["best_frozen_model"] = best_name
    curve, rng, tr_idx = {}, np.random.default_rng(0), np.flatnonzero(tr)
    for frac in (0.25, 0.5, 1.0):
        sub = np.zeros_like(tr)
        sub[rng.choice(tr_idx, int(len(tr_idx) * frac), replace=False)] = True
        _, mm = frozen_model(feats[best_feat][fm], f35, sub, va, te, best_kind, dev)
        curve[f"{int(sub.sum()):,}"] = focal_scores(f35[te], mm, picks[:1])["median_error_pct"]
    out["frozen_learning_curve_median_error_pct"] = curve
    md += [f"## Focal length ({int(te.sum()):,} test photos, {f.loc[te, 'person'].nunique():,} photographers; EXIF ground truth)\n",
           "Brackets: 95% CI, photographers resampled.\n", pd.DataFrame(res).T.to_markdown() + "\n",
           f"Learning curve of '{best_name}' (median error % by training photos): {curve}\n"]

    # ------------------------------------------------ type
    held = pd.read_csv(paths.GOLD_SPLIT)
    r = t[t["flickr_id"].isin(held.loc[held["gold_role"].eq("eval"), "flickr_id"]) & t["gold_label"].notna()
          & t["split"].eq("test")].reset_index(drop=True)
    tm = t["flickr_id"].isin(r["flickr_id"]).to_numpy()
    r = t[tm].reset_index(drop=True)  # same row order as the feature arrays
    idx = {c: i for i, c in enumerate(C_TYPES)}
    num = lambda s: s.map(idx).fillna(-1).astype(int).to_numpy()  # noqa: E731
    yt, w = num(r["gold_label"]), data.gold_weights(r, t)
    tp = person_picks(r["person"])
    tres = {"CLIP zero-shot, content-only prompts": type_scores(yt, num(r["pseudo_label"]), w, tp)}
    model, _, tok = clip_model(dev)
    img = E_clip["center"][tm].astype(np.float32) + E_clip["letterbox"][tm].astype(np.float32)
    img /= np.linalg.norm(img, axis=1, keepdims=True)
    with torch.no_grad():
        txt = []
        for c in C_TYPES:
            e = torch.nn.functional.normalize(model.encode_text(tok(FRAMING_PROMPTS[c]).to(dev)).float(), dim=-1).mean(0)
            txt.append(torch.nn.functional.normalize(e, dim=0).cpu().numpy())
    del model
    p_frame = (img @ np.stack(txt).T).argmax(1)
    tres["CLIP zero-shot, framing prompts (original)"] = type_scores(yt, p_frame, w, tp)
    conf = pd.to_numeric(t["pseudo_conf"], errors="coerce").fillna(0).to_numpy()
    use = (conf >= 0.5) & t["pseudo_label"].notna().to_numpy()
    trm = np.flatnonzero(t["split"].eq("train").to_numpy() & use)
    vam = t["split"].eq("val").to_numpy() & use
    trm = np.sort(np.random.default_rng(0).choice(trm, min(len(trm), 20000), replace=False))  # plenty for a linear probe
    ylab = num(t["pseudo_label"])
    for name in ("CLIP ViT-L/14", "DINOv2 ViT-B/14"):
        X = feats[name]
        tres[f"Linear probe on CLIP's labels: {name} features"] = type_scores(
            yt, probe(X[trm], ylab[trm], X[vam], ylab[vam], X[tm]), w, tp)
    tres["Teacher (trained on my hand labels)"] = type_scores(yt, num(r["teacher_label"]), w, tp)
    if (paths.MODELS / "type.pt").exists():
        m, cfg = load_checkpoint(paths.MODELS / "type.pt", dev)
        pc = predict_probs(m, cfg, r["image_path"], dev, flip=cfg.get("flip", False)).argmax(1)
        tres["Type model (05_train, trained on the teacher's labels)"] = type_scores(yt, pc, w, tp)
    out["type"], out["type_n"], out["type_n_photographers"] = tres, len(r), int(r["person"].nunique())
    rng_ = r["focal_bucket_name"].fillna("unresolved").to_numpy()
    leak = {}
    for b in BUCKET_NAMES + ["unresolved"]:
        mm = rng_ == b
        if mm.sum() >= 5:
            avg = lambda p: round(float(np.average(p[mm] == yt[mm], weights=w[mm])), 2)  # noqa: E731, B023
            leak[b] = {"n": int(mm.sum()), "CLIP_content_prompts": avg(num(r["pseudo_label"])),
                       "CLIP_framing_prompts": avg(p_frame), "teacher": avg(num(r["teacher_label"]))}
    out["type_weighted_agreement_by_focal_range"] = leak
    md += [f"## Image type (my {len(r)} held-out hand labels, {r['person'].nunique()} photographers)\n",
           "Raw = on the labels as sampled (CLIP's guesses in equal parts); weighted = reweighted to the natural mix "
           "of CLIP's guesses. Brackets: 95% CI, photographers resampled.\n",
           pd.DataFrame({k: {a: b for a, b in v.items() if a != "weighted_precision_recall"} for k, v in tres.items()}).T.to_markdown() + "\n",
           "Weighted precision / recall per class:\n",
           pd.DataFrame({k: v["weighted_precision_recall"] for k, v in tres.items()}).T.to_markdown() + "\n",
           "Weighted agreement with my labels by focal range (does labeling depend on optics?):\n",
           pd.DataFrame(leak).T.to_markdown() + "\n"]

    (paths.REPORTS / "method_comparison.json").write_text(json.dumps(out, indent=2, default=str))
    (paths.REPORTS / "method_comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
