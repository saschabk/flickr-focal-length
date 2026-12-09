"""Step 5 - train your own image model on the photos.

  --task type   portrait / landscape / mix / other   (labels: your hand labels, else the teacher's)
  --task focal  35mm-equivalent focal bucket + log-focal regression   (labels: EXIF, no hand labeling)

Default backbone: ConvNeXt-Tiny pretrained on ImageNet (transfer learning), fine-tuned
end-to-end on the Flickr pixels. `--no-pretrained` trains the same network from
random weights if you want to see what from-scratch learning gets you.

Splits are by photographer (see 01_prepare_metadata.py), so test scores measure
generalisation to photographers and cameras the model has never seen.

Run:  python scripts/05_train.py --task type
      python scripts/05_train.py --task focal --epochs 15
      python scripts/05_train.py --task focal --exclude-phones   # lens choices only
Outputs: models/<task>.pt, reports/<task>_metrics.json, reports/<task>_test_predictions.csv,
         reports/figures/<task>_confusion.png
"""
import argparse
import copy
import gc
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from flickrfocal import data, paths, viz
from flickrfocal.focal import BUCKET_NAMES
from flickrfocal import focal_dist as fd
from flickrfocal.modeling import ImageTable, Net, build_transforms, load_checkpoint, norm_stats, predict_probs

def be_gentle(gpu_mem_frac: float) -> float:
    """Keep the computer usable: run at below-normal priority and cap graphics memory."""
    try:
        import ctypes
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x00004000)  # BELOW_NORMAL
    except (AttributeError, OSError):
        pass  # not Windows
    return min(gpu_mem_frac, 0.75)


UNRESOLVED = "unresolved (phone selfie / non-Apple module)"
RANGES = [("<35mm", 0, 35), ("35-69mm", 35, 70), ("70-134mm", 70, 135), (">=135mm", 135, np.inf)]


def focal_extra(y, pred, stops=None) -> dict:
    d = {"within_one_bucket": round(float(np.mean(np.abs(pred - y) <= 1)), 4)} if len(y) else {}
    if stops is not None and len(stops):
        d["median_abs_error_stops"] = round(float(np.median(stops)), 3)
    return d


def select(task: str, t: pd.DataFrame, args):
    if task == "type":
        classes = paths.TYPE_CLASSES
        if args.soft_labels:  # teacher probabilities as targets; nothing is dropped for being uncertain
            P = [f"teacher_p_{c}" for c in classes]
            t = t.merge(pd.read_parquet(paths.TEACHER_LABELS)[["flickr_id"] + P], on="flickr_id", how="inner")
            t = t[t["type_label"].notna()].copy()
        else:
            t = t[data.type_usable(t, args.min_conf)].copy()
        t["y"] = t["type_label"].map({c: i for i, c in enumerate(classes)}).astype(int)
        gold_test = t[t["split"].eq("test") & t["type_source"].eq("gold")]
        if gold_test["gold_role"].eq("eval").any():  # the teacher trained on the rest of your labels
            gold_test = gold_test[gold_test["gold_role"].eq("eval")]
        if len(gold_test) >= 20:
            te, te_src = gold_test, ("gold, held out from the teacher (your hand labels)"
                                     if gold_test["gold_role"].eq("eval").all() else "gold (your hand labels)")
        else:
            te = t[t["split"].eq("test")]
            te_src = "pseudo (CLIP) - hand-label test images with 04_label_tool.py for a real score"
    else:
        classes = BUCKET_NAMES
        t = t[t["focal_bucket"].ge(0)].copy()
        if not args.all_aspects:
            t = t[t["uncropped"]]           # drop likely-cropped photos
        if args.exclude_phones:
            t = t[t["camera_type"].ne("phone")]
        t["y"] = t["focal_bucket"].astype(int)
        te, te_src = t[t["split"].eq("test")], "EXIF focal length (ground truth)"
    tr, va = t[t["split"].eq("train")], t[t["split"].eq("val")]
    if args.open_licenses:  # a model that can be shared: train and choose epochs on open-licensed photos only;
        tr, va = tr[data.open_license(tr)], va[data.open_license(va)]  # the test photos stay the same, for comparison
    if args.max_train:
        tr = tr.sample(min(len(tr), args.max_train), random_state=0)
    return tr, va, te, classes, te_src


@torch.no_grad()
def ema_update(ema, model, decay: float):
    for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
        if a.dtype.is_floating_point:
            a.lerp_(b, 1 - decay)
        else:
            a.copy_(b)


def param_groups(model, lr: float, wd: float, llrd: float):
    """Layer-wise learning-rate decay for ViT backbones (llrd < 1); one group otherwise."""
    if llrd >= 1 or not hasattr(model.backbone, "blocks"):
        return [{"params": list(model.parameters()), "lr": lr, "weight_decay": wd}]
    n = len(model.backbone.blocks)
    groups = {}
    for name, p in model.named_parameters():
        if not name.startswith("backbone."):
            layer = n + 1
        elif name.startswith("backbone.blocks."):
            layer = int(name.split(".")[2]) + 1
        elif name.startswith(("backbone.norm", "backbone.fc_norm")):
            layer = n + 1
        else:
            layer = 0  # patch embedding, position embedding, class token
        key = (layer, p.ndim <= 1)
        groups.setdefault(key, {"params": [], "lr": lr * llrd ** (n + 1 - layer),
                                "weight_decay": 0.0 if p.ndim <= 1 else wd})["params"].append(p)
    return list(groups.values())


def run_epoch(model, dl, dev, crit, reg_w, opt=None, sched=None, ema=None, ema_decay=0.0, clip=0.0, pause=0.0):
    train = opt is not None
    t_step = time.time()
    model.train(train)
    tot, n, L, R, Y = 0.0, 0, [], [], []
    for x, y, r in tqdm(dl, leave=False, unit="batch"):
        x, y, r = x.to(dev, non_blocking=True), y.to(dev), r.to(dev)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            logits, reg = model(x)
            loss = crit(logits.float(), y, r)
            if reg is not None:
                loss = loss + reg_w * nn.functional.smooth_l1_loss(reg.float(), r)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            sched.step()
            if ema is not None:
                ema_update(ema, model, ema_decay)
        tot += loss.item() * len(y)
        n += len(y)
        L.append(logits.float().detach().cpu())
        if pause and train:  # gentle mode: leave the graphics card idle for a share of the time
            time.sleep(min(1.0, (time.time() - t_step) * pause))
            t_step = time.time()
        Y.append(y.cpu())
        if reg is not None:
            R.append(reg.float().detach().cpu())
    if n == 0:
        return math.nan, torch.empty(0), None, torch.empty(0, dtype=torch.long)
    return tot / n, torch.cat(L), (torch.cat(R) if R else None), torch.cat(Y)


def cls_scores(y, pred, n_classes) -> dict:
    if len(y) == 0:
        return {"n": 0}
    return {"n": int(len(y)), "accuracy": round(accuracy_score(y, pred), 4),
            "macro_f1": round(f1_score(y, pred, labels=list(range(n_classes)), average="macro", zero_division=0), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["type", "focal"], required=True)
    ap.add_argument("--arch", default="convnext_tiny.fb_in22k_ft_in1k", help="any timm model name")
    ap.add_argument("--no-pretrained", action="store_true", help="train from random weights")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 (pretrained) / 1e-3 (scratch)")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--min-conf", type=float, default=0.5, help="type: drop pseudo-labels below this CLIP confidence")
    ap.add_argument("--soft-labels", action="store_true",
                    help="type: learn the teacher's four probabilities instead of its single best guess "
                         "(uses every photo, so --min-conf is ignored for training)")
    ap.add_argument("--exclude-phones", action="store_true", help="focal: dedicated cameras only")
    ap.add_argument("--all-aspects", action="store_true", help="focal: keep likely-cropped photos")
    ap.add_argument("--reg-weight", type=float, default=0.5)
    ap.add_argument("--head", choices=["bucket", "dist"], default="bucket",
                    help="focal: 'bucket' = 6 ranges + one-number regression; 'dist' = probability over "
                         "fine log-spaced bins (median estimate + 80%% interval)")
    ap.add_argument("--bins", type=int, default=48, help="focal --head dist: number of bins from 8 to 2000 mm")
    ap.add_argument("--sigma", type=float, default=0.15, help="focal --head dist: soft-target width in stops")
    ap.add_argument("--rebalance", type=float, default=0.5,
                    help="focal --head dist: weight photos by (range frequency)^-x so long lenses count more")
    ap.add_argument("--drop-path", type=float, default=0.0, help="stochastic depth")
    ap.add_argument("--ema", type=float, default=0.0, help="keep a moving average of the weights (e.g. 0.9995) and use it")
    ap.add_argument("--llrd", type=float, default=1.0, help="ViT: layer-wise learning-rate decay, e.g. 0.75")
    ap.add_argument("--clip", type=float, default=0.0, help="gradient-norm clipping (0 = off)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (less memory, slower)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="start from models/<name>.pt of the same task and network, e.g. one "
                    "trained on smaller pictures (a Vision Transformer's position grid is resized to --img-size)")
    ap.add_argument("--no-test", action="store_true", help="experiments: report validation only, never touch the test split")
    ap.add_argument("--max-train", type=int, default=0, help="cap training rows (quick experiments)")
    ap.add_argument("--open-licenses", action="store_true",
                    help="train and validate only on photos whose license allows sharing the model (data.OPEN_LICENSES)")
    ap.add_argument("--workers", type=int, default=None,
                    help="image-loading processes (about 0.7 GB RAM each; default 6, or 2 with --gentle)")
    ap.add_argument("--gentle", action="store_true",
                    help="keep the computer usable: 2 loading processes, below-normal priority, less graphics memory "
                         "and short pauses so the screen stays responsive (about 15%% slower)")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.8,
                    help="cap PyTorch's GPU memory so an oversized batch fails fast instead of spilling into "
                         "(much slower) shared system memory on Windows")
    ap.add_argument("--name", default=None, help="output name (default: task)")
    ap.add_argument("--eval-only", action="store_true",
                    help="no training: score models/<name>.pt on the test photos, keeping its training history")
    ap.add_argument("--flip", action="store_true",
                    help="with --eval-only: average with the mirror image (choose this on validation, not here)")
    args = ap.parse_args()
    if args.workers is None:
        args.workers = 2 if args.gentle else 6
    pause = 0.1 if args.gentle else 0.0
    if args.gentle:
        args.gpu_mem_frac = be_gentle(args.gpu_mem_frac)
    paths.ensure_dirs()
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and 0 < args.gpu_mem_frac < 1:
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_frac)
    name = args.name or args.task
    saved = None
    if args.eval_only:  # rebuild exactly the saved model
        saved = torch.load(paths.MODELS / f"{name}.pt", map_location="cpu", weights_only=False)["config"]
        for k in ("arch", "img_size", "exclude_phones", "all_aspects", "min_conf", "sigma", "rebalance", "soft_labels",
                  "open_licenses"):
            if k in saved:
                setattr(args, k, saved[k])
        kind = saved.get("head", "class")  # older checkpoints do not record it
        args.head = kind if kind != "class" else args.head
        args.bins = saved["n_outputs"] if kind == "dist" else args.bins
        args.no_pretrained, args.init_from, args.grad_ckpt = True, None, False
        args.no_test = False
    pretrained = not args.no_pretrained
    lr = args.lr or (2e-4 if pretrained else 1e-3)

    table = data.load_table()
    tr, va, te, classes, te_src = select(args.task, table, args)
    C = len(classes)
    print(f"task={args.task}  train={len(tr):,}  val={len(va):,}  test={len(te):,}  (test labels: {te_src})")
    print("train class counts:", dict(zip(classes, np.bincount(tr["y"], minlength=C).tolist())))
    if len(tr) == 0:
        raise SystemExit("No training rows - run steps 1-3 first (and download more images).")
    if args.task == "focal":  # only the type report needs the whole table again
        del table
    gc.collect()

    dist = args.task == "focal" and args.head == "dist"
    regression = args.task == "focal" and not dist
    n_out = args.bins if dist else C
    mu = sd = None

    def reg_target(d):
        if args.task != "focal":
            return d[[f"teacher_p_{c}" for c in classes]].to_numpy(np.float32) if args.soft_labels else None
        lf2 = np.log2(d["f35"]).to_numpy()
        return lf2 if dist else (lf2 - mu) / sd
    if args.task == "focal":
        lf = np.log2(tr["f35"])
        mu, sd = float(lf.mean()), float(lf.std() or 1.0)
    cen = fd.centers(args.bins) if dist else None

    def decode(logits):
        """logits -> (six-range probabilities, median mm, 10% mm, 90% mm); last three None for 'bucket'."""
        if dist:
            return fd.summarize(logits.softmax(1).numpy(), cen)
        return logits.softmax(1).numpy(), None, None, None

    model = Net(args.arch, n_out, regression=regression, pretrained=pretrained, img_size=args.img_size,
                drop_path=args.drop_path).to(dev)
    if args.init_from:
        start = torch.load(paths.MODELS / f"{args.init_from}.pt", map_location="cpu", weights_only=False)
        sd0, key = start["state_dict"], "backbone.pos_embed"
        if key in sd0 and sd0[key].shape != model.state_dict()[key].shape:
            from timm.layers import resample_abs_pos_embed
            pe = model.backbone.patch_embed
            sd0[key] = resample_abs_pos_embed(sd0[key], list(pe.grid_size), num_prefix_tokens=model.backbone.num_prefix_tokens)
        model.load_state_dict(sd0)
        print(f"starting from {args.init_from}.pt ({start['config'].get('img_size')} px)")
    if args.grad_ckpt:
        model.backbone.set_grad_checkpointing(True)
    ema = copy.deepcopy(model).eval() if args.ema else None
    mean, std = norm_stats(model)
    mk = lambda d, train: ImageTable(d["image_path"], d["y"], reg_target(d),  # noqa: E731
                                     build_transforms(args.task, train, args.img_size, mean, std))
    dl_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=dev == "cuda",
                 persistent_workers=args.workers > 0)
    dl_tr = torch.utils.data.DataLoader(mk(tr, True), shuffle=True, drop_last=len(tr) > args.batch_size, **dl_kw)
    dl_va = torch.utils.data.DataLoader(mk(va, False), **dl_kw) if len(va) else []
    dl_te = torch.utils.data.DataLoader(mk(te, False), **dl_kw) if len(te) else []
    if args.gentle:  # one extra process is enough for validation
        dl_va = torch.utils.data.DataLoader(mk(va, False), **{**dl_kw, "num_workers": 1}) if len(va) else []

    # class-balanced loss (inverse sqrt frequency) so rare classes / buckets still matter
    cnt = np.bincount(tr["y"], minlength=C).astype(float)
    w = np.where(cnt > 0, (cnt.sum() / np.maximum(cnt, 1)) ** 0.5, 0.0)
    w = w / w[w > 0].mean()
    if dist:
        cen_t = torch.tensor(cen, dtype=torch.float32, device=dev)
        bw = np.where(cnt > 0, (cnt.sum() / np.maximum(cnt, 1)) ** args.rebalance, 0.0)
        bw_t = torch.tensor(bw / bw[bw > 0].mean(), dtype=torch.float32, device=dev)

        def crit(logits, y, r):  # soft-target cross-entropy, long-lens photos up-weighted
            ce = -(fd.soft_targets(r, cen_t, args.sigma) * torch.log_softmax(logits, 1)).sum(1)
            wt = bw_t[y]
            return (ce * wt).sum() / wt.sum()
    else:
        ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=0.1)

        def crit(logits, y, r):
            if args.soft_labels:
                p = r / r.sum(1, keepdim=True).clamp_min(1e-6)
                return -(p * torch.log_softmax(logits, 1)).sum(1).mean()
            return ce_loss(logits, y)

    opt = torch.optim.AdamW(param_groups(model, lr, args.weight_decay, args.llrd), lr=lr, weight_decay=args.weight_decay)
    steps = max(1, len(dl_tr)) * args.epochs
    warm = min(max(1, len(dl_tr)), steps // 5 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    config = dict(task=args.task, arch=args.arch, pretrained=pretrained, classes=classes, img_size=args.img_size,
                  mean=mean, std=std, regression=regression, f35_log2_mu=mu, f35_log2_sd=sd,
                  exclude_phones=args.exclude_phones, all_aspects=args.all_aspects, min_conf=args.min_conf,
                  epochs=args.epochs, lr=lr, n_train=len(tr), trained_at=time.strftime("%Y-%m-%d %H:%M"),
                  head=args.head if args.task == "focal" else "class", n_outputs=n_out,
                  bin_centers_log2=(cen.tolist() if dist else None), sigma=args.sigma, rebalance=args.rebalance,
                  soft_labels=args.soft_labels, drop_path=args.drop_path, ema=args.ema, llrd=args.llrd, seed=args.seed,
                  batch_size=args.batch_size, clip=args.clip, init_from=args.init_from, open_licenses=args.open_licenses)
    if args.task == "focal":  # P(focal bucket | image type) from the training split, for the type-prior baseline
        tt = tr[tr["type_label"].notna()]
        config["type_prior"] = {c: (np.bincount(tt.loc[tt["type_label"].eq(c), "y"], minlength=C) /
                                    max(1, tt["type_label"].eq(c).sum())).round(4).tolist() for c in paths.TYPE_CLASSES}
    ckpt = paths.MODELS / f"{name}.pt"
    best, history = -math.inf, []
    if saved:
        config = {**saved, "flip": bool(args.flip)} if args.flip else saved
        old = paths.REPORTS / f"{name}_metrics.json"
        history = json.loads(old.read_text()).get("history", []) if old.exists() else []
        mu, sd = saved.get("f35_log2_mu", mu), saved.get("f35_log2_sd", sd)  # the scaling it was trained with
        if args.flip:
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            torch.save({"state_dict": ck["state_dict"], "config": config}, ckpt)
    for ep in range(1, 0 if saved else args.epochs + 1):
        t0 = time.time()
        # moving-average decay ramps up so the average is not stuck near the starting weights
        dec = min(args.ema, 1 - 1 / (10 + (ep - 1) * len(dl_tr))) if args.ema else 0.0
        tl, *_ = run_epoch(model, dl_tr, dev, crit, args.reg_weight, opt, sched, ema, dec, args.clip, pause)
        net = ema if ema is not None else model  # the weights that are validated, saved and tested
        vl, vlog, _, vy = run_epoch(net, dl_va, dev, crit, args.reg_weight) if len(va) else (math.nan, None, None, None)
        vs = {}
        if len(va):
            vprob, vmed, _, _ = decode(vlog)
            vs = cls_scores(vy.numpy(), vprob.argmax(1), C)
            if dist:
                verr = np.abs(np.log2(vmed) - np.log2(va["f35"].to_numpy()))
                vs["median_err_stops"] = round(float(np.median(verr)), 4)
                vs["mean_err_stops"] = round(float(np.mean(verr)), 4)
        history.append({"epoch": ep, "train_loss": round(tl, 4), "val_loss": round(vl, 4), **vs})
        print(f"epoch {ep:>2}/{args.epochs}  train_loss {tl:.3f}  val_loss {vl:.3f}  "
              f"val_acc {vs.get('accuracy', float('nan')):.3f}  val_macroF1 {vs.get('macro_f1', float('nan')):.3f}"
              + (f"  val_median_err {vs['median_err_stops']:.3f} stops" if "median_err_stops" in vs else "")
              + f"  ({time.time() - t0:.0f}s)")
        # pick the best epoch: lowest median error for 'dist', best macro-F1 otherwise (no val set -> last)
        score = -vs["median_err_stops"] if "median_err_stops" in vs else vs.get("macro_f1", ep)
        if score > best:
            best = score
            torch.save({"state_dict": net.state_dict(), "config": config}, ckpt)

    # ---------------- test evaluation with the best checkpoint
    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["state_dict"])
    metrics = {"task": args.task, "test_labels": te_src, "config": config, "history": history}
    if args.no_test or not len(te):
        print("test split not evaluated")
    else:
        _, tlog, treg, ty = run_epoch(model, dl_te, dev, crit, args.reg_weight)
        if config.get("flip"):
            tlog = torch.tensor(np.log(np.clip(predict_probs(model, config, te["image_path"], dev, args.batch_size, flip=True), 1e-12, 1)))
        y = ty.numpy()
        prob, f_med, f_lo, f_hi = decode(tlog)
        pred = prob.argmax(1)
        metrics["model"] = cls_scores(y, pred, C)
        metrics["per_class"] = classification_report(y, pred, labels=list(range(C)), target_names=classes,
                                                      output_dict=True, zero_division=0)
        cm = confusion_matrix(y, pred, labels=list(range(C)))
        metrics["confusion_matrix"] = cm.tolist()
        out = te[["flickr_id", "image_path", "type_label", "type_source", "camera_type", "f35"]].copy()
        out["y_true"], out["y_pred"] = [classes[i] for i in y], [classes[i] for i in pred]
        for j, c in enumerate(classes):
            out[f"p_{c}"] = prob[:, j].round(4)

        if args.task == "type" and te["type_source"].eq("gold").all():
            clip = te["pseudo_label"].map({c: i for i, c in enumerate(classes)})
            ok = clip.notna().to_numpy()
            metrics["clip_teacher_on_same_images"] = cls_scores(y[ok], clip[ok].astype(int).to_numpy(), C)
            # population-weighted accuracy (undoes the label tool's stratified sampling)
            w = data.gold_weights(te, table)
            idx = {c: i for i, c in enumerate(classes)}
            preds = {"model": pred,
                     "teacher": te["teacher_label"].map(idx).fillna(-1).astype(int).to_numpy(),
                     "clip_zero_shot": te["pseudo_label"].map(idx).fillna(-1).astype(int).to_numpy()}
            codes = pd.factorize(te["person"])[0]
            groups = [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]
            rng_b = np.random.default_rng(0)
            picks = [np.concatenate([groups[g] for g in rng_b.integers(0, len(groups), len(groups))])
                     for _ in range(2000)]  # 95% CIs: photographers (people) resampled

            def both(p) -> dict:
                """Raw scores (on your stratified labels) and population-weighted scores, with CIs."""
                ok = (p == y).astype(float)
                ci = lambda f: [round(float(v), 3) for v in np.percentile([f(i) for i in picks], [2.5, 97.5])]  # noqa: E731
                d = {"raw_accuracy": round(float(ok.mean()), 4), "raw_accuracy_ci": ci(lambda i: ok[i].mean()),
                     "weighted_accuracy": round(float(np.average(ok, weights=w)), 4),
                     "weighted_accuracy_ci": ci(lambda i: np.average(ok[i], weights=w[i])),
                     "raw_macro_f1": cls_scores(y, p, C)["macro_f1"],
                     "weighted_macro_f1": round(f1_score(y, p, labels=list(range(C)), average="macro",
                                                         zero_division=0, sample_weight=w), 4)}
                for kind, ww in (("raw", np.ones(len(y))), ("weighted", w)):
                    d[f"{kind}_precision"] = {c: round(float(np.average(y[p == k] == k, weights=ww[p == k])), 3)
                                              for k, c in enumerate(classes) if (p == k).any()}
                    d[f"{kind}_recall"] = {c: round(float(np.average(p[y == k] == k, weights=ww[y == k])), 3)
                                           for k, c in enumerate(classes) if (y == k).any()}
                return d

            metrics["gold_scores"] = {k: both(p) for k, p in preds.items()}
            metrics["gold_n_photographers"] = int(len(groups))
            for other in ("teacher", "clip_zero_shot"):  # paired difference on the same photos
                diff = (pred == y).astype(float) - (preds[other] == y)
                metrics[f"model_minus_{other}_weighted_accuracy"] = {
                    "diff": round(float(np.average(diff, weights=w)), 4),
                    "ci": [round(float(v), 4) for v in np.percentile(
                        [np.average(diff[i], weights=w[i]) for i in picks], [2.5, 97.5])]}
            print("held-out hand labels:", json.dumps({k: {a: v[a] for a in ("raw_accuracy", "weighted_accuracy")}
                                                       for k, v in metrics["gold_scores"].items()}))
            rnd = te["gold_queue_mode"].eq("random").to_numpy()
            if rnd.any():  # only the random queue gives an unbiased overall accuracy
                metrics["model_on_random_queue_gold"] = cls_scores(y[rnd], pred[rnd], C)
            # Are the type labels entangled with focal length? If CLIP agrees with you much more
            # often in some focal ranges than others, its labels encode optics, not just content.
            rng = te["focal_bucket_name"].fillna(UNRESOLVED).to_numpy()
            agree = te["pseudo_label"].astype(str).to_numpy() == te["gold_label"].astype(str).to_numpy()
            by = {b: {"n": int(m.sum()), "clip_agrees_with_gold": round(float(agree[m].mean()), 4),
                      "clip_agrees_with_gold_weighted": round(float(np.average(agree[m], weights=w[m])), 4),
                      "model_accuracy": round(float((pred[m] == y[m]).mean()), 4),
                      "model_accuracy_weighted": round(float(np.average(pred[m] == y[m], weights=w[m])), 4)}
                  for b in BUCKET_NAMES + [UNRESOLVED] if (m := rng == b).any()}
            metrics["agreement_by_focal_bucket"] = by
            vals = [v["clip_agrees_with_gold"] for v in by.values() if v["n"] >= 20]
            if len(vals) >= 2:
                spread = round(100 * (max(vals) - min(vals)), 1)
                metrics["clip_agreement_spread_pp"] = spread
                if spread > 15:
                    print(f"WARNING: CLIP-vs-gold agreement varies by {spread} points across focal ranges - "
                          "pseudo-labels look entangled with focal length; lean on gold labels.")
            out["gold_label"] = te["gold_label"].to_numpy()

        if args.task == "focal":
            metrics["model"].update(focal_extra(y, pred))
            f_pred = f_med if dist else 2 ** (treg.numpy() * sd + mu)
            f_true = te["f35"].to_numpy()
            stops = np.abs(np.log2(f_pred) - np.log2(f_true))
            out["f35_pred"] = f_pred.round(1)
            metrics["regression"] = {"median_abs_error_stops_log2": round(float(np.median(stops)), 3),
                                     "within_10pct": round(float(np.mean(np.abs(f_pred / f_true - 1) <= 0.10)), 4),
                                     "within_25pct": round(float(np.mean(np.abs(f_pred / f_true - 1) <= 0.25)), 4),
                                     "within_50pct": round(float(np.mean(np.abs(f_pred / f_true - 1) <= 0.5)), 4)}
            if dist:  # how honest are the intervals, and is the model better when it says it's sure?
                out["f35_lo"], out["f35_hi"] = f_lo.round(1), f_hi.round(1)
                width = np.log2(f_hi / f_lo)
                sure = width <= np.median(width)
                half = lambda m: {"n": int(m.sum()), "median_abs_error_stops": round(float(np.median(stops[m])), 3),  # noqa: E731
                                  "within_25pct": round(float(np.mean(np.abs(f_pred[m] / f_true[m] - 1) <= 0.25)), 4)}
                metrics["interval_80"] = {
                    "coverage": round(float(np.mean((f_true >= f_lo) & (f_true <= f_hi))), 4),
                    "median_width_stops": round(float(np.median(width)), 3),
                    "confident_half": half(sure), "uncertain_half": half(~sure)}
            signed = np.log2(f_pred) - np.log2(f_true)
            metrics["bias_by_true_range_stops"] = {b: round(float(np.median(signed[y == k])), 3)
                                                   for k, b in enumerate(BUCKET_NAMES) if (y == k).any()}
            majority = int(np.bincount(tr["y"], minlength=C).argmax())
            prior = {c: (int(np.argmax(p)) if sum(p) > 0 else majority) for c, p in config["type_prior"].items()}
            metrics["baseline_majority_bucket"] = cls_scores(y, np.full_like(y, majority), C)

            # Type-only baseline, done honestly: at test time we only have the image, so use the
            # type model's PREDICTED type, then the most common focal range for that type.
            type_ckpt = paths.MODELS / "type.pt"
            if type_ckpt.exists():
                tmodel, tcfg = load_checkpoint(type_ckpt, dev)
                tprob = predict_probs(tmodel, tcfg, te["image_path"], dev, args.batch_size)
                del tmodel
                pred_type = np.array([tcfg["classes"][i] for i in tprob.argmax(1)])
                out["type_pred"] = pred_type
                metrics["baseline_type_prior_predicted_type"] = cls_scores(
                    y, np.array([prior.get(c, majority) for c in pred_type]), C)
            else:
                print("(no models/type.pt - train --task type first for the predicted-type baseline)")
            has_t = te["type_label"].notna().to_numpy()
            if has_t.any():  # reference only: uses labels the model would not have in practice
                tp = te.loc[has_t, "type_label"].map(prior).to_numpy()
                metrics["baseline_type_prior_from_labels_oracle"] = cls_scores(y[has_t], tp, C)

            tl, cam = te["type_label"].astype(str).to_numpy(), te["camera_type"].to_numpy()
            metrics["model_by_type"] = {c: {**cls_scores(y[m], pred[m], C), **focal_extra(y[m], pred[m], stops[m])}
                                        for c in paths.TYPE_CLASSES if (m := tl == c).any()}
            metrics["model_by_camera_type"] = {c: {**cls_scores(y[m], pred[m], C), **focal_extra(y[m], pred[m], stops[m])}
                                               for c in pd.unique(cam) if (m := cam == c).any()}
            # Stereotype check: does accuracy collapse when the subject "suggests" the wrong lens?
            # (wide-angle portraits, telephoto landscapes). If so the model reads subjects, not optics.
            by_tr = {}
            for c in paths.TYPE_CLASSES:
                for rname, lo, hi in RANGES:
                    m = (tl == c) & (f_true >= lo) & (f_true < hi)
                    if m.any():
                        by_tr[f"{c} | {rname}"] = {**cls_scores(y[m], pred[m], C), **focal_extra(y[m], pred[m], stops[m])}
            metrics["model_by_type_and_range"] = by_tr
            metrics["stereotype_check"] = {
                k: by_tr[key] for k, key in [
                    ("portrait shot wide (<35mm)  [counter-stereotype]", "portrait | <35mm"),
                    ("portrait shot 70-134mm  [stereotype]", "portrait | 70-134mm"),
                    ("landscape shot >=135mm  [counter-stereotype]", "landscape | >=135mm"),
                    ("landscape shot <35mm  [stereotype]", "landscape | <35mm")] if key in by_tr}

        out.to_csv(paths.REPORTS / f"{name}_test_predictions.csv", index=False)
        viz.confusion_figure(cm, classes, f"{name}: test confusion (row = true class)",
                             paths.FIGURES / f"{name}_confusion.png")
        print(json.dumps({k: v for k, v in metrics.items() if k not in ("config", "history", "per_class",
                                                                          "confusion_matrix")}, indent=2))
    with open(paths.REPORTS / f"{name}_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
