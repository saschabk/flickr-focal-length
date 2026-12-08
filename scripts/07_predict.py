"""Step 7 - run your trained models on any image(s).

Prints the image type, the focal-length estimate in mm with its 80% range and how sure the
model is, the most likely range and - for comparison - what the image type alone would suggest.

Run:  python scripts/07_predict.py path/to/photo.jpg [more.jpg ...]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from flickrfocal import focal_dist as fd
from flickrfocal import paths
from flickrfocal.focal import BUCKET_LABELS
from flickrfocal.modeling import build_transforms, load_checkpoint, open_upright

# newest first: Phase C (DINOv2, corrected labels) > Phase B > Phase A > original
FOCAL_MODELS = ["focal_dino", "focal_dist_s384_b", "focal_dist_s384", "focal"]


@torch.no_grad()
def run(model, cfg, im, dev):
    """-> (class probabilities, regression output or None); averages with the mirror image if the model was tuned so."""
    tf = build_transforms(cfg["task"], False, cfg["img_size"], cfg["mean"], cfg["std"])
    x = tf(im).unsqueeze(0).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(dev) == "cuda"):
        logits, reg = model(x)
        lp = logits.float().log_softmax(1)
        if cfg.get("flip"):
            lp = (lp + model(x.flip(3))[0].float().log_softmax(1)) / 2
    return lp.softmax(1)[0].cpu().numpy(), (None if reg is None else float(reg[0]))


def describe_focal(cfg, probs, reg) -> tuple[str, np.ndarray]:
    """One line about the focal length, and the six range probabilities."""
    if cfg.get("head") != "dist":  # the original one-number model
        mm = 2 ** (reg * cfg["f35_log2_sd"] + cfg["f35_log2_mu"])
        return f"~{mm:.0f}mm (35mm-equivalent)", probs
    c = np.array(cfg["bin_centers_log2"])
    raw = probs[None].astype(float)
    six, med, lo_r, hi_r = fd.summarize(raw, c)                  # estimate + confidence: raw distribution
    logp = np.log(np.clip(raw, 1e-12, 1)) / cfg.get("temperature", 1.0)
    soft = np.exp(logp - logp.max(1, keepdims=True))
    _, _, lo, hi = fd.summarize(soft / soft.sum(1, keepdims=True), c)  # honest 80% range: calibrated
    text = f"~{med[0]:.0f}mm (35mm-equivalent), 80% range {lo[0]:.0f}-{hi[0]:.0f}mm"
    cuts = cfg.get("width_cuts")  # thirds of the validation photos (13_calibrate_focal.py)
    if cuts:
        width = float(np.log2(hi_r[0] / lo_r[0]))
        k = 0 if width <= cuts[0] else (1 if width <= cuts[1] else 2)
        text += f" ({('confident', 'moderately sure', 'unsure')[k]}: photos like this are typically " \
                f"{cfg['conf_error_pct'][k]:.0f}% off)"
    return text, six[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--type-model", default=str(paths.MODELS / "type.pt"))
    best = next((p for n in FOCAL_MODELS if (p := paths.MODELS / f"{n}.pt").exists()), paths.MODELS / "focal.pt")
    ap.add_argument("--focal-model", default=str(best))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tm = load_checkpoint(args.type_model, dev) if Path(args.type_model).exists() else None
    fm = load_checkpoint(args.focal_model, dev) if Path(args.focal_model).exists() else None
    if not (tm or fm):
        raise SystemExit("No models found - train with scripts/05_train.py first.")

    for path in args.images:
        im = open_upright(path)
        print(f"\n{path}")
        top_type = None
        if tm:
            probs, _ = run(*tm, im, dev)
            ranked = sorted(zip(tm[1]["classes"], probs), key=lambda x: -x[1])
            top_type = ranked[0][0]
            print("  type:  " + "   ".join(f"{c} {q:.0%}" for c, q in ranked))
        if fm:
            model, cfg = fm
            text, six = describe_focal(cfg, *run(model, cfg, im, dev))
            ranked = sorted(zip(BUCKET_LABELS, six), key=lambda x: -x[1])
            print(f"  focal: {text}")
            print("         ranges: " + "   ".join(f"{c} {q:.0%}" for c, q in ranked[:3]))
            prior = cfg.get("type_prior", {}).get(top_type) if top_type else None
            if prior and sum(prior) > 0:
                j = max(range(len(prior)), key=prior.__getitem__)
                print(f"  type-only guess: the most common range for a {top_type} is {BUCKET_LABELS[j]} ({prior[j]:.0%} of them)")
    print("\nNote: cropped photos and digital zoom look 'longer' than the focal length the camera records.")


if __name__ == "__main__":
    main()
