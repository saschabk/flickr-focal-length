"""Step 3 - bootstrap image-type labels with zero-shot CLIP.

Each downloaded image is embedded twice (CLIP center crop + full letterboxed
frame, so people at the edges are not cropped away), compared against the
prompt sets in src/flickrfocal/labeling.py, and given probabilities for
portrait / landscape / mix / other.

Output: data/labels/pseudo_labels.parquet  (only new images are processed on re-runs)

Run:  python scripts/03_pseudo_label.py
      python scripts/03_pseudo_label.py --model ViT-B-16 --pretrained datacomp_xl_s13b_b90k   # lighter
"""
import argparse

import numpy as np
import open_clip
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from flickrfocal import data, paths
from flickrfocal.labeling import PROMPTS
from flickrfocal.modeling import Letterbox


class TwoViews(torch.utils.data.Dataset):
    def __init__(self, rel_paths, preprocess, size):
        self.p, self.pre, self.lb = list(rel_paths), preprocess, Letterbox(size)

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(paths.ROOT / self.p[i]) as im:
            im = im.convert("RGB")
            return self.pre(im), self.pre(self.lb(im))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ViT-L-14")
    ap.add_argument("--pretrained", default="datacomp_xl_s13b_b90k")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--redo", action="store_true", help="relabel everything (e.g. after editing prompts)")
    args = ap.parse_args()
    paths.ensure_dirs()

    imgs = data.downloaded()
    existing = None
    if paths.PSEUDO_LABELS.exists() and not args.redo:
        existing = pd.read_parquet(paths.PSEUDO_LABELS)
        imgs = imgs[~imgs["flickr_id"].isin(existing["flickr_id"])]
    print(f"images to label: {len(imgs):,}")
    if imgs.empty:
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=dev)
    model.eval()
    tok = open_clip.get_tokenizer(args.model)
    size = model.visual.image_size
    size = size[0] if isinstance(size, (tuple, list)) else size
    classes = paths.TYPE_CLASSES

    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        text = []
        for c in classes:
            t = model.encode_text(tok(PROMPTS[c]).to(dev)).float()
            t = torch.nn.functional.normalize(t, dim=-1).mean(0)
            text.append(torch.nn.functional.normalize(t, dim=0))
        text = torch.stack(text)  # (C, D)
        scale = model.logit_scale.exp().float()

        dl = torch.utils.data.DataLoader(TwoViews(imgs["image_path"], preprocess, size),
                                         batch_size=args.batch_size, num_workers=args.workers)
        probs = []
        for a, b in tqdm(dl, unit="batch"):
            fa = torch.nn.functional.normalize(model.encode_image(a.to(dev)).float(), dim=-1)
            fb = torch.nn.functional.normalize(model.encode_image(b.to(dev)).float(), dim=-1)
            f = torch.nn.functional.normalize(fa + fb, dim=-1)
            probs.append((scale * f @ text.T).softmax(-1).cpu().numpy())
    P = np.concatenate(probs)

    out = pd.DataFrame({"flickr_id": imgs["flickr_id"].to_numpy()})
    for j, c in enumerate(classes):
        out[f"p_{c}"] = P[:, j].round(4)
    out["pseudo_label"] = [classes[j] for j in P.argmax(1)]
    srt = np.sort(P, axis=1)
    out["pseudo_conf"] = srt[:, -1].round(4)
    out["pseudo_margin"] = (srt[:, -1] - srt[:, -2]).round(4)
    out["clip_model"] = f"{args.model}/{args.pretrained}"
    if existing is not None:
        out = pd.concat([existing, out], ignore_index=True)
    out.to_parquet(paths.PSEUDO_LABELS, index=False)
    print(out["pseudo_label"].value_counts().to_string())
    print(f"wrote {paths.PSEUDO_LABELS}")


if __name__ == "__main__":
    main()
