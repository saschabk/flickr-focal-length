"""Frozen image embeddings (CLIP ViT-L/14 + DINOv2 ViT-B/14), cached in data/processed/emb_*.npz.

Used by the teacher (scripts/11_train_teacher.py) and the method comparison (09).
Only images missing from the cache are computed, so re-runs after new downloads are cheap.
"""
import numpy as np
import open_clip
import pandas as pd
import timm
import torch
from PIL import Image
from torchvision import transforms as T
from tqdm import tqdm

from flickrfocal import paths
from flickrfocal.modeling import Letterbox

CLIP_ARCH, CLIP_TAG = "ViT-L-14", "datacomp_xl_s13b_b90k"
DINO_ARCH = "vit_base_patch14_dinov2.lvd142m"


class Views(torch.utils.data.Dataset):
    def __init__(self, rel, tfs):
        self.rel, self.tfs = list(rel), tfs

    def __len__(self):
        return len(self.rel)

    def __getitem__(self, i):
        with Image.open(paths.ROOT / self.rel[i]) as im:
            im = im.convert("RGB")
            return tuple(tf(im) for tf in self.tfs)


class LetterboxThen:
    """Letterbox, then apply another transform (picklable for Windows DataLoader workers)."""

    def __init__(self, tf, size):
        self.tf, self.lb = tf, Letterbox(size)

    def __call__(self, im):
        return self.tf(self.lb(im))


def cached(name: str, df: pd.DataFrame, compute) -> dict:
    """Load {key: array[n, d]} aligned to df.flickr_id, computing only missing rows."""
    f = paths.PROCESSED / f"emb_{name}.npz"
    have = dict(np.load(f)) if f.exists() else {}
    ids = df["flickr_id"].to_numpy()
    known = pd.Index(have["ids"]) if have else pd.Index([])
    missing = df[~df["flickr_id"].isin(known)]
    if len(missing):
        new = compute(missing)
        new["ids"] = missing["flickr_id"].to_numpy()
        have = new if not have else {k: np.concatenate([have[k], new[k]]) for k in new}
        np.savez(f, **have)
    pos = pd.Index(have["ids"]).get_indexer(ids)
    return {k: v[pos] for k, v in have.items() if k != "ids"}


def clip_model(dev):
    model, _, pre = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=CLIP_TAG, device=dev)
    return model.eval(), pre, open_clip.get_tokenizer(CLIP_ARCH)


def embed_clip(df, dev="cuda", bs=64, workers=4):
    def compute(d):
        model, pre, _ = clip_model(dev)
        size = model.visual.image_size
        size = size[0] if isinstance(size, (tuple, list)) else size
        dl = torch.utils.data.DataLoader(Views(d["image_path"], [pre, LetterboxThen(pre, size)]),
                                         batch_size=bs, num_workers=workers)
        A, B = [], []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            for a, b in tqdm(dl, desc="CLIP", unit="batch"):
                A.append(torch.nn.functional.normalize(model.encode_image(a.to(dev)).float(), dim=-1).cpu())
                B.append(torch.nn.functional.normalize(model.encode_image(b.to(dev)).float(), dim=-1).cpu())
        return {"center": torch.cat(A).numpy().astype(np.float16), "letterbox": torch.cat(B).numpy().astype(np.float16)}
    return cached("clip", df, compute)


def embed_dino(df, dev="cuda", bs=64, workers=4):
    def compute(d):
        m = timm.create_model(DINO_ARCH, pretrained=True, num_classes=0, img_size=224).to(dev).eval()
        cfg = timm.data.resolve_model_data_config(m)
        tf = T.Compose([Letterbox(224), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])
        dl = torch.utils.data.DataLoader(Views(d["image_path"], [tf]), batch_size=bs, num_workers=workers)
        out = []
        with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
            for (x,) in tqdm(dl, desc="DINOv2", unit="batch"):
                out.append(m(x.to(dev)).float().cpu())
        return {"letterbox": torch.cat(out).numpy().astype(np.float16)}
    return cached("dinov2", df, compute)


def type_features(df, dev="cuda", bs=64, workers=4) -> np.ndarray:
    """CLIP (letterbox + center) + DINOv2 features: the best input for the type teacher."""
    ec, ed = embed_clip(df, dev, bs, workers), embed_dino(df, dev, bs, workers)
    return np.hstack([ec["letterbox"], ec["center"], ed["letterbox"]]).astype(np.float32)
