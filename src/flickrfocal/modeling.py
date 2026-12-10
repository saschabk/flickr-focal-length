"""Image model, transforms and dataset shared by training, labeling and prediction."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms as T

from flickrfocal import paths


class Letterbox:
    """Resize the longest side to `size` and pad to a square.

    Unlike center-cropping, this keeps the *entire* field of view - essential for
    focal-length estimation, where cropping literally changes the answer.
    """

    def __init__(self, size: int, fill=(124, 116, 104)):
        self.size, self.fill = size, fill

    def __call__(self, im: Image.Image) -> Image.Image:
        w, h = im.size
        s = self.size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im = im.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(im, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


class RandomCropFraction:
    """Aspect-preserving random crop covering lo..hi of each side (image-type task only)."""

    def __init__(self, lo: float = 0.7, hi: float = 1.0):
        self.lo, self.hi = lo, hi

    def __call__(self, im: Image.Image) -> Image.Image:
        f = random.uniform(self.lo, self.hi)
        w, h = im.size
        cw, ch = max(1, int(w * f)), max(1, int(h * f))
        x, y = random.randint(0, w - cw), random.randint(0, h - ch)
        return im.crop((x, y, x + cw, y + ch))


def build_transforms(task: str, train: bool, size: int, mean, std):
    tail = [T.ToTensor(), T.Normalize(mean, std)]
    if not train:
        return T.Compose([Letterbox(size), *tail])
    aug = [T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2, 0.02)]
    if task == "type":
        return T.Compose([RandomCropFraction(0.7, 1.0), Letterbox(size), *aug, *tail])
    # focal: NO crops / zooms - they would change the apparent focal length
    return T.Compose([Letterbox(size), *aug, *tail])


class ImageTable(torch.utils.data.Dataset):
    def __init__(self, image_paths, y_cls, y_reg=None, transform=None, root: Path = paths.ROOT):
        self.paths = list(image_paths)
        self.y_cls = torch.as_tensor(list(y_cls), dtype=torch.long)
        self.y_reg = torch.as_tensor(np.asarray(y_reg), dtype=torch.float32) if y_reg is not None \
            else torch.zeros(len(self.paths))
        self.transform, self.root = transform, root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.paths[i]) as im:
            x = self.transform(im.convert("RGB"))
        return x, self.y_cls[i], self.y_reg[i]


class Net(nn.Module):
    """timm backbone + classification head (+ optional log-focal regression head)."""

    def __init__(self, arch: str, n_classes: int, regression: bool = False,
                 pretrained: bool = True, drop: float = 0.2, img_size: int | None = None, drop_path: float = 0.0):
        super().__init__()
        kw = {"img_size": img_size} if arch.startswith(("vit_", "eva")) and img_size else {}
        if drop_path:
            kw["drop_path_rate"] = drop_path
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0, **kw)
        d = self.backbone.num_features
        self.drop = nn.Dropout(drop)
        self.cls = nn.Linear(d, n_classes)
        self.reg = nn.Linear(d, 1) if regression else None

    def forward(self, x):
        f = self.drop(self.backbone(x))
        return self.cls(f), (self.reg(f).squeeze(1) if self.reg is not None else None)


def open_upright(path) -> Image.Image:
    """Open a photo as RGB, applying the EXIF rotation flag (phone originals are often stored sideways).

    Downloaded Flickr copies are already upright, so this only matters for your own files.
    """
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def norm_stats(model: Net):
    cfg = timm.data.resolve_model_data_config(model.backbone)
    return list(cfg["mean"]), list(cfg["std"])


def predict_probs(model: Net, cfg: dict, image_paths, device, batch_size: int = 64, workers: int = 0,
                  flip: bool = False):
    """Class probabilities for a list of image paths (relative to the project root).

    flip=True averages the log-probabilities of the photo and its mirror image.
    """
    image_paths = list(image_paths)
    tf = build_transforms(cfg["task"], False, cfg["img_size"], cfg["mean"], cfg["std"])
    dl = torch.utils.data.DataLoader(ImageTable(image_paths, [0] * len(image_paths), None, tf),
                                     batch_size=batch_size, num_workers=workers)
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device) == "cuda"):
        for x, _, _ in dl:
            x = x.to(device)
            lp = model(x)[0].float().log_softmax(1)
            if flip:
                lp = (lp + model(x.flip(3))[0].float().log_softmax(1)) / 2
            out.append(lp.softmax(1).cpu())
    return torch.cat(out).numpy() if out else None


@torch.no_grad()
def predict_image(model: Net, cfg: dict, im: Image.Image, device):
    """-> (class probabilities, regression output or None) for one PIL image.

    Averages with the mirror image if the model was calibrated that way (cfg["flip"]).
    """
    tf = build_transforms(cfg["task"], False, cfg["img_size"], cfg["mean"], cfg["std"])
    x = tf(im).unsqueeze(0).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device) == "cuda"):
        logits, reg = model(x)
        lp = logits.float().log_softmax(1)
        if cfg.get("flip"):
            lp = (lp + model(x.flip(3))[0].float().log_softmax(1)) / 2
    return lp.softmax(1)[0].cpu().numpy(), (None if reg is None else float(reg[0]))


def _net_for(cfg: dict) -> Net:
    return Net(cfg["arch"], cfg.get("n_outputs") or len(cfg["classes"]), regression=cfg.get("regression", False),
               pretrained=False, img_size=cfg.get("img_size"))


def load_checkpoint(path: Path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = _net_for(cfg)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cfg


def load_model(path, device="cpu"):
    """A .pt checkpoint, or a folder holding config.json + model.safetensors (the published format, scripts/22)."""
    path = Path(path)
    if not path.is_dir():
        return load_checkpoint(path, device)
    import json

    from safetensors.torch import load_file
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    model = _net_for(cfg)
    model.load_state_dict(load_file(str(path / "model.safetensors")))
    return model.to(device).eval(), cfg
