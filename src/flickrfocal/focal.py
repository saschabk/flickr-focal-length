"""Focal-length parsing, 35mm-equivalent buckets and aspect-ratio checks."""
from __future__ import annotations

import math
import re

import numpy as np

# Buckets in 35mm-equivalent millimetres, half-open [lo, hi).
FOCAL_BUCKETS: list[tuple[str, float, float]] = [
    ("ultra-wide", 0, 24),
    ("wide", 24, 35),
    ("standard", 35, 70),
    ("short tele", 70, 135),
    ("telephoto", 135, 300),
    ("super-tele", 300, math.inf),
]
BUCKET_NAMES = [b[0] for b in FOCAL_BUCKETS]
BUCKET_LABELS = [
    "Ultra-wide (<24mm)",
    "Wide (24-34mm)",
    "Standard (35-69mm)",
    "Short tele (70-134mm)",
    "Telephoto (135-299mm)",
    "Super-tele (300mm+)",
]
_EDGES = np.array([b[1] for b in FOCAL_BUCKETS[1:]], dtype=float)

_MM_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*mm", re.I)


def parse_mm(value) -> float:
    """'50.0 mm' -> 50.0 ; anything unparsable or <= 0 -> nan."""
    if value is None:
        return math.nan
    m = _MM_RE.search(str(value))
    if not m:
        return math.nan
    v = float(m.group(1))
    return v if v > 0 else math.nan


def bucket_index(f35) -> np.ndarray:
    """Vectorised bucket index for 35mm-equivalent focal lengths (nan -> -1)."""
    f = np.asarray(f35, dtype=float)
    idx = np.digitize(f, _EDGES, right=False)
    return np.where(np.isnan(f), -1, idx)


# Common full-frame sensor aspect ratios (long side / short side).
STANDARD_ASPECTS = (1.0, 4 / 3, 3 / 2, 16 / 9, 5 / 4, 7 / 5)


def is_standard_aspect(w, h, tol: float = 0.015) -> np.ndarray:
    """True if the image looks uncropped (matches a native sensor aspect ratio).

    Heavily cropped photos have a narrower field of view than their EXIF focal
    length implies, which poisons focal-length training data.
    """
    w = np.asarray(w, dtype=float)
    h = np.asarray(h, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.maximum(w, h) / np.minimum(w, h)
    ok = np.zeros_like(r, dtype=bool)
    for a in STANDARD_ASPECTS:
        ok |= np.abs(r / a - 1) <= tol
    return ok


def squarer_than_native(df, tol: float = 0.015) -> np.ndarray:
    """True if a photo is squarer than its camera's sensor (so its long side was cropped).

    Cameras shoot 3:2 or 4:3. A 1:1, 5:4 or 7:5 photo - or a 4:3 photo from a 3:2 camera - has
    lost part of its width, so it can look longer than its EXIF focal length says. Wider photos
    (16:9) only lose the top and bottom and keep their full long side. The native shape is the
    more common of 3:2 / 4:3 among the downloaded photos of that camera model (at least 5);
    rarer models use 3:2 for interchangeable-lens cameras and 4:3 for everything else
    (and for Olympus / Panasonic, whose interchangeable-lens cameras are mostly 4:3).
    """
    w, h = df["width"].to_numpy(float), df["height"].to_numpy(float)
    r = np.maximum(w, h) / np.minimum(w, h)
    is32, is43 = np.abs(r / 1.5 - 1) <= tol, np.abs(r / (4 / 3) - 1) <= tol
    g = df.assign(_a=is32, _b=is43).groupby(["make", "model"], dropna=False)[["_a", "_b"]].transform("sum")
    a, b = g["_a"].to_numpy(), g["_b"].to_numpy()
    fallback = np.where(df["camera_type"].eq("ilc") & ~df["brand"].isin(["olympus", "panasonic"]), 1.5, 4 / 3)
    native = np.where(a + b >= 5, np.where(a >= b, 1.5, 4 / 3), fallback)
    return r < native * (1 - tol)
