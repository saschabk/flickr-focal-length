"""Turn a range model's output for one photo into an estimate people can read.

Shared by scripts/07_predict.py and the demo app (demo/app.py), so both say the same thing:
  * the estimate is the median of the RAW distribution (sharper);
  * the 80% range comes from the CALIBRATED distribution (softened by the temperature that
    13_calibrate_focal.py picked, so it really holds the truth about 80% of the time);
  * the confidence word comes from the raw range width, cut into thirds of the validation photos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import ExifTags, Image

from flickrfocal import focal_dist as fd

CONFIDENCE_WORDS = ("confident", "moderately sure", "unsure")


def soften(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Divide the log-probabilities by the temperature and renormalise (rows of `probs`)."""
    z = np.log(np.clip(probs, 1e-12, 1)) / temperature
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


@dataclass
class FocalEstimate:
    mm: float                         # estimate, 35mm-equivalent
    lo: float                         # 80% range, 35mm-equivalent
    hi: float
    ranges: np.ndarray                # six-range probabilities of the raw distribution (as in the benchmark)
    probs: np.ndarray                 # calibrated probability of each bin
    centers_log2: np.ndarray          # bin centres, log2(mm)
    confidence: str | None = None     # "confident" / "moderately sure" / "unsure"
    typical_error_pct: float | None = None  # median error of validation photos with that confidence

    @property
    def ranges_calibrated(self) -> np.ndarray:
        """Six-range probabilities of the calibrated distribution (what a chart of `probs` shows)."""
        return self.probs @ fd.bucket_matrix(self.centers_log2)

    def text(self) -> str:
        s = f"~{self.mm:.0f}mm (35mm-equivalent), 80% range {self.lo:.0f}-{self.hi:.0f}mm"
        if self.confidence:
            s += f" ({self.confidence}: photos like this are typically {self.typical_error_pct:.0f}% off)"
        return s


def estimate(cfg: dict, probs: np.ndarray) -> FocalEstimate:
    """Estimate for one photo from a range model's bin probabilities (cfg = the checkpoint's config)."""
    c = np.array(cfg["bin_centers_log2"])
    raw = np.asarray(probs, dtype=float)[None]
    six, med, lo_r, hi_r = fd.summarize(raw, c)
    cal = soften(raw, cfg.get("temperature", 1.0))
    _, _, lo, hi = fd.summarize(cal, c)
    e = FocalEstimate(float(med[0]), float(lo[0]), float(hi[0]), six[0], cal[0], c)
    cuts = cfg.get("width_cuts")  # thirds of the validation photos (13_calibrate_focal.py)
    if cuts:
        width = float(np.log2(hi_r[0] / lo_r[0]))
        k = 0 if width <= cuts[0] else (1 if width <= cuts[1] else 2)
        e.confidence, e.typical_error_pct = CONFIDENCE_WORDS[k], float(cfg["conf_error_pct"][k])
    return e


def error_pct(estimate_mm: float, true_mm: float) -> float:
    """How far off an estimate is, as the report measures it: 2**|log2(estimate / truth)| - 1, in %."""
    return (2 ** abs(math.log2(estimate_mm / true_mm)) - 1) * 100


def exif_focal(path) -> tuple[float | None, float | None]:
    """(focal length, 35mm-equivalent focal length) in mm as the camera recorded them; None if missing."""
    try:
        with Image.open(path) as im:
            ex = im.getexif().get_ifd(ExifTags.IFD.Exif)
    except (OSError, ValueError):
        return None, None

    def mm(tag):
        try:
            v = float(ex.get(tag) or 0)
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        return v if math.isfinite(v) and v > 0 else None

    return mm(ExifTags.Base.FocalLength), mm(ExifTags.Base.FocalLengthIn35mmFilm)
