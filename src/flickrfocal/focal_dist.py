"""Focal length as a probability distribution over log-spaced bins.

Instead of one number (which a regression loss pulls toward the middle of the data),
the model outputs probabilities for ~48 bins from 8 mm to 2000 mm (35mm-equivalent,
~12% apart). Training targets are soft: a narrow Gaussian around the true value in
log2 space, so neighbouring bins are "almost right" rather than plain wrong.
From the distribution we read a median estimate, an 80% interval and the six-range
probabilities - and a wide interval means "the photo doesn't reveal it".
"""
import numpy as np
import torch

from flickrfocal.focal import bucket_index

LOG2_LO, LOG2_HI = float(np.log2(8.0)), float(np.log2(2000.0))


def centers(n_bins: int) -> np.ndarray:
    """Bin centres in log2(mm)."""
    return np.linspace(LOG2_LO, LOG2_HI, n_bins)


def soft_targets(log2_f: torch.Tensor, c: torch.Tensor, sigma: float) -> torch.Tensor:
    d = (log2_f[:, None] - c[None, :]) / sigma
    t = torch.exp(-0.5 * d * d)
    return t / t.sum(1, keepdim=True).clamp_min(1e-12)


def bucket_matrix(c: np.ndarray) -> np.ndarray:
    """(n_bins, 6) 0/1 matrix: which of the six focal ranges each bin belongs to."""
    idx = bucket_index(2.0 ** c)
    m = np.zeros((len(c), 6))
    m[np.arange(len(c)), idx] = 1.0
    return m


def quantiles_log2(probs: np.ndarray, c: np.ndarray, qs=(0.1, 0.5, 0.9)) -> np.ndarray:
    """Quantiles in log2(mm); each bin's mass is spread uniformly over its width."""
    h = c[1] - c[0]
    cdf = np.cumsum(probs, 1)
    rows = np.arange(len(probs))
    out = []
    for q in qs:
        j = np.minimum((cdf < q).sum(1), len(c) - 1)
        prev = np.where(j > 0, cdf[rows, np.maximum(j - 1, 0)], 0.0)
        pos = np.clip((q - prev) / np.maximum(probs[rows, j], 1e-12), 0.0, 1.0)
        out.append(c[j] - h / 2 + pos * h)
    return np.stack(out, 1)


def summarize(probs: np.ndarray, c: np.ndarray):
    """-> (six-range probabilities, median mm, 10th-percentile mm, 90th-percentile mm)."""
    q = quantiles_log2(probs, c, (0.1, 0.5, 0.9))
    return probs @ bucket_matrix(c), 2.0 ** q[:, 1], 2.0 ** q[:, 0], 2.0 ** q[:, 2]
