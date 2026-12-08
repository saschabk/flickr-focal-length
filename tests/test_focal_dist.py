"""The focal model's output: a probability distribution over 48 log-spaced bins from 8 to 2000 mm."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from flickrfocal import focal_dist as fd  # noqa: E402

N = 48
C = fd.centers(N)


def test_centers_span_8_to_2000_mm():
    assert len(C) == N
    assert 2 ** C[0] == pytest.approx(8) and 2 ** C[-1] == pytest.approx(2000)
    assert np.allclose(np.diff(C), C[1] - C[0])          # evenly spaced in log2


def test_bucket_matrix_assigns_each_bin_once_in_order():
    m = fd.bucket_matrix(C)
    assert m.shape == (N, 6) and (m.sum(1) == 1).all()
    assert (np.diff(m.argmax(1)) >= 0).all()             # ranges follow the bins in order


def test_soft_targets_peak_at_the_true_value():
    true_mm = torch.tensor([24.0, 50.0, 400.0])
    t = fd.soft_targets(torch.log2(true_mm), torch.tensor(C, dtype=torch.float32), sigma=0.25)
    assert torch.allclose(t.sum(1), torch.ones(3))
    nearest = np.abs(C[None, :] - np.log2(true_mm.numpy())[:, None]).argmin(1)
    assert t.argmax(1).tolist() == nearest.tolist()


def test_summarize_one_bin():
    j = int(np.abs(C - np.log2(50)).argmin())
    p = np.zeros((1, N))
    p[0, j] = 1.0
    ranges, med, lo, hi = fd.summarize(p, C)
    h = C[1] - C[0]
    assert 2 ** (C[j] - h / 2) <= lo[0] < med[0] < hi[0] <= 2 ** (C[j] + h / 2)
    assert ranges[0].tolist() == [0, 0, 1, 0, 0, 0]       # all mass in "standard"


def test_summarize_uniform():
    p = np.full((1, N), 1 / N)
    ranges, med, lo, hi = fd.summarize(p, C)
    assert ranges.sum() == pytest.approx(1)
    assert med[0] == pytest.approx(np.sqrt(8 * 2000), rel=0.01)  # the middle in log space
    assert lo[0] < med[0] < hi[0]
