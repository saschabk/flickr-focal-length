"""One photo's estimate as the prediction tool and the demo show it, and the camera's own focal length."""
import math

import numpy as np
import pytest

pytest.importorskip("torch")
from PIL import ExifTags, Image  # noqa: E402

from flickrfocal import focal_dist as fd  # noqa: E402
from flickrfocal.estimate import error_pct, estimate, exif_focal, soften  # noqa: E402

C = fd.centers(48)


def bump(mm: float, width: float = 0.25) -> np.ndarray:
    """A bell-shaped distribution over the bins, centred on `mm`."""
    p = np.exp(-0.5 * ((C - math.log2(mm)) / width) ** 2)
    return p / p.sum()


def cfg(**kw) -> dict:
    return {"bin_centers_log2": C.tolist(), **kw}


def test_estimate_reads_the_centre_and_a_range_around_it():
    e = estimate(cfg(), bump(50))
    assert e.mm == pytest.approx(50, rel=0.03)
    assert e.lo < 50 < e.hi
    assert e.ranges.sum() == pytest.approx(1)
    assert e.ranges.argmax() == 2  # standard, 35-69 mm
    assert e.confidence is None and e.text() == f"~50mm (35mm-equivalent), 80% range {e.lo:.0f}-{e.hi:.0f}mm"


def test_temperature_widens_the_range_but_keeps_the_estimate():
    sharp, soft = estimate(cfg(), bump(200)), estimate(cfg(temperature=2.0), bump(200))
    assert soft.mm == sharp.mm  # the estimate always comes from the raw distribution
    assert soft.lo < sharp.lo and soft.hi > sharp.hi
    assert soft.probs.sum() == pytest.approx(1) and soft.ranges_calibrated.sum() == pytest.approx(1)


def test_confidence_word_follows_the_width_cut_offs():
    c = cfg(width_cuts=[0.5, 0.6], conf_error_pct=[5.0, 13.0, 27.0])
    narrow, wide = estimate(c, bump(50, 0.1)), estimate(c, bump(50, 0.6))
    assert (narrow.confidence, narrow.typical_error_pct) == ("confident", 5.0)
    assert (wide.confidence, wide.typical_error_pct) == ("unsure", 27.0)
    assert narrow.text().endswith("(confident: photos like this are typically 5% off)")


def test_soften_with_temperature_one_changes_nothing():
    p = np.stack([bump(35), bump(400)])
    assert np.allclose(soften(p, 1.0), p)
    assert np.allclose(soften(p, 3.0).sum(1), 1)


def test_error_pct_is_symmetric_in_stops():
    assert error_pct(50, 50) == 0
    assert error_pct(100, 50) == pytest.approx(100)
    assert error_pct(25, 50) == pytest.approx(100)


def save_jpeg(path, focal=None, focal35=None):
    ex = Image.Exif()
    ifd = ex.get_ifd(ExifTags.IFD.Exif)
    if focal is not None:
        ifd[ExifTags.Base.FocalLength] = focal
    if focal35 is not None:
        ifd[ExifTags.Base.FocalLengthIn35mmFilm] = focal35
    Image.new("RGB", (60, 40), (120, 110, 100)).save(path, exif=ex)
    return path


def test_exif_focal_reads_both_values(tmp_path):
    assert exif_focal(save_jpeg(tmp_path / "a.jpg", 6.1, 28)) == (pytest.approx(6.1), 28.0)
    assert exif_focal(save_jpeg(tmp_path / "b.jpg", 50.0)) == (50.0, None)
    assert exif_focal(save_jpeg(tmp_path / "c.jpg", 4.3, 0)) == (pytest.approx(4.3), None)  # 0 means unknown


def test_exif_focal_without_metadata_or_image(tmp_path):
    assert exif_focal(save_jpeg(tmp_path / "plain.jpg")) == (None, None)
    (tmp_path / "notes.txt").write_text("not a photo")
    assert exif_focal(tmp_path / "notes.txt") == (None, None)
