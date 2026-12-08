"""Focal-length parsing, the six focal ranges and the crop checks on image shape."""
import math

import numpy as np
import pandas as pd
import pytest

from flickrfocal import focal


@pytest.mark.parametrize("value, mm", [
    ("50.0 mm", 50.0), ("4.2mm", 4.2), ("18 MM", 18.0), (" 105 mm ", 105.0),
])
def test_parse_mm(value, mm):
    assert focal.parse_mm(value) == mm


@pytest.mark.parametrize("value", ["0 mm", "", None, "f/2.8", 35, "mm"])
def test_parse_mm_rejects(value):
    assert math.isnan(focal.parse_mm(value))


def test_bucket_edges():
    f = [8, 23.9, 24, 34.9, 35, 69.9, 70, 134.9, 135, 299, 300, 2000, np.nan]
    assert focal.bucket_index(f).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, -1]
    assert len(focal.BUCKET_NAMES) == len(focal.BUCKET_LABELS) == 6


def test_standard_aspect():
    w = [6000, 4000, 4000, 1920, 1000, 1400, 1000]   # 3:2, 2:3, 4:3, 16:9, 1:1, 7:5, cropped
    h = [4000, 6000, 3000, 1080, 1000, 1000, 620]
    assert focal.is_standard_aspect(w, h).tolist() == [True, True, True, True, True, True, False]


def test_squarer_than_native():
    rows = [("Canon", "EOS 5D", "ilc", "canon", 6000, 4000)] * 5 + [
        ("Canon", "EOS 5D", "ilc", "canon", 4000, 3000),   # 4:3 from a 3:2 camera: cropped
        ("Canon", "EOS 5D", "ilc", "canon", 1000, 1000),   # square: cropped
        ("Canon", "EOS 5D", "ilc", "canon", 1920, 1080),   # 16:9 keeps the full width
        ("OLYMPUS", "E-M10", "ilc", "olympus", 4000, 3000),  # few photos: Olympus falls back to 4:3
        ("Fuji", "X100", "ilc", "fujifilm", 4000, 3000),     # few photos: other cameras fall back to 3:2
    ]
    df = pd.DataFrame(rows, columns=["make", "model", "camera_type", "brand", "width", "height"])
    assert focal.squarer_than_native(df).tolist() == [False] * 5 + [True, True, False, False, True]
