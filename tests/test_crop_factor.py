"""Crop-factor resolution: brand and model parsing, phone detection, and resolve() on tiny camera databases."""
import math

import pandas as pd
import pytest

from flickrfocal import crop_factor as cf
from flickrfocal import paths

LENSFUN_XML = """<lensdatabase version="2">
  <camera><maker>Canon</maker><model>Canon EOS 5D</model><cropfactor>1.0</cropfactor></camera>
  <camera><maker>Nikon Corporation</maker><model>Nikon D7000</model><cropfactor>1.523</cropfactor></camera>
</lensdatabase>
"""
SENSOR_CSV = """CameraMaker,CameraModel,SensorWidth(mm),SensorHeight(mm)
Nikon,Coolpix 5700,8.8,6.6
Kodak,DX4330,5.76,4.29
"""


@pytest.mark.parametrize("make, brand", [
    ("NIKON CORPORATION", "nikon"), ("Canon", "canon"), ("FUJIFILM", "fujifilm"),
    ("OLYMPUS IMAGING CORP.", "olympus"), ("OM Digital Solutions", "olympus"),
    ("Konica Minolta Camera, Inc.", "minolta"), ("Hewlett-Packard", "hp"), ("Apple", "apple"),
    ("", ""), (None, ""), (float("nan"), ""), ("Acme Optics", "acme"),
])
def test_brand_of(make, brand):
    assert cf.brand_of(make) == brand


@pytest.mark.parametrize("model, key", [
    ("Canon EOS 5D Mark II", "eos5dmarkii"),
    ("DC210 Zoom (V05.00)", "dc210"),
    ("Cyber-shot DSC-RX100", "dscrx100"),
    ("E3700", "coolpix3700"),          # Nikon writes Coolpix models as E####
    ("COOLPIX 3700", "coolpix3700"),
])
def test_model_key(model, key):
    assert cf.model_key(model) == key


@pytest.mark.parametrize("make, model, phone", [
    ("Apple", "iPhone 12", True),
    ("Apple", "QuickTake 200", False),
    ("Google", "Pixel 7", True),
    ("samsung", "SM-G991B", True),
    ("SAMSUNG", "NX300", False),
    ("motorola", "moto g(7)", True),
    ("Sony", "D6503", True),           # Xperia model code
    ("SONY", "DSC-RX100", False),
    ("Canon", "Canon EOS 5D", False),
    ("NIKON CORPORATION", "COOLPIX P900", False),
    # Regression: Coolpix compacts named E#### were once taken for Xperia phones and given 26 mm
    # (3,633 photos). The Xperia rule must apply to Sony only.
    ("NIKON", "E5700", False),
    ("NIKON", "E995", False),
])
def test_is_phone(make, model, phone):
    assert cf.is_phone(make, model) is phone


def test_phone_table_main_camera():
    table = cf.load_phone_table(paths.PHONE_TABLE_CSV)
    assert cf._phone_main_eq("apple", "iPhone 15 Pro", table) == 24
    assert cf._phone_main_eq("apple", "iPhone 15", table) == 26
    assert cf._phone_main_eq("apple", "iPhone 7", table) == 28
    assert cf._phone_main_eq("samsung", "SM-G991B", table) == 26   # every other phone: 26 mm


@pytest.fixture
def camera_dbs(tmp_path):
    lensfun = tmp_path / "lensfun"
    lensfun.mkdir()
    (lensfun / "slr-test.xml").write_text(LENSFUN_XML, encoding="utf-8")
    sensor = tmp_path / "sensors.csv"
    sensor.write_text(SENSOR_CSV, encoding="utf-8")
    return lensfun, sensor


def _resolve(rows, camera_dbs, **kw):
    df = pd.DataFrame(rows, columns=["case", "make", "model", "focal_mm"])
    out = cf.resolve(df, camera_dbs[0], camera_dbs[1], paths.PHONE_TABLE_CSV, **kw)
    assert len(out) == len(df)
    return out.set_index("case")


def test_resolve_cameras(camera_dbs):
    out = _resolve([
        ("ff", "Canon", "Canon EOS 5D", 50.0),
        ("apsc", "NIKON CORPORATION", "NIKON D7000", 35.0),
        ("coolpix", "NIKON", "E5700", 8.9),
        ("unknown", "Acme", "X1", 10.0),
        ("too_long", "Canon", "Canon EOS 5D", 5000.0),
    ], camera_dbs)
    assert out.loc["ff", ["camera_type", "crop_source", "f35"]].tolist() == ["ilc", "lensfun", 50.0]
    assert out.loc["apsc", "f35"] == 53.3                       # 35 mm x 1.523
    # Regression: the Coolpix E5700 is a compact found through the sensor database, not a 26 mm phone
    assert out.loc["coolpix", ["camera_type", "crop_source"]].tolist() == ["compact", "sensor_db"]
    assert out.loc["coolpix", "f35"] == pytest.approx(35.0, abs=0.1)  # 8.9 mm x 43.27 / 11.0
    assert out.loc["unknown", "camera_type"] == "unknown" and math.isnan(out.loc["unknown", "f35"])
    assert math.isnan(out.loc["too_long", "f35"])               # outside 8-2000 mm


def test_resolve_iphone_modules(camera_dbs):
    out = _resolve([
        ("main1", "Apple", "iPhone 12", 4.2), ("main2", "Apple", "iPhone 12", 4.2), ("main3", "Apple", "iPhone 12", 4.2),
        ("ultrawide", "Apple", "iPhone 12", 1.55),
        ("front", "Apple", "iPhone 12", 2.71),
        ("pixel", "Google", "Pixel 7", 6.81),
    ], camera_dbs)
    assert out.loc["main1", ["camera_type", "phone_module", "f35"]].tolist() == ["phone", "main", 26.0]
    assert out.loc["ultrawide", ["phone_module", "f35"]].tolist() == ["ultrawide", 13.0]
    assert out.loc["front", "phone_module"] == "front" and math.isnan(out.loc["front", "f35"])  # selfies are left out
    assert out.loc["pixel", "f35"] == 26.0


def test_corrections_and_overrides(camera_dbs):
    out = _resolve([
        ("kodak", "EASTMAN KODAK COMPANY", "KODAK DX4330 DIGITAL CAMERA", 8.0),
        ("superzoom", "NIKON", "COOLPIX P900", 4.3),
    ], camera_dbs, overrides_csv=paths.CAMERA_OVERRIDES_CSV, corrections_csv=paths.CAMERA_CORRECTIONS_CSV)
    # the correction (checked against published specs) wins over the sensor database's entry
    assert out.loc["kodak", ["crop_source", "crop_factor", "f35"]].tolist() == ["correction", 4.75, 38.0]
    assert out.loc["superzoom", ["crop_source", "crop_factor", "f35"]].tolist() == ["override", 5.6, 24.1]
