"""Resolve a camera's crop factor so EXIF focal lengths become 35mm-equivalent.

FlickrExif stores the *physical* focal length (e.g. 4.2 mm on an iPhone), which
is meaningless across sensor sizes. Field of view - which is what an image can
actually reveal - depends on the 35mm-equivalent focal length:

    f35 = focal_mm * crop_factor,  crop_factor = 43.27 mm / sensor diagonal

Resolution order (the first that applies wins):
  1. smartphones (recognised by brand or model name): main-camera 35mm-equivalent
     from data/reference/phone_main_eq.csv, with the physical main-camera focal
     length taken as the most common value for that model in the data. Only Apple
     models are listed individually; EVERY OTHER PHONE IS ASSUMED TO BE 26mm, so
     phone labels are approximate. iPhone tele modules use Apple's published
     equivalent, and iPhone ultra-wides (13mm-equivalent) are recognised by their
     physical focal length. Selfie (front) cameras and non-Apple tele / ultra-wide
     modules are labeled but left unresolved (nan) instead of guessed; the EDA
     reports how many there are.
  2. data/reference/camera_corrections.csv: cameras whose database entry is wrong
     (checked against published specifications)
  3. lensfun camera DB, exact EXIF make+model (DSLR / mirrorless / many compacts)
  4. lensfun, normalised model key
  5. openMVG sensor-size DB (digicamdb), normalised model key (mostly compacts)
  6. data/reference/camera_overrides.csv: pattern rules for 1/2.3-inch superzooms

Digital zoom and cropping are invisible here: the EXIF focal length stays the same.
"""
from __future__ import annotations

import csv
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

FULL_FRAME_DIAGONAL = 43.27
APPLE_TELE_CROP = 8.5  # fallback for iPhone tele modules not in the table below
APPLE_TELE_EQ = [(5.9, 6.1, 52.0), (6.5, 6.7, 56.0), (7.4, 7.6, 65.0), (8.9, 9.1, 77.0),
                 (15.5, 15.8, 120.0)]  # (physical mm from, to, Apple's published 35mm-equivalent)
APPLE_ULTRAWIDE_EQ = 13.0  # iPhone 11+ ultra-wide: 1.54-1.57mm physical (2.22mm on 14 Pro and later)
_APPLE_48MP_PRO = re.compile(r"iphone 1[4-7] pro", re.I)  # ultra-wide is 2.22mm; front cams are ~2.69mm

_BRANDS = [  # (regex on lower-cased EXIF make, canonical brand)
    (r"canon", "canon"), (r"nikon", "nikon"), (r"sony", "sony"), (r"fuji", "fujifilm"),
    (r"olympus|om digital", "olympus"), (r"panasonic|lumix", "panasonic"), (r"kodak", "kodak"),
    (r"casio", "casio"), (r"pentax|asahi", "pentax"), (r"ricoh", "ricoh"), (r"samsung", "samsung"),
    (r"minolta", "minolta"), (r"leica", "leica"), (r"hewlett|^hp", "hp"), (r"apple", "apple"),
    (r"google", "google"), (r"huawei", "huawei"), (r"honor", "honor"), (r"xiaomi|redmi", "xiaomi"),
    (r"oneplus", "oneplus"), (r"motorola", "motorola"), (r"^lg|lg electronics", "lg"),
    (r"htc", "htc"), (r"oppo", "oppo"), (r"vivo", "vivo"), (r"realme", "realme"),
    (r"nokia|hmd global", "nokia"), (r"microsoft", "microsoft"), (r"sigma", "sigma"),
    (r"hasselblad", "hasselblad"), (r"gopro", "gopro"), (r"dji", "dji"), (r"sanyo", "sanyo"),
    (r"benq", "benq"), (r"general imaging|^ge$", "ge"), (r"agfa", "agfa"), (r"vivitar", "vivitar"),
    (r"praktica", "praktica"), (r"rollei", "rollei"), (r"toshiba", "toshiba"), (r"epson", "epson"),
    (r"kyocera|contax|yashica", "kyocera"), (r"konica", "minolta"),
]
_PHONE_ONLY_BRANDS = {"apple", "google", "huawei", "honor", "xiaomi", "oneplus", "motorola", "lg",
                      "htc", "oppo", "vivo", "realme", "nokia", "microsoft"}
_PHONE_MODEL_RE = re.compile(
    r"iphone|ipad|ipod|pixel|nexus|galaxy|xperia|lumia|^sm-|^gt-[in]|^sch-|^sgh-|^sph-|"
    r"^so-|^xq-|moto|redmi|^mi \d|^cph\d|^rmx\d", re.I)
# Xperia model codes (D6503, H8324, ...). Sony only: Nikon writes "E5700" for the Coolpix 5700.
_XPERIA_RE = re.compile(r"^[cdefghj]\d{4}$", re.I)
_STRIP_WORDS = re.compile(
    r"\b(canon|nikon|corporation|eastman|kodak|fujifilm|fuji|olympus|sony|panasonic|lumix|casio|"
    r"pentax|ricoh|samsung|minolta|konica|leica|hewlett|packard|cyber-?shot|digital camera|digital|"
    r"camera|zoom|corp|co|ltd|inc|imaging|optical)\b", re.I)


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def brand_of(make) -> str:
    m = norm(make)
    if m in ("", "nan", "none"):
        return ""
    for pat, brand in _BRANDS:
        if re.search(pat, m):
            return brand
    return re.sub(r"[^a-z0-9]", "", m.split(" ")[0])


def model_key(model) -> str:
    m = norm(model)
    m = re.sub(r"\(.*?\)", " ", m)          # "DC210 Zoom (V05.00)" -> "DC210 Zoom"
    m = _STRIP_WORDS.sub(" ", m)
    m = re.sub(r"[^a-z0-9]", "", m)
    m = re.sub(r"^e(\d{3,4})$", r"coolpix\1", m)  # Nikon "E3700" == "Coolpix 3700"
    return m


def is_phone(make, model) -> bool:
    b = brand_of(make)
    if b in _PHONE_ONLY_BRANDS and not norm(model).startswith("quicktake"):
        return True
    if b == "sony" and _XPERIA_RE.search(norm(model)):
        return True
    return bool(_PHONE_MODEL_RE.search(norm(model)))


def _lensfun_camera_type(filename: str) -> str:
    if filename.startswith(("compact-", "actioncams")):
        return "compact"
    if filename.startswith(("slr-", "mil-", "rf-", "6x6", "contax", "om-system")):
        return "ilc"
    return "other"


def load_lensfun(lensfun_dir: Path) -> tuple[dict, dict]:
    """Return (exact[(make, model)] -> (crop, type), keyed[(brand, key)] -> (crop, type))."""
    exact, keyed = {}, {}
    for f in sorted(Path(lensfun_dir).glob("*.xml")):
        ctype = _lensfun_camera_type(f.name)
        for cam in ET.parse(f).getroot().iter("camera"):
            cf = cam.find("cropfactor")
            if cf is None or not cf.text:
                continue
            crop = float(cf.text)
            makers = [m.text for m in cam.findall("maker") if m.text]
            models = [m.text for m in cam.findall("model") if m.text]
            for mk in makers:
                for md in models:
                    exact.setdefault((norm(mk), norm(md)), (crop, ctype))
                    keyed.setdefault((brand_of(mk), model_key(md)), (crop, ctype))
    return exact, keyed


def load_sensor_db(csv_path: Path) -> dict:
    """openMVG CameraSensorSizeDatabase -> keyed[(brand, key)] -> (crop, type)."""
    out = {}
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh):
            try:
                w, h = float(row["SensorWidth(mm)"]), float(row["SensorHeight(mm)"])
            except (TypeError, ValueError):
                continue
            if w <= 0 or h <= 0:
                continue
            crop = FULL_FRAME_DIAGONAL / math.hypot(w, h)
            ctype = "ilc" if crop <= 2.1 else "compact"
            brand = brand_of(row["CameraMaker"])
            for alias in str(row["CameraModel"]).split("/"):
                k = model_key(alias)
                if k:
                    out.setdefault((brand, k), (round(crop, 3), ctype))
    return out


def load_phone_table(csv_path: Path) -> list[tuple[str, re.Pattern, float]]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            rows.append((r["brand"].strip(), re.compile(r["model_regex"], re.I), float(r["main_eq_mm"])))
    return rows


def load_overrides(csv_path: Path) -> list[tuple[str, re.Pattern, float, str]]:
    if not Path(csv_path).exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return [(r["brand"].strip(), re.compile(r["model_regex"], re.I), float(r["crop_factor"]),
                 r["camera_type"].strip()) for r in csv.DictReader(fh)]


def _override(brand: str, model: str, table):
    m = norm(model)
    m_nobrand = re.sub(rf"^{re.escape(brand)}\s+", "", m)
    for b, rx, crop, ctype in table:
        if b == brand and (rx.search(m) or rx.search(m_nobrand)):
            return crop, ctype
    return None


def _phone_main_eq(brand: str, model: str, table) -> float:
    for b, rx, eq in table:
        if b in ("*", brand) and rx.search(norm(model)):
            return eq
    return 26.0


def resolve(df: pd.DataFrame, lensfun_dir: Path, sensor_db_csv: Path, phone_csv: Path,
            overrides_csv: Path | None = None, corrections_csv: Path | None = None) -> pd.DataFrame:
    """Add brand, camera_type, crop_factor, crop_source, phone_module, f35 columns.

    df needs columns: make, model, focal_mm.
    """
    exact, lf_keyed = load_lensfun(lensfun_dir)
    sdb = load_sensor_db(sensor_db_csv)
    phones = load_phone_table(phone_csv)
    overrides = load_overrides(overrides_csv) if overrides_csv else []
    corrections = load_overrides(corrections_csv) if corrections_csv else []

    cams = df[["make", "model"]].drop_duplicates().copy()
    cams["brand"] = cams["make"].map(brand_of)
    cams["phone"] = [is_phone(a, b) for a, b in zip(cams["make"], cams["model"])]
    crops, types, sources = [], [], []
    for mk, md, brand, phone in cams[["make", "model", "brand", "phone"]].itertuples(index=False):
        hit, src = None, "none"
        if phone:
            src = "phone_table"
        elif (cr := _override(brand, md, corrections)) is not None:
            hit, src = cr, "correction"
        elif (norm(mk), norm(md)) in exact:
            hit, src = exact[(norm(mk), norm(md))], "lensfun"
        elif (brand, model_key(md)) in lf_keyed:
            hit, src = lf_keyed[(brand, model_key(md))], "lensfun_fuzzy"
        elif (brand, model_key(md)) in sdb:
            hit, src = sdb[(brand, model_key(md))], "sensor_db"
        elif (ov := _override(brand, md, overrides)) is not None:
            hit, src = ov, "override"
        crops.append(hit[0] if hit else np.nan)
        types.append("phone" if phone else (hit[1] if hit else "unknown"))
        sources.append(src)
    cams["crop_factor"], cams["camera_type"], cams["crop_source"] = crops, types, sources

    out = df.merge(cams, on=["make", "model"], how="left")
    out["phone_module"] = "na"
    out["f35"] = out["focal_mm"] * out["crop_factor"]

    # --- smartphones: per-model main-camera focal = most common physical focal length
    ph = out["camera_type"].eq("phone") & out["focal_mm"].notna()
    if ph.any():
        main_f = (out.loc[ph].assign(fr=out.loc[ph, "focal_mm"].round(2))
                  .groupby(["make", "model"])["fr"].agg(lambda s: s.mode().iloc[0]))
        out = out.join(main_f.rename("phone_main_f"), on=["make", "model"])
        ratio = out["focal_mm"] / out["phone_main_f"]
        main_eq = pd.Series(
            [_phone_main_eq(b, m, phones) if t == "phone" else np.nan
             for b, m, t in zip(out["brand"], out["model"], out["camera_type"])], index=out.index)
        is_main = ph & ratio.between(0.85, 1.2)
        is_tele = ph & (ratio > 1.2)
        is_short = ph & ~is_main & ~is_tele          # shorter than the main camera: selfie or ultra-wide
        apple = out["brand"].eq("apple")
        apple_tele = is_tele & apple
        f = out["focal_mm"]
        pro48 = out["model"].astype(str).str.contains(_APPLE_48MP_PRO)
        apple_uw = is_short & apple & ((f <= 1.7) | (pro48 & f.between(2.1, 2.3)))
        apple_front = is_short & apple & ~apple_uw
        out.loc[is_short, "phone_module"] = "front_or_ultrawide"   # non-Apple: can't tell them apart
        out.loc[apple_uw, "phone_module"] = "ultrawide"
        out.loc[apple_front, "phone_module"] = "front"
        out.loc[is_tele, "phone_module"] = "tele"
        out.loc[is_main, "phone_module"] = "main"
        out.loc[ph, "f35"] = np.nan
        out.loc[is_main, "crop_factor"] = main_eq[is_main] / out.loc[is_main, "phone_main_f"]
        out.loc[is_main, "f35"] = out.loc[is_main, "focal_mm"] * out.loc[is_main, "crop_factor"]
        tele_eq = f * APPLE_TELE_CROP
        for lo, hi, eq in APPLE_TELE_EQ:
            tele_eq = tele_eq.where(~f.between(lo, hi), eq)
        out.loc[apple_tele, "crop_factor"] = tele_eq[apple_tele] / f[apple_tele]
        out.loc[apple_tele, "f35"] = tele_eq[apple_tele]
        out.loc[apple_uw, "crop_factor"] = APPLE_ULTRAWIDE_EQ / out.loc[apple_uw, "focal_mm"]
        out.loc[apple_uw, "f35"] = APPLE_ULTRAWIDE_EQ
        out = out.drop(columns=["phone_main_f"])

    # sanity window: 8mm fisheye .. 2000mm super-tele
    out.loc[~out["f35"].between(8, 2000), "f35"] = np.nan
    out["f35"] = out["f35"].round(1)
    return out.drop(columns=["phone"])
