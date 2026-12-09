"""Assemble the working table: metadata + downloaded images + type labels."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from flickrfocal import paths
from flickrfocal.focal import is_standard_aspect, squarer_than_native

META_COLS = ["flickr_id", "owner", "person", "make", "model", "brand", "camera_type", "crop_source",
             "phone_module", "focal_mm", "f35", "focal_bucket", "focal_bucket_name", "split"]
# Label sources, lowest to highest priority. Each one overrides the ones before it.
SOURCES = ["pseudo", "teacher", "vlm", "gold"]
# Photo licenses that allow sharing a model trained on the photos: no NonCommercial and no NoDerivatives
# clause, and not "All Rights Reserved". Models trained with --open-licenses use only these photos.
OPEN_LICENSES = ("CC BY 2.0", "CC BY 4.0", "CC BY-SA 2.0", "CC BY-SA 4.0", "Public Domain Mark",
                 "Public Domain Dedication (CC0)", "United States Government Work")


def open_license(df: pd.DataFrame) -> pd.Series:
    """True for photos whose license is in OPEN_LICENSES."""
    return df["license"].isin(OPEN_LICENSES)


def downloaded() -> pd.DataFrame:
    log = pd.read_csv(paths.DOWNLOADS)
    log = log[log["status"].eq("ok")].drop_duplicates("flickr_id", keep="last")
    log = log[[p and (paths.ROOT / p).exists() for p in log["image_path"].astype(str)]]
    return log[["flickr_id", "image_path", "width", "height", "license", "license_id"]]


def _merge(df: pd.DataFrame, extra: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df.drop(columns=cols).merge(extra[["flickr_id"] + cols], on="flickr_id", how="left")


def load_table(require_type: bool = False) -> pd.DataFrame:
    """One row per downloaded image with focal metadata and type labels.

    type_label priority (highest first):
      gold     your hand labels (scripts/04_label_tool.py)
      vlm      vision-language-model labels (scripts/10_vlm_label.py), if you ran it
      teacher  classifier trained on your hand labels (scripts/11_train_teacher.py)
      pseudo   CLIP zero-shot labels (scripts/03_pseudo_label.py)
    type_source says which one was used; type_conf is its confidence (1.0 for gold / vlm).
    """
    meta = pd.read_parquet(paths.METADATA, columns=META_COLS)
    df = downloaded().merge(meta, on="flickr_id", how="inner")
    df["std_aspect"] = is_standard_aspect(df["width"], df["height"])
    # used for training / scoring the focal models: a camera's own shape, or trimmed top and bottom only
    df["uncropped"] = df["std_aspect"] & ~squarer_than_native(df)
    df["orientation"] = (df["height"] > df["width"]).map({True: "vertical", False: "horizontal"})

    df["pseudo_label"], df["pseudo_conf"] = pd.NA, np.nan
    if paths.PSEUDO_LABELS.exists():
        ps = pd.read_parquet(paths.PSEUDO_LABELS)
        df = df.drop(columns=["pseudo_label", "pseudo_conf"]).merge(ps, on="flickr_id", how="left")

    df["teacher_label"], df["teacher_conf"] = pd.NA, np.nan
    if paths.TEACHER_LABELS.exists():
        df = _merge(df, pd.read_parquet(paths.TEACHER_LABELS), ["teacher_label", "teacher_conf"])

    df["vlm_label"] = pd.NA
    if paths.VLM_LABELS.exists():
        v = pd.read_csv(paths.VLM_LABELS)
        v = v[v["vlm_label"].isin(paths.TYPE_CLASSES + ["unsure"])]
        if len(v):
            model = os.environ.get("FLICKRFOCAL_VLM_MODEL") or v["model"].value_counts().idxmax()
            v = v[v["model"].eq(model)].drop_duplicates("flickr_id", keep="last")
            df = _merge(df, v, ["vlm_label"])

    df["gold_label"], df["gold_queue_mode"], df["gold_role"] = pd.NA, pd.NA, pd.NA
    if paths.GOLD_LABELS.exists():
        gold = pd.read_csv(paths.GOLD_LABELS).drop_duplicates("flickr_id", keep="last")
        if "queue_mode" not in gold:
            gold["queue_mode"] = "unknown"
        gold = gold[gold["label"].isin(paths.TYPE_CLASSES)].rename(
            columns={"label": "gold_label", "queue_mode": "gold_queue_mode"})
        df = _merge(df, gold, ["gold_label", "gold_queue_mode"])
        if paths.GOLD_SPLIT.exists():  # which hand labels trained the teacher vs. are held out for scoring
            df = _merge(df, pd.read_csv(paths.GOLD_SPLIT), ["gold_role"])

    label = pd.Series(pd.NA, index=df.index, dtype="object")
    source = pd.Series(pd.NA, index=df.index, dtype="object")
    conf = pd.Series(np.nan, index=df.index, dtype="float")
    layers = {
        "pseudo": (df["pseudo_label"], pd.to_numeric(df["pseudo_conf"], errors="coerce")),
        "teacher": (df["teacher_label"], pd.to_numeric(df["teacher_conf"], errors="coerce")),
        "vlm": (df["vlm_label"], pd.Series(1.0, index=df.index)),
        "gold": (df["gold_label"], pd.Series(1.0, index=df.index)),
    }
    for name in SOURCES:
        lab, c = layers[name]
        has = lab.notna()
        label[has], source[has], conf[has] = lab[has], name, c[has]
    unsure = df["vlm_label"].eq("unsure") & df["gold_label"].isna()  # a VLM 'unsure' removes the label
    label[unsure], source[unsure], conf[unsure] = pd.NA, pd.NA, np.nan
    df["type_label"], df["type_source"], df["type_conf"] = label, source, conf
    if require_type:
        df = df[df["type_label"].notna()]
    return df.reset_index(drop=True)


def type_usable(df: pd.DataFrame, min_conf: float = 0.5) -> pd.Series:
    """Rows whose type label is trustworthy enough to use (gold / VLM always; others by confidence)."""
    return df["type_label"].notna() & (df["type_conf"].fillna(0) >= min_conf)


def gold_weights(gold_rows: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """Weights that turn stratified hand labels into population estimates.

    The label tool's default queue cycles evenly through CLIP's guesses, so rare guesses (mix)
    are over-sampled. Weighting each labeled image by (share of its CLIP guess among test
    images) / (number labeled with that guess) gives unbiased overall accuracy and class shares.
    """
    pool = table[table["split"].eq("test") & table["pseudo_label"].notna()]
    share = pool["pseudo_label"].value_counts(normalize=True)
    n = gold_rows["pseudo_label"].value_counts()
    return gold_rows["pseudo_label"].map(share / n).fillna(0).to_numpy(dtype=float)
