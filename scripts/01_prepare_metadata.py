"""Step 1 - clean FlickrExif metadata and compute 35mm-equivalent focal length.

Input : data/raw/flickrexif.parquet (+ lensfun / sensor DBs / phone table)
Output: data/processed/metadata.parquet

Run:  python scripts/01_prepare_metadata.py
"""
import hashlib
import json

import numpy as np
import pandas as pd

from flickrfocal import crop_factor, paths
from flickrfocal.focal import BUCKET_NAMES, bucket_index, parse_mm


def owner_split(owner: str) -> str:
    """Deterministic 80/10/10 split by photographer, so no photographer's camera
    and style leak between train and test."""
    h = int(hashlib.md5(str(owner).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if h < 0.8 else ("val" if h < 0.9 else "test")


def add_person_and_split(df: pd.DataFrame) -> pd.DataFrame:
    """person = one identity per photographer; split = 80/10/10 by photographer.

    Some people upload the same photos from several accounts (found by scripts/15). If one
    of a person's accounts is in the test split, their photos in the other splits are set to
    "excluded" so the model is never trained on someone it is tested on (same for validation).
    """
    df["split"] = df["owner"].map(owner_split)
    df["person"] = df["owner"]
    if not paths.LINKED_ACCOUNTS.exists():
        print("(no linked-accounts file - run scripts/15_find_linked_accounts.py after step 11)")
        return df
    link = pd.read_csv(paths.LINKED_ACCOUNTS).set_index("owner")["person"]
    df["person"] = df["owner"].map(link).fillna(df["owner"])
    sp = df.drop_duplicates("owner")[["owner", "person", "split"]]
    sp = sp[sp["owner"].isin(link.index)]
    for _, g in sp.groupby("person"):
        keep = next(s for s in ("test", "val", "train") if g["split"].eq(s).any())
        df.loc[df["owner"].isin(g.loc[g["split"].ne(keep), "owner"]), "split"] = "excluded"
    return df


def load_years() -> pd.Series:
    """Year attribute released by the FlickrExif authors (split_data Year JSON), by Flickr ID.

    Covers ~163K photos. Download once with:
      curl -L "https://huggingface.co/datasets/CTU-OU/FlickrExif/resolve/main/split_data/split_data_target_attribute%3DYear.json" -o data/raw/flickrexif_year.json
    """
    if not paths.FLICKREXIF_YEAR_JSON.exists():
        print("(no year file - skipping year column)")
        return pd.Series(dtype="Int64")
    j = json.loads(paths.FLICKREXIF_YEAR_JSON.read_text())
    classes = j["label_encoder_classes"]
    ids, years = [], []
    for part in ("train", "val", "test"):
        ids += j[f"{part}_ids"]
        years += [classes[int(k)] for k in j[f"encoded_{part}_labels"]]
    s = pd.Series(pd.to_numeric(years, errors="coerce"), index=pd.Index(ids, dtype="int64"), name="year")
    return s[~s.index.duplicated()].astype("Int64")


def main() -> None:
    paths.ensure_dirs()
    df = pd.read_parquet(paths.FLICKREXIF_PARQUET)
    df = df.rename(columns={
        "Flickr ID": "flickr_id", "Make": "make", "Model": "model", "Exposure": "exposure",
        "Aperture": "aperture", "ISO Speed": "iso", "Focal Length": "focal_raw"})
    df = df.replace({"nan": np.nan, "": np.nan})
    df["focal_mm"] = df["focal_raw"].map(parse_mm)
    print(f"rows: {len(df):,}   with focal length: {df.focal_mm.notna().sum():,}")

    df = crop_factor.resolve(df, paths.LENSFUN_DIR, paths.SENSOR_DB_CSV, paths.PHONE_TABLE_CSV,
                             paths.CAMERA_OVERRIDES_CSV, paths.CAMERA_CORRECTIONS_CSV)
    df["focal_bucket"] = bucket_index(df["f35"])
    df["focal_bucket_name"] = [BUCKET_NAMES[i] if i >= 0 else None for i in df["focal_bucket"]]
    df = add_person_and_split(df)
    df = df.join(load_years(), on="flickr_id")

    df.to_parquet(paths.METADATA, index=False)

    has_f = df.focal_mm.notna()
    print(f"\n35mm-equivalent resolved: {df.f35.notna().sum():,} "
          f"({df.f35.notna().sum() / has_f.sum():.1%} of rows with a focal length)")
    print("\ncrop-factor source (rows with focal length):")
    print(df.loc[has_f, "crop_source"].value_counts().to_string())
    print("\ncamera type (rows with f35):")
    print(df.loc[df.f35.notna(), "camera_type"].value_counts().to_string())
    print("\nphone modules:")
    print(df.loc[df.camera_type.eq("phone") & has_f, "phone_module"].value_counts().to_string())
    print("\nfocal bucket share (rows with f35):")
    print(df["focal_bucket_name"].value_counts(normalize=True).reindex(BUCKET_NAMES).round(3).to_string())
    print("\nsplit:", df["split"].value_counts().to_dict())
    if df["year"].notna().any():
        print(f"year known for {df['year'].notna().sum():,} rows ({int(df['year'].min())}-{int(df['year'].max())})")
    unresolved = df[has_f & df.f35.isna() & df.camera_type.ne("phone")]
    print("\nTop unresolved cameras (add to a lookup if you care about them):")
    print(unresolved.groupby(["make", "model"]).size().sort_values(ascending=False).head(15).to_string())
    print(f"\nwrote {paths.METADATA}")


if __name__ == "__main__":
    main()
