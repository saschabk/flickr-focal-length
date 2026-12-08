"""Project paths and shared constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data"
RAW = DATA / "raw"
REFERENCE = DATA / "reference"
PROCESSED = DATA / "processed"
IMAGES = DATA / "images"
LABELS = DATA / "labels"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

FLICKREXIF_PARQUET = RAW / "flickrexif.parquet"
FLICKREXIF_YEAR_JSON = RAW / "flickrexif_year.json"  # HF split_data/split_data_target_attribute=Year.json
LENSFUN_DIR = RAW / "lensfun"
SENSOR_DB_CSV = RAW / "sensor_database_detailed.csv"
PHONE_TABLE_CSV = REFERENCE / "phone_main_eq.csv"
CAMERA_OVERRIDES_CSV = REFERENCE / "camera_overrides.csv"
CAMERA_CORRECTIONS_CSV = REFERENCE / "camera_corrections.csv"  # database entries found to be wrong
LINKED_ACCOUNTS = REFERENCE / "linked_accounts.csv"  # accounts that share identical photos (scripts/15)
DOWNLOAD_ORDER = REFERENCE / "download_order.parquet"  # frozen sampling order, so label fixes don't reshuffle it

METADATA = PROCESSED / "metadata.parquet"      # cleaned metadata + 35mm-equivalent focal length
DOWNLOADS = PROCESSED / "downloads.csv"        # one row per attempted image download
PSEUDO_LABELS = LABELS / "pseudo_labels.parquet"  # CLIP zero-shot image-type labels
GOLD_LABELS = LABELS / "gold_labels.csv"       # your hand labels (label_tool)
VLM_LABELS = LABELS / "vlm_labels.csv"         # vision-language-model labels (scripts/10_vlm_label.py)
TEACHER_LABELS = LABELS / "teacher_labels.parquet"  # labels from a classifier trained on your gold labels (11)
GOLD_SPLIT = LABELS / "gold_split.csv"         # which gold labels trained the teacher vs. are held out
RELABELS = LABELS / "relabels.csv"             # blind second labels of some gold photos (label consistency, step 4 --relabel)
EXIF_API = PROCESSED / "exif_api.csv"          # optional: camera-written 35mm focal via Flickr API (step 8)

# Image-type classes. Add a class here AND give it prompts in labeling.py.
TYPE_CLASSES = ["portrait", "landscape", "mix", "other"]


def ensure_dirs() -> None:
    for d in (PROCESSED, IMAGES, LABELS, MODELS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
