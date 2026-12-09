import os
from pathlib import Path


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Dataset directories
DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = Path(
    os.environ.get(
        "PLANT_DATA_DIR",
        str(DATA_DIR / "raw")
    )
)

PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"


# Dataset information
DATASET_ID = "tywbtsjrjv"
DATASET_VERSION = 1

FILE_ID = "d5652a28-c1d8-4b76-97f3-72fb80f94efc"

DATASET_FILENAME = (
    "Plant_leaf_diseases_dataset_without_augmentation.zip"
)

DOWNLOAD_URL = (
    "https://data.mendeley.com/public-files/datasets/"
    f"{DATASET_ID}/files/{FILE_ID}/file_downloaded"
)


# Dataset verification
EXPECTED_SIZE = 868032562

EXPECTED_SHA256 = (
    "ac3432453984d02a86197987e775a5429"
    "d0d59e7cc7c35bcf5a8f50349b90ff0"
)

# Dataset file locations
ZIP_PATH = RAW_DIR / DATASET_FILENAME

EXTRACT_DIR = Path(
    os.environ.get(
        "PLANT_EXTRACT_DIR",
        str(RAW_DIR / "plant_disease_dataset")
    )
)