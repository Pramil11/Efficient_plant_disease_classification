import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = Path(
    os.environ.get(
        "PLANT_DATA_DIR",
        str(DATA_DIR / "raw")
    )
)

PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
EXPERIMENTS_DIR = OUTPUTS_DIR / "experiments"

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

EXPECTED_SIZE = 868032562

EXPECTED_SHA256 = (
    "ac3432453984d02a86197987e775a5429"
    "d0d59e7cc7c35bcf5a8f50349b90ff0"
)

ZIP_PATH = RAW_DIR / DATASET_FILENAME

EXTRACT_DIR = Path(
    os.environ.get(
        "PLANT_EXTRACT_DIR",
        str(RAW_DIR / "plant_disease_dataset")
    )
)

DATASET_ROOT = (
    EXTRACT_DIR /
    "Plant_leave_diseases_dataset_without_augmentation"
)

SPLIT_MANIFEST = PROCESSED_DIR / "dataset_splits.csv"

IMAGE_SIZE = 224
NUM_CLASSES = 38
BATCH_SIZE = 64
NUM_EPOCHS = 5
NUM_WORKERS = 0

SEEDS = [42, 123]
SPLIT_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RESNET_LEARNING_RATE = 0.0001
VIT_LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01

RESNET_MODEL_NAME = "resnet18"
VIT_MODEL_NAME = "vit_tiny_patch16_224"

LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["attn.qkv", "attn.proj"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PHASH_THRESHOLD = 4

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42

INFERENCE_WARMUP = 50
INFERENCE_ITERATIONS = 200