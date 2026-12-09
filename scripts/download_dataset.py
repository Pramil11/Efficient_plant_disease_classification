import hashlib
import requests

from tqdm import tqdm

from src.config import (
    DOWNLOAD_URL,
    ZIP_PATH,
    RAW_DIR,
    EXPECTED_SIZE,
    EXPECTED_SHA256
)


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while chunk := file.read(1024 * 1024):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_dataset(file_path):

    if not file_path.exists():
        return False

    if file_path.stat().st_size != EXPECTED_SIZE:
        return False

    print("Verifying SHA-256 checksum...")

    actual_hash = calculate_sha256(file_path)

    return actual_hash == EXPECTED_SHA256


def download_dataset():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if verify_dataset(ZIP_PATH):
        print("Dataset already downloaded and verified.")
        return

    print("Downloading plant disease dataset...")

    temporary_path = ZIP_PATH.with_suffix(".part")

    with requests.get(
        DOWNLOAD_URL,
        stream=True,
        timeout=(30, 120)
    ) as response:

        response.raise_for_status()

        with open(temporary_path, "wb") as file:

            with tqdm(
                total=EXPECTED_SIZE,
                unit="B",
                unit_scale=True,
                desc="Downloading"
            ) as progress:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)
                        progress.update(len(chunk))

    if not verify_dataset(temporary_path):
        raise ValueError(
            "Dataset verification failed."
        )

    temporary_path.replace(ZIP_PATH)

    print("Download completed successfully!")
    print("Dataset integrity verified.")
    print("Saved to:", ZIP_PATH)


if __name__ == "__main__":
    download_dataset()
