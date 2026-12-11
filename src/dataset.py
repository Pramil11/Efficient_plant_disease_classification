import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.config import (
    DATASET_ROOT,
    SPLIT_MANIFEST,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    IMAGENET_MEAN,
    IMAGENET_STD
)

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


class PlantDiseaseDataset(Dataset):

    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image_path = DATASET_ROOT / row["image_path"]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        label = int(row["label"])

        if self.transform:
            image = self.transform(image)

        return image, label


def create_datasets():

    split_df = pd.read_csv(SPLIT_MANIFEST)

    train_dataset = PlantDiseaseDataset(
        split_df[split_df["split"] == "train"],
        train_transform
    )

    val_dataset = PlantDiseaseDataset(
        split_df[split_df["split"] == "validation"],
        eval_transform
    )

    test_dataset = PlantDiseaseDataset(
        split_df[split_df["split"] == "test"],
        eval_transform
    )

    return train_dataset, val_dataset, test_dataset


def create_dataloaders():

    train_dataset, val_dataset, test_dataset = create_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader