import random
import time
import numpy as np
import torch
import torch.nn as nn

from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    NUM_CLASSES,
    NUM_EPOCHS,
    WEIGHT_DECAY
)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_training_components(model, learning_rate, device):

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    return criterion, optimizer, scheduler, scaler


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    training=False
):

    model.train(training)

    total_loss = 0
    total_samples = 0

    all_labels = []
    all_predictions = []

    start_time = time.perf_counter()

    for images, labels in tqdm(loader):

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda"
            ):

                outputs = model(images)
                loss = criterion(outputs, labels)

            if training:

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        predictions = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(
            all_labels,
            all_predictions
        ),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0
        ),
        "epoch_time_seconds": time.perf_counter() - start_time
    }