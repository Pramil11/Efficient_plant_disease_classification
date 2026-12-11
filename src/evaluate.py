import time
import numpy as np
import torch

from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from src.config import (
    NUM_CLASSES,
    IMAGE_SIZE,
    INFERENCE_WARMUP,
    INFERENCE_ITERATIONS
)

from src.resnet import build_resnet
from src.vit_lora import build_vit_lora


def load_model(model_name, checkpoint_path, device):

    if model_name == "resnet18":
        model = build_resnet(pretrained=False)

    elif model_name == "vit_lora":
        model = build_vit_lora(pretrained=False)

    else:
        raise ValueError(f"Unknown model: {model_name}")

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()

    return model


def evaluate_model(model, loader, device):

    model.eval()

    y_true = []
    y_pred = []

    with torch.inference_mode():

        for images, labels in tqdm(loader):

            images = images.to(
                device,
                non_blocking=True
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda"
            ):

                outputs = model(images)

            predictions = outputs.argmax(dim=1)

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average="macro",
            zero_division=0
        ),
        "per_class_f1": f1_score(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            average=None,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES))
        ),
        "correct_predictions": int(
            (y_true == y_pred).sum()
        ),
        "incorrect_predictions": int(
            (y_true != y_pred).sum()
        ),
        "y_true": y_true,
        "y_pred": y_pred
    }


def benchmark_inference(model, device):

    model.eval()

    sample = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    latencies = []

    with torch.inference_mode():

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda"
        ):

            for _ in range(INFERENCE_WARMUP):
                model(sample)

            if device.type == "cuda":
                torch.cuda.synchronize()

            for _ in range(INFERENCE_ITERATIONS):

                if device.type == "cuda":

                    start = torch.cuda.Event(
                        enable_timing=True
                    )

                    end = torch.cuda.Event(
                        enable_timing=True
                    )

                    start.record()
                    model(sample)
                    end.record()

                    torch.cuda.synchronize()

                    latency = start.elapsed_time(end)

                else:

                    start = time.perf_counter()

                    model(sample)

                    latency = (
                        time.perf_counter() - start
                    ) * 1000

                latencies.append(latency)

    return {
        "mean_latency_ms": float(np.mean(latencies)),
        "median_latency_ms": float(np.median(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "device": str(device)
    }