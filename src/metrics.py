import numpy as np
import pandas as pd

from src.config import (
    NUM_CLASSES,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED
)


def calculate_metrics(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    cm = np.bincount(
        NUM_CLASSES * y_true + y_pred,
        minlength=NUM_CLASSES ** 2
    ).reshape(NUM_CLASSES, NUM_CLASSES)

    tp = np.diag(cm)

    denominator = cm.sum(axis=0) + cm.sum(axis=1)

    class_f1 = np.divide(
        2 * tp,
        denominator,
        out=np.zeros(NUM_CLASSES, dtype=float),
        where=denominator != 0
    )

    accuracy = tp.sum() / cm.sum()

    return accuracy, class_f1.mean()


def aggregate_experiments(results_df):

    metrics = [
        "test_accuracy",
        "test_macro_f1",
        "training_time_seconds",
        "peak_gpu_memory_gb",
        "model_size_mb",
        "mean_inference_latency_ms"
    ]

    return results_df.groupby("model")[metrics].agg(
        ["mean", "std"]
    )


def paired_bootstrap(
    y_true,
    resnet_pred,
    vit_pred,
    seed,
    n_bootstrap=BOOTSTRAP_SAMPLES,
    random_state=BOOTSTRAP_SEED
):

    y_true = np.asarray(y_true, dtype=int)
    resnet_pred = np.asarray(resnet_pred, dtype=int)
    vit_pred = np.asarray(vit_pred, dtype=int)

    if not len(y_true) == len(resnet_pred) == len(vit_pred):
        raise ValueError("Prediction lengths must match")

    rng = np.random.default_rng(random_state)

    bootstrap_scores = np.zeros((n_bootstrap, 6))

    for i in range(n_bootstrap):

        indices = rng.integers(
            0,
            len(y_true),
            size=len(y_true)
        )

        resnet_acc, resnet_f1 = calculate_metrics(
            y_true[indices],
            resnet_pred[indices]
        )

        vit_acc, vit_f1 = calculate_metrics(
            y_true[indices],
            vit_pred[indices]
        )

        bootstrap_scores[i] = [
            resnet_acc,
            resnet_f1,
            vit_acc,
            vit_f1,
            resnet_acc - vit_acc,
            resnet_f1 - vit_f1
        ]

    resnet_acc, resnet_f1 = calculate_metrics(
        y_true,
        resnet_pred
    )

    vit_acc, vit_f1 = calculate_metrics(
        y_true,
        vit_pred
    )

    estimates = [
        resnet_acc,
        resnet_f1,
        vit_acc,
        vit_f1,
        resnet_acc - vit_acc,
        resnet_f1 - vit_f1
    ]

    metric_names = [
        "ResNet-18 Accuracy",
        "ResNet-18 Macro F1",
        "ViT-LoRA Accuracy",
        "ViT-LoRA Macro F1",
        "Accuracy Difference",
        "Macro F1 Difference"
    ]

    results = []

    for j, metric in enumerate(metric_names):

        lower, upper = np.percentile(
            bootstrap_scores[:, j],
            [2.5, 97.5]
        )

        results.append({
            "seed": seed,
            "metric": metric,
            "point_estimate": estimates[j],
            "ci_lower": lower,
            "ci_upper": upper,
            "bootstrap_samples": n_bootstrap
        })

    return pd.DataFrame(results)