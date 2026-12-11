import numpy as np
import pandas as pd

from src.config import METRICS_DIR, SEEDS
from src.metrics import aggregate_experiments, paired_bootstrap

results_df = pd.read_csv(
    METRICS_DIR / "all_experiment_results.csv"
)

aggregate = aggregate_experiments(results_df)

original_aggregate = pd.read_csv(
    METRICS_DIR / "aggregate_model_results.csv",
    header=[0, 1],
    index_col=0
)

pd.testing.assert_frame_equal(
    aggregate,
    original_aggregate,
    check_exact=False,
    rtol=1e-8,
    atol=1e-10
)

print("Aggregate results verified successfully")

bootstrap_results = []

for seed in SEEDS:

    resnet_df = pd.read_csv(
        METRICS_DIR /
        f"resnet18_seed{seed}_lr0.0001_predictions.csv"
    )

    vit_df = pd.read_csv(
        METRICS_DIR /
        f"vit_lora_seed{seed}_lr0.001_predictions.csv"
    )

    assert resnet_df["image_path"].equals(
        vit_df["image_path"]
    )

    assert np.array_equal(
        resnet_df["true_label"],
        vit_df["true_label"]
    )

    print(f"\nSeed {seed}")
    print("Test images:", len(resnet_df))
    print("Prediction alignment: Verified")

    bootstrap_df = paired_bootstrap(
        resnet_df["true_label"],
        resnet_df["predicted_label"],
        vit_df["predicted_label"],
        seed
    )

    bootstrap_results.append(bootstrap_df)

reproduced_results = pd.concat(
    bootstrap_results,
    ignore_index=True
)

original_results = pd.read_csv(
    METRICS_DIR / "bootstrap_confidence_intervals.csv"
)

pd.testing.assert_frame_equal(
    reproduced_results,
    original_results,
    check_exact=False,
    rtol=1e-8,
    atol=1e-10
)

print("\nBootstrap confidence intervals verified successfully")
print("All statistical results reproduced successfully!")