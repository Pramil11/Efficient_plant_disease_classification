import torch

from src.config import MODELS_DIR, IMAGE_SIZE, NUM_CLASSES
from src.evaluate import load_model

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

experiments = [
    ("resnet18", 42, 0.0001),
    ("resnet18", 123, 0.0001),
    ("vit_lora", 42, 0.001),
    ("vit_lora", 123, 0.001)
]

sample = torch.randn(
    1, 3, IMAGE_SIZE, IMAGE_SIZE,
    device=device
)

print("Device:", device)

for model_name, seed, learning_rate in experiments:

    run_name = f"{model_name}_seed{seed}_lr{learning_rate}"

    checkpoint_path = (
        MODELS_DIR / model_name /
        f"{run_name}_best.pth"
    )

    assert checkpoint_path.exists(), checkpoint_path

    model = load_model(
        model_name,
        checkpoint_path,
        device
    )

    with torch.inference_mode():
        output = model(sample)

    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all()

    print(f"\nModel: {run_name}")
    print("Checkpoint loaded: True")
    print("Output shape:", tuple(output.shape))
    print("Forward pass: Successful")

    del model

print("\nAll four trained models verified successfully!")