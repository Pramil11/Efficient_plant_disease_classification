import sys
import torch
import torchvision
import timm
import peft
import pandas as pd
import numpy as np

print("Checking project environment...")
print("-" * 40)

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("TIMM:", timm.__version__)
print("PEFT:", peft.__version__)
print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)

if torch.cuda.is_available():
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(0))

elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Apple Silicon GPU available")

else:
    device = torch.device("cpu")
    print("Using CPU")

print("Selected device:", device)

x = torch.rand(2, 3).to(device)

print("Test tensor:")
print(x)

print("Environment setup successful!")
