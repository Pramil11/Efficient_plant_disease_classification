import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from src.config import NUM_CLASSES


def build_resnet(pretrained=True):

    weights = ResNet18_Weights.DEFAULT if pretrained else None

    model = resnet18(weights=weights)

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    for parameter in model.parameters():
        parameter.requires_grad = True

    return model