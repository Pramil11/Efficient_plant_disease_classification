import timm
from peft import LoraConfig, get_peft_model

from src.config import (
    NUM_CLASSES,
    VIT_MODEL_NAME,
    LORA_RANK,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_TARGET_MODULES
)


def build_vit_lora(pretrained=True):

    backbone = timm.create_model(
        VIT_MODEL_NAME,
        pretrained=pretrained,
        num_classes=NUM_CLASSES
    )

    for parameter in backbone.parameters():
        parameter.requires_grad = False

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        modules_to_save=["head"],
        bias="none"
    )

    model = get_peft_model(
        backbone,
        lora_config
    )

    assert not any(
        "patch_embed" in name and parameter.requires_grad
        for name, parameter in model.named_parameters()
    )

    return model