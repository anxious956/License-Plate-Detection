"""State-classifier network, shared by training (train_classifier.py) and inference (pipeline.py)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_model(arch: str, num_classes: int, pretrained: bool, freeze_backbone: bool) -> nn.Module:
    model = models.get_model(arch, weights="DEFAULT" if pretrained else None)
    # Swap the ImageNet head (1000 classes) for one with our 56 classes.
    if hasattr(model, "fc"):                       # ResNet
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head = model.fc
    else:                                          # EfficientNet / MobileNet / ConvNeXt
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        head = model.classifier[-1]
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    return model
