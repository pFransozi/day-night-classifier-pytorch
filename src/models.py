from __future__ import annotations

from torch import nn
from torchvision import models

from src.mobilenetv3_small_scratch import MobileNetV3Small

def build_mobilenet_v3_small(
    num_classes: int = 2, pretrained: bool = True, variant: str = "torchvision"
) -> nn.Module:
    """
    variant: "torchvision" (default) usa torchvision.models; "scratch" usa implementação própria.
    """
    variant = variant.lower()

    if variant == "torchvision":
        if pretrained:
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        else:
            m = models.mobilenet_v3_small(weights=None)

        in_features = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)
        return m

    if variant == "scratch":
        # pretrained é ignorado aqui
        return MobileNetV3Small(num_classes=num_classes)

    raise ValueError(f"Unknown variant '{variant}'. Use 'torchvision' or 'scratch'.")

def freeze_backbone(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = False

    for p in model.classifier.parameters():
        p.requires_grad = True
