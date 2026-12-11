"""Models (from WaveletPANDA's src/models, code unchanged; load_model left out until there
is training). Each one maps images [B, 3, H, W] of any size to logits [B, num_classes]
(features [B, D] with num_classes=0). See base.Classifier for what explainers can rely on.

Inputs are RGB in [0, 1]; a model applies its own normalisation (mean/std) inside.
Both take `num_classes`, `pretrained` and `freeze` (default true: train only the linear head).
To add one: subclass Classifier in a new file here, add it to MODELS and pick it with
`build_model(<key>, ...)`.
"""
from .base import Classifier
from .resnet import ResNet50
from .vit import ViT

MODELS = {
    "resnet50": ResNet50,  # CNN: ResNet-50, Lunit MoCo v2 (pathology)
    "vit_s16": ViT,        # ViT: ViT-S/16, Lunit DINO (pathology)
}


def build_model(name: str, **kwargs) -> Classifier:
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}, choose from {list(MODELS)}")
    return MODELS[name](**kwargs)
