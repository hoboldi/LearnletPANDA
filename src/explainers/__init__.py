"""Explanation methods for LearnletPANDA classifiers.

Every explainer subclasses `Explainer` and maps a batch of RGB tiles `[B, 3, H, W]` in
`[0, 1]` (plus optional `target` class) to pixel-space attribution maps `[B, H, W]`.

Pick one with `build_explainer(<name>, model, **kwargs)`:
- CAM: `gradcam` (CNN + ViT + CLAM)
- Input gradients: `smoothgrad`, `integrated_gradients` (all models)
- Perturbation: `kernel_shap`, `rise` (all models)
- ViT-native: `chefer_attribution` (ViT)
- MIL attention: `clam` (CLAM models)
"""
from src.models.base import Classifier
from .base import Explainer
from .cam import GradCAM
from .gradients import IntegratedGradients, SmoothGrad
from .mil import CLAMExplainer
from .perturbation import KernelSHAP, RISE
from .vit_attention import CheferAttribution

EXPLAINERS: dict[str, type[Explainer]] = {
    "gradcam": GradCAM,
    "smoothgrad": SmoothGrad,
    "integrated_gradients": IntegratedGradients,
    "kernel_shap": KernelSHAP,
    "rise": RISE,
    "chefer_attribution": CheferAttribution,
    "clam": CLAMExplainer,
}


def build_explainer(name: str, model: Classifier, **kwargs) -> Explainer:
    if name not in EXPLAINERS:
        raise ValueError(f"Unknown explainer {name!r}, choose from {list(EXPLAINERS)}")
    return EXPLAINERS[name](model, **kwargs)


__all__ = [
    "EXPLAINERS",
    "Explainer",
    "build_explainer",
    "GradCAM",
    "SmoothGrad",
    "IntegratedGradients",
    "KernelSHAP",
    "RISE",
    "CheferAttribution",
    "CLAMExplainer",
]
