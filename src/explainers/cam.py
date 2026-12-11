"""Grad-CAM explainer (Selvaraju et al., ICCV 2017).

Hooks `model.cam_layer` and uses `model.to_grid` / `model.to_pixels`, so it works
uniformly on `ResNet50` (`layer4`), `ViT` (`blocks[-1].norm1`), and `CLAM`, including
frozen backbones (input `requires_grad_(True)` keeps autograd flowing through `cam_layer`).
"""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.base import Classifier
from .base import Explainer, eval_mode, forward_scores, resolve_target


class GradCAM(Explainer):
    """Grad-CAM (Selvaraju et al., ICCV 2017): global-average-pooled gradient weights."""

    signed: bool = False
    class_specific: bool = True

    def __init__(
        self,
        model: Classifier,
        layer: nn.Module | None = None,
        use_relu: bool = True,
        use_softmax: bool = False,
        upsample: bool = True,
    ):
        super().__init__(model)
        self.layer = layer if layer is not None else model.cam_layer
        self.use_relu = use_relu
        self.use_softmax = use_softmax
        self.upsample = upsample
        self.signed = not use_relu

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        captured: list[Tensor] = []

        def _hook(_mod, _inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            tensor.retain_grad()
            captured.append(tensor)

        handle = self.layer.register_forward_hook(_hook)
        try:
            with eval_mode(self.model), torch.enable_grad():
                x_in = x.detach().requires_grad_(True)
                scores = forward_scores(self.model, x_in, use_softmax=self.use_softmax)
                tgt = resolve_target(self.model, x_in, target) if target is not None else scores.argmax(dim=1)
                selected = scores.gather(1, tgt[:, None]).sum()
                self.model.zero_grad(set_to_none=True)
                selected.backward()

                raw_act = captured[0]
                if raw_act.grad is None:
                    raise RuntimeError("No gradient reached cam_layer; ensure the target layer lies on the forward path.")
                acts = self.model.to_grid(raw_act.detach(), x.shape[-2:])
                grads = self.model.to_grid(raw_act.grad.detach(), x.shape[-2:])
        finally:
            handle.remove()

        weights = grads.mean(dim=(-2, -1), keepdim=True)  # [B, C, 1, 1]
        cam = (weights * acts).sum(dim=1)                 # [B, h, w]
        if self.use_relu:
            cam = F.relu(cam)
        if self.upsample:
            cam = self.model.to_pixels(cam, x.shape[-2:])
        return cam.float().detach()
