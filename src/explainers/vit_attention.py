"""ViT-native post-hoc explainer: Chefer Transformer Attribution.

Captures exact multi-head self-attention weights and gradients from `timm`'s ViT blocks
by temporarily disabling `fused_attn` inside a context manager and hooking `attn_drop`.
Works at any dynamic tile size (`grid256`, `grid512`, `grid1024`) and on both frozen
and fine-tuned ViT-S/16 models.
"""
from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F
from torch import Tensor

from src.models.base import Classifier
from .base import Explainer, eval_mode, forward_scores, resolve_target


def _vit_backbone(model: Classifier):
    backbone = getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "blocks") or not hasattr(model, "patch_size"):
        raise TypeError(f"Expected a ViT-backed Classifier, got {type(model).__name__}")
    return backbone


@contextmanager
def _capture_vit_attentions(model: Classifier, retain_grad: bool = False):
    backbone = _vit_backbone(model)
    attentions: list[Tensor] = []
    prev_fused: list[bool] = []
    handles = []

    def _hook(_mod, _inp, out):
        if retain_grad:
            out.retain_grad()
        attentions.append(out)

    for blk in backbone.blocks:
        prev_fused.append(bool(getattr(blk.attn, "fused_attn", False)))
        blk.attn.fused_attn = False
        handles.append(blk.attn.attn_drop.register_forward_hook(_hook))
    try:
        yield attentions
    finally:
        for h in handles:
            h.remove()
        for blk, was_fused in zip(backbone.blocks, prev_fused):
            blk.attn.fused_attn = was_fused


def _cls_to_map(cls_scores: Tensor, model: Classifier, size: tuple[int, int], upsample: bool) -> Tensor:
    backbone = _vit_backbone(model)
    h, w = (math.ceil(s / model.patch_size) for s in size)
    patches = cls_scores[:, backbone.num_prefix_tokens:]
    grid = patches.reshape(cls_scores.shape[0], h, w)
    if upsample:
        return model.to_pixels(grid, size)
    return grid


class CheferAttribution(Explainer):
    """Generic Attention-model Explainability (Chefer, Gur & Wolf, ICCV 2021; cf. CVPR 2021).

    Class-specific relevancy propagation combining each block's attention weights with their
    positive target gradients: A_bar = mean_h(ReLU(grad(A) * A)), R <- R + A_bar @ R.
    """

    signed: bool = False
    class_specific: bool = True

    def __init__(
        self,
        model: Classifier,
        start_layer: int = 0,
        use_softmax: bool = False,
        upsample: bool = True,
    ):
        super().__init__(model)
        _vit_backbone(model)
        self.start_layer = start_layer
        self.use_softmax = use_softmax
        self.upsample = upsample

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        with eval_mode(self.model), torch.enable_grad(), _capture_vit_attentions(self.model, retain_grad=True) as attns:
            x_in = x.detach().requires_grad_(True)
            scores = forward_scores(self.model, x_in, use_softmax=self.use_softmax)
            tgt = resolve_target(self.model, x_in, target) if target is not None else scores.argmax(dim=1)
            selected = scores.gather(1, tgt[:, None]).sum()
            self.model.zero_grad(set_to_none=True)
            selected.backward()

            b, _, n, _ = attns[0].shape
            relevancy = torch.eye(n, device=x.device, dtype=torch.float32).unsqueeze(0).expand(b, n, n).clone()
            for attn in attns[self.start_layer:]:
                if attn.grad is None:
                    raise RuntimeError("No gradient reached ViT attention weights.")
                cam = F.relu(attn.grad.detach().float() * attn.detach().float()).mean(dim=1)  # [B, N, N]
                relevancy = relevancy + torch.bmm(cam, relevancy)

        return _cls_to_map(relevancy[:, 0], self.model, x.shape[-2:], self.upsample).float().detach()
