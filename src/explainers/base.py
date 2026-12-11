"""Shared base class and utilities for all LearnletPANDA explainers.

Every explainer takes a `Classifier` (RGB inputs `[B, 3, H, W]` in `[0, 1]`) and maps
`(x, target=None)` to a pixel-space attribution map `[B, H, W]` (float32, detached,
on `x.device`). When `target` is None, each image's predicted class `argmax(logits)`
is explained.
"""
from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.base import Classifier


@contextmanager
def eval_mode(model: nn.Module):
    """Temporarily switch `model` to eval mode, restoring its prior state on exit."""
    was_training = model.training
    model.eval()
    try:
        yield model
    finally:
        model.train(was_training)


def resolve_target(model: nn.Module, x: Tensor, target: Tensor | int | None) -> Tensor:
    """Turn `target` (None, int, or 1-D tensor) into a `[B]` long tensor on `x.device`."""
    b = x.shape[0]
    if target is None:
        with torch.no_grad():
            return model(x).argmax(dim=1)
    if isinstance(target, int):
        return torch.full((b,), target, dtype=torch.long, device=x.device)
    t = torch.as_tensor(target, dtype=torch.long, device=x.device)
    if t.ndim == 0:
        return t.expand(b).clone()
    if t.shape != (b,):
        raise ValueError(f"Expected target shape ({b},), got {tuple(t.shape)}")
    return t


def forward_scores(model: nn.Module, x: Tensor, use_softmax: bool = False) -> Tensor:
    """Logits `[B, C]`, or class probabilities if `use_softmax=True`."""
    logits = model(x)
    return F.softmax(logits, dim=-1) if use_softmax else logits


def gaussian_blur(x: Tensor, sigma: float = 10.0) -> Tensor:
    """Separable 2-D Gaussian blur on `[B, C, H, W]` (pure PyTorch, reflection-padded)."""
    if sigma <= 0:
        return x.clone()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    c = x.shape[1]
    kx = kernel.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = kernel.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    out = F.conv2d(out, kx, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(out, ky, groups=c)


def make_baseline(
    x: Tensor,
    baseline: str | float | tuple[float, float, float] | Tensor = "zero",
    blur_sigma: float = 10.0,
) -> Tensor:
    """Construct a reference baseline `[B, 3, H, W]` matching `x`.

    Supported string presets:
    - `"zero"`: all-black `(0, 0, 0)`
    - `"white"`: all-white `(1, 1, 1)` (brightfield glass background for H&E)
    - `"mean"`: per-image channel mean
    - `"blur"`: Gaussian-blurred version of `x` with std `blur_sigma`
    Also accepts a scalar float, an RGB 3-tuple, or a broadcastable Tensor.
    """
    if isinstance(baseline, Tensor):
        return baseline.to(device=x.device, dtype=x.dtype).expand_as(x).clone()
    if isinstance(baseline, (int, float)):
        return torch.full_like(x, float(baseline))
    if isinstance(baseline, (tuple, list)):
        if len(baseline) != x.shape[1]:
            raise ValueError(f"Baseline tuple length {len(baseline)} != channels {x.shape[1]}")
        rgb = torch.tensor(baseline, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        return rgb.expand_as(x).clone()
    if baseline == "zero":
        return torch.zeros_like(x)
    if baseline == "white":
        return torch.ones_like(x)
    if baseline == "mean":
        return x.mean(dim=(-2, -1), keepdim=True).expand_as(x).clone()
    if baseline == "blur":
        return gaussian_blur(x, sigma=blur_sigma)
    raise ValueError(f"Unknown baseline {baseline!r}; expected 'zero', 'white', 'mean', 'blur', float, RGB tuple, or Tensor")


def reduce_channels(attr: Tensor, reduction: str = "max_abs") -> Tensor:
    """Collapse channel dimension `[B, C, H, W]` -> `[B, H, W]`."""
    if reduction == "max_abs":
        return attr.abs().max(dim=1).values
    if reduction == "sum":
        return attr.sum(dim=1)
    if reduction == "abs_sum":
        return attr.abs().sum(dim=1)
    if reduction == "mean":
        return attr.mean(dim=1)
    if reduction == "l2":
        return attr.pow(2).sum(dim=1).sqrt()
    raise ValueError(f"Unknown channel reduction {reduction!r}; choose from max_abs, sum, abs_sum, mean, l2")


class Explainer:
    """Base interface for attribution explainers."""

    signed: bool = False
    class_specific: bool = True

    def __init__(self, model: Classifier):
        self.model = model

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        """Compute spatial attribution maps `[B, H, W]` for RGB batch `x` `[B, 3, H, W]`."""
        raise NotImplementedError

    def __call__(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        return self.explain(x, target=target)
