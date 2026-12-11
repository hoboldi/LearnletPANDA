import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Normalize(nn.Module):
    """RGB in [0, 1] -> the backbone's own input space."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std


class Classifier(nn.Module):
    """normalize -> backbone (image -> pooled features) -> head (linear, or an MLP with `head_hidden`).

    Maps images [B, 3, H, W] of any size to logits [B, num_classes], or to the
    pooled features [B, D] when num_classes=0. What explainers can rely on:

    - Inputs are RGB in [0, 1] and nothing is clamped or resized inside, so every
      explanation lives in the same image space, and images decoded from masked
      wavelet/Learnlet coefficients (slightly outside [0, 1]) still work.
    - Gradients reach the input even when the backbone is frozen.
    - Grad-CAM-like methods hook `cam_layer`; `to_grid` turns its output into a
      map [B, C, h, w], and `to_pixels` puts a grid map [B, h, w] back onto the
      input pixels [B, H, W].
    """

    def __init__(self, backbone: nn.Module, num_features: int, num_classes: int, mean, std, freeze: bool, head_hidden: int = 0):
        super().__init__()
        self.normalize = Normalize(mean, std)
        self.backbone = backbone.requires_grad_(not freeze)
        if not num_classes:
            self.head = nn.Identity()
        elif head_hidden:  # MLP head: Linear - ReLU - Linear
            self.head = nn.Sequential(nn.Linear(num_features, head_hidden), nn.ReLU(), nn.Linear(head_hidden, num_classes))
        else:
            self.head = nn.Linear(num_features, num_classes)
        self.freeze = freeze

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.backbone(self.normalize(x)))

    def train(self, mode: bool = True):
        """A frozen backbone stays in eval mode, so its BatchNorm statistics never change."""
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    @property
    def cam_layer(self) -> nn.Module:
        raise NotImplementedError

    def to_grid(self, activation: Tensor, size) -> Tensor:
        """Output of `cam_layer` for an input of `size` (H, W) -> [B, C, h, w]. CNNs: already a map."""
        return activation

    def to_pixels(self, grid: Tensor, size) -> Tensor:
        """Grid map [B, h, w] -> [B, H, W] on the input pixels."""
        return F.interpolate(grid[:, None], size=tuple(size), mode="bilinear", align_corners=False)[:, 0]
