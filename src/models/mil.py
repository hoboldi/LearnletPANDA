"""Tile-level Clustering-Constrained Attention MIL (CLAM) model.

Treats the spatial feature grid of a tile (ResNet-50 `layer4` feature map or ViT-S/16
patch tokens) as a bag of instances and pools them with learnable attention plus
instance-level clustering supervision (Lu et al., Nature Biomedical Engineering 2021).

Subclasses `Classifier`, takes RGB tiles `[B, 3, H, W]` in `[0, 1]`, trains directly
with `scripts/training/train.py`, and exposes `attention_maps(x, target=...)` for explanation.
"""
import math

import timm
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import Classifier
from .resnet import LUNIT_RESNET50
from .vit import LUNIT_VIT_S16


def _build_mil_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    if name == "resnet50":
        backbone = timm.create_model(LUNIT_RESNET50, pretrained=pretrained, num_classes=0)
        return backbone, 0
    if name == "vit_s16":
        backbone = timm.create_model(
            LUNIT_VIT_S16, pretrained=pretrained, num_classes=0,
            dynamic_img_size=True, dynamic_img_pad=True,
        )
        return backbone, backbone.patch_embed.patch_size[0]
    raise ValueError(f"Unsupported MIL backbone {name!r}, choose 'resnet50' or 'vit_s16'")


class _AttentionNet(nn.Module):
    """Standard (tanh) or gated (tanh * sigmoid) MIL attention network."""

    def __init__(self, in_dim: int, attn_dim: int, branches: int = 1, gated: bool = True, dropout: float = 0.25):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(in_dim, attn_dim), nn.Tanh(), nn.Dropout(dropout))
        self.u = nn.Sequential(nn.Linear(in_dim, attn_dim), nn.Sigmoid(), nn.Dropout(dropout)) if gated else None
        self.w = nn.Linear(attn_dim, branches)

    def forward(self, h: Tensor) -> Tensor:
        """h: [B, N, D] -> raw attention logits [B, branches, N]."""
        a = self.v(h)
        if self.u is not None:
            a = a * self.u(h)
        return self.w(a).transpose(1, 2)


def _binary_smooth_top1_svm(logits: Tensor, target: Tensor, tau: float = 1.0) -> Tensor:
    """Smooth top-1 SVM loss for binary classification (Berrada et al. 2018; Lu et al. 2021)."""
    pos = logits.gather(1, target[:, None]).squeeze(1)
    neg = logits.gather(1, (1 - target)[:, None]).squeeze(1)
    return (tau * F.softplus((neg - pos + 1.0) / tau)).mean()


class CLAM(Classifier):
    """Clustering-Constrained Attention MIL (Lu et al., Nature Biomedical Engineering 2021).

    Supports both multi-branch (`multi_branch=True`, CLAM-MB, one attention branch and
    classifier per class) and single-branch (`multi_branch=False`, CLAM-SB) variants.
    During training, `forward_with_aux(x, y)` computes the instance-level clustering loss
    on the top-k and bottom-k attended instances per tile.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        num_classes: int = 4,
        pretrained: bool = True,
        freeze: bool = True,
        embed_dim: int = 512,
        attn_dim: int = 256,
        gated: bool = True,
        dropout: float = 0.25,
        multi_branch: bool = True,
        k_sample: int = 8,
        inst_loss_weight: float = 0.3,
        inst_loss: str = "svm",
        svm_tau: float = 1.0,
        subtyping: bool = True,
    ):
        if inst_loss not in ("svm", "ce"):
            raise ValueError(f"inst_loss must be 'svm' or 'ce', not {inst_loss!r}")
        bb, patch_size = _build_mil_backbone(backbone, pretrained)
        cfg = bb.pretrained_cfg
        super().__init__(bb, embed_dim, num_classes, cfg["mean"], cfg["std"], freeze, head_hidden=0)

        self.backbone_name = backbone
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.multi_branch = multi_branch
        self.k_sample = k_sample
        self.inst_loss_weight = inst_loss_weight
        self.inst_loss_type = inst_loss
        self.svm_tau = svm_tau
        self.subtyping = subtyping

        self.proj = nn.Sequential(nn.Linear(bb.num_features, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        branches = num_classes if multi_branch else 1
        self.attention = _AttentionNet(embed_dim, attn_dim, branches=branches, gated=gated, dropout=dropout)
        if multi_branch:
            self.head = nn.ModuleList([nn.Linear(embed_dim, 1) for _ in range(num_classes)])
        self.instance_classifiers = nn.ModuleList([nn.Linear(embed_dim, 2) for _ in range(num_classes)])

    def _extract_instances(self, x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        """Input [B, 3, H, W] -> projected instance bag [B, N, embed_dim] and grid (h, w)."""
        feats = self.backbone.forward_features(self.normalize(x))
        if self.backbone_name == "resnet50":
            _, _, h, w = feats.shape
            tokens = feats.flatten(2).transpose(1, 2)  # [B, h*w, C]
        else:
            h, w = (math.ceil(s / self.patch_size) for s in x.shape[-2:])
            tokens = feats[:, self.backbone.num_prefix_tokens:]  # [B, h*w, C]
        return self.proj(tokens), (h, w)

    @property
    def cam_layer(self) -> nn.Module:
        if self.backbone_name == "resnet50":
            return self.backbone.layer4
        return self.backbone.blocks[-1].norm1

    def to_grid(self, activation: Tensor, size) -> Tensor:
        if self.backbone_name == "resnet50":
            return activation
        h, w = (math.ceil(s / self.patch_size) for s in size)
        patches = activation[:, self.backbone.num_prefix_tokens:]
        return patches.transpose(1, 2).reshape(len(patches), -1, h, w)

    def to_pixels(self, grid: Tensor, size) -> Tensor:
        if self.backbone_name == "resnet50":
            return super().to_pixels(grid, size)
        pixels = F.interpolate(grid[:, None], scale_factor=self.patch_size, mode="bilinear", align_corners=False)
        return pixels[:, 0, :size[0], :size[1]]

    def _classify_bags(self, bags: Tensor) -> Tensor:
        if self.multi_branch:
            return torch.cat([clf(bags[:, c]) for c, clf in enumerate(self.head)], dim=1)
        return self.head(bags[:, 0])

    def _forward_bag(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, tuple[int, int]]:
        h, grid_hw = self._extract_instances(x)
        a_raw = self.attention(h)          # [B, branches, N]
        a = F.softmax(a_raw, dim=-1)       # [B, branches, N]
        bags = torch.bmm(a, h)             # [B, branches, embed_dim]
        logits = self._classify_bags(bags) # [B, num_classes]
        return logits, h, a_raw, grid_hw

    def _inst_criterion(self, logits: Tensor, target: Tensor) -> Tensor:
        if self.inst_loss_type == "svm":
            return _binary_smooth_top1_svm(logits, target, tau=self.svm_tau)
        return F.cross_entropy(logits, target)

    def _instance_clustering_loss(self, h: Tensor, a_raw: Tensor, y: Tensor) -> Tensor:
        """Instance-level clustering loss on top-k / bottom-k attended instances."""
        b, _, n = a_raw.shape
        k = max(1, min(self.k_sample, n // 2))
        losses = []
        for i in range(b):
            yi = int(y[i].item())
            hi = h[i]  # [N, embed_dim]
            for c, clf in enumerate(self.instance_classifiers):
                scores = a_raw[i, c] if self.multi_branch else a_raw[i, 0]
                if c == yi:
                    top_idx = torch.topk(scores, k, largest=True).indices
                    bot_idx = torch.topk(scores, k, largest=False).indices
                    feats = torch.cat([hi[top_idx], hi[bot_idx]], dim=0)
                    targets = torch.cat([
                        torch.ones(k, dtype=torch.long, device=h.device),
                        torch.zeros(k, dtype=torch.long, device=h.device),
                    ])
                    losses.append(self._inst_criterion(clf(feats), targets))
                elif self.subtyping:
                    top_idx = torch.topk(scores, k, largest=True).indices
                    targets = torch.zeros(k, dtype=torch.long, device=h.device)
                    losses.append(self._inst_criterion(clf(hi[top_idx]), targets))
        return torch.stack(losses).mean() if losses else h.new_tensor(0.0)

    def forward(self, x: Tensor) -> Tensor:
        logits, _, _, _ = self._forward_bag(x)
        return logits

    def forward_with_aux(self, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor, float]:
        """Returns `(logits, instance_loss, inst_loss_weight)` for joint training."""
        logits, h, a_raw, _ = self._forward_bag(x)
        inst_loss = self._instance_clustering_loss(h, a_raw, y)
        return logits, inst_loss, self.inst_loss_weight

    def attention_maps(self, x: Tensor, target: Tensor | int | None = None, raw: bool = False) -> Tensor:
        """Returns [B, h, w] attention map for `target` class (predicted class if None).

        For CLAM-MB, selects the class-specific attention branch. For CLAM-SB, returns the
        shared attention branch.
        """
        logits, _, a_raw, (h, w) = self._forward_bag(x)
        if self.multi_branch:
            if target is None:
                idx = logits.argmax(dim=1)
            elif isinstance(target, int):
                idx = torch.full((len(x),), target, dtype=torch.long, device=x.device)
            else:
                idx = target.to(device=x.device, dtype=torch.long)
            selected = a_raw[torch.arange(len(x), device=x.device), idx]  # [B, N]
        else:
            selected = a_raw[:, 0]
        scores = selected if raw else F.softmax(selected, dim=-1)
        return scores.reshape(len(x), h, w)
