import math

import timm
import torch.nn.functional as F
from torch import Tensor, nn

from .base import Classifier

LUNIT_VIT_S16 = "hf-hub:1aurent/vit_small_patch16_224.lunit_dino"


class ViT(Classifier):
    """ViT-S/16 pretrained with DINO on histology patches by Lunit (Kang et al., 2023), the
    timm port of 1aurent on Hugging Face, classifying its class token. Frozen by default,
    so only the linear head is trained.

    Normalised with the mean/std of the port's timm config (0.5, 0.5); Lunit publishes none.
    Any input size works: timm pads the right and bottom edges to a multiple of the patch
    size and resizes the position embeddings. Nothing is resized, so µm/px stays the same.
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True, freeze: bool = True, head_hidden: int = 0):
        backbone = timm.create_model(LUNIT_VIT_S16, pretrained=pretrained, num_classes=0,
                                     dynamic_img_size=True, dynamic_img_pad=True)
        cfg = backbone.pretrained_cfg
        super().__init__(backbone, backbone.num_features, num_classes, cfg["mean"], cfg["std"], freeze, head_hidden)
        self.patch_size = backbone.patch_embed.patch_size[0]

    @property
    def cam_layer(self) -> nn.Module:
        # The last block's input: its patch tokens still reach the class token through
        # attention. The patch tokens of the block's output never reach the head.
        return self.backbone.blocks[-1].norm1

    def to_grid(self, activation: Tensor, size) -> Tensor:
        """Tokens [B, N, C] -> [B, C, h, w], dropping the class (and any register) tokens."""
        h, w = (math.ceil(s / self.patch_size) for s in size)
        patches = activation[:, self.backbone.num_prefix_tokens:]
        return patches.transpose(1, 2).reshape(len(patches), -1, h, w)

    def to_pixels(self, grid: Tensor, size) -> Tensor:
        """One token per patch_size x patch_size pixels; the padded edge is cut off."""
        pixels = F.interpolate(grid[:, None], scale_factor=self.patch_size, mode="bilinear", align_corners=False)
        return pixels[:, 0, :size[0], :size[1]]
