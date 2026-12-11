"""Attention map explainer for tile-level CLAM models."""
import torch
from torch import Tensor

from src.models.mil import CLAM
from .base import Explainer, eval_mode


class CLAMExplainer(Explainer):
    """Attention-weight explanation for a `CLAM` model (Lu et al., Nat Biomed Eng 2021).

    Class-specific for CLAM-MB (`multi_branch=True`); class-agnostic for CLAM-SB.
    """

    signed: bool = False

    def __init__(self, model: CLAM, raw: bool = False, normalize: str = "none", upsample: bool = True):
        if not isinstance(model, CLAM):
            raise TypeError(f"CLAMExplainer requires a CLAM model, got {type(model).__name__}")
        if normalize not in ("none", "minmax", "sum"):
            raise ValueError(f"normalize must be 'none', 'minmax', or 'sum', not {normalize!r}")
        super().__init__(model)
        self.raw = raw
        self.normalize = normalize
        self.upsample = upsample
        self.signed = raw and normalize == "none"
        self.class_specific = bool(model.multi_branch)

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        with eval_mode(self.model), torch.no_grad():
            grid = self.model.attention_maps(x, target=target, raw=self.raw).float()
            if self.normalize == "minmax":
                flat = grid.flatten(1)
                lo = flat.min(dim=1).values[:, None, None]
                hi = flat.max(dim=1).values[:, None, None]
                grid = (grid - lo) / (hi - lo).clamp(min=1e-12)
            elif self.normalize == "sum":
                grid = grid / grid.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            if self.upsample:
                return self.model.to_pixels(grid, x.shape[-2:]).float().detach()
            return grid.detach()
