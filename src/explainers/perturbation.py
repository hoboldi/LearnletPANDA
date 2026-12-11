"""Model-agnostic perturbation explainers: KernelSHAP and RISE.

Both work on any `Classifier` (ResNet-50, ViT-S/16, CLAM). KernelSHAP uses Captum
over SLIC superpixels (or regular square patch grids); RISE uses batched PyTorch
random mask sampling per Petsiuk et al. (BMVC 2018).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import KernelShap as CaptumKernelShap
from skimage.segmentation import slic
from torch import Tensor

from src.models.base import Classifier
from .base import Explainer, eval_mode, forward_scores, make_baseline, resolve_target


def segment_image(
    image: Tensor,
    method: str = "slic",
    n_segments: int = 64,
    compactness: float = 10.0,
    grid_size: int = 8,
) -> Tensor:
    """Create a 2-D integer superpixel / grid feature mask `[H, W]` with labels `0..K-1`."""
    h, w = image.shape[-2:]
    if method == "slic":
        img_hwc = image.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        labels = slic(img_hwc, n_segments=n_segments, compactness=compactness, start_label=0)
        return torch.from_numpy(labels.astype(np.int64)).to(image.device)
    if method == "grid":
        rows = (torch.arange(h, device=image.device) * grid_size) // h
        cols = (torch.arange(w, device=image.device) * grid_size) // w
        return rows[:, None] * grid_size + cols[None, :]
    raise ValueError(f"Unknown segmentation {method!r}; choose 'slic' or 'grid'")


class KernelSHAP(Explainer):
    """KernelSHAP (Lundberg & Lee, NeurIPS 2017) over superpixels or grids via Captum."""

    signed: bool = True

    def __init__(
        self,
        model: Classifier,
        n_samples: int = 500,
        segmentation: str = "slic",
        n_segments: int = 64,
        compactness: float = 10.0,
        grid_size: int = 8,
        baseline: str | float | tuple[float, float, float] | Tensor = "mean",
        blur_sigma: float = 10.0,
        perturbations_per_eval: int = 32,
        use_softmax: bool = True,
        seed: int | None = 0,
    ):
        super().__init__(model)
        self.n_samples = n_samples
        self.segmentation = segmentation
        self.n_segments = n_segments
        self.compactness = compactness
        self.grid_size = grid_size
        self.baseline = baseline
        self.blur_sigma = blur_sigma
        self.perturbations_per_eval = perturbations_per_eval
        self.use_softmax = use_softmax
        self.seed = seed

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        with eval_mode(self.model), torch.no_grad():
            tgt = resolve_target(self.model, x, target)
            ks = CaptumKernelShap(lambda inp: forward_scores(self.model, inp, self.use_softmax))
            maps = []
            devices = [x.device] if x.is_cuda else []
            with torch.random.fork_rng(devices=devices, enabled=self.seed is not None):
                if self.seed is not None:
                    torch.manual_seed(self.seed)
                for i in range(x.shape[0]):
                    xi = x[i : i + 1]
                    mask = segment_image(
                        xi[0], self.segmentation, self.n_segments, self.compactness, self.grid_size
                    )
                    unique_ids, inv = torch.unique(mask, return_inverse=True)
                    n_feat = int(unique_ids.numel())
                    base = make_baseline(xi, self.baseline, blur_sigma=self.blur_sigma)
                    cls = int(tgt[i].item())

                    if n_feat == 1:
                        # Exact 1-player Shapley value: f(x) - f(baseline).
                        val = forward_scores(self.model, xi, self.use_softmax)[0, cls] - forward_scores(
                            self.model, base, self.use_softmax
                        )[0, cls]
                        maps.append(torch.full_like(mask, val.item(), dtype=torch.float32))
                    elif n_feat == 2:
                        # Exact 2-player Shapley values (Captum KernelShap requires >= 3 features).
                        m0 = (inv == 0).unsqueeze(0).unsqueeze(0).to(dtype=xi.dtype)
                        m1 = 1.0 - m0
                        batch = torch.cat([base, m0 * xi + m1 * base, m1 * xi + m0 * base, xi], dim=0)
                        scores = forward_scores(self.model, batch, self.use_softmax)[:, cls]
                        v_empty, v_0, v_1, v_all = scores[0], scores[1], scores[2], scores[3]
                        phi0 = 0.5 * ((v_0 - v_empty) + (v_all - v_1))
                        phi1 = 0.5 * ((v_1 - v_empty) + (v_all - v_0))
                        maps.append(torch.where(inv == 0, phi0, phi1).float())
                    else:
                        feature_mask = inv.unsqueeze(0).unsqueeze(0).expand_as(xi)
                        attr = ks.attribute(
                            xi,
                            baselines=base,
                            target=cls,
                            feature_mask=feature_mask,
                            n_samples=self.n_samples,
                            perturbations_per_eval=self.perturbations_per_eval,
                            show_progress=False,
                        )
                        maps.append(attr[0, 0])
        return torch.stack(maps, dim=0).float().detach()


class RISE(Explainer):
    """RISE: Randomized Input Sampling for Explanation (Petsiuk et al., BMVC 2018)."""

    signed: bool = False

    def __init__(
        self,
        model: Classifier,
        n_masks: int = 2000,
        grid_size: int = 8,
        p1: float = 0.5,
        baseline: str | float | tuple[float, float, float] | Tensor = "zero",
        blur_sigma: float = 10.0,
        batch_size: int = 64,
        use_softmax: bool = True,
        seed: int | None = 0,
        cache_masks: bool = True,
    ):
        super().__init__(model)
        if not (0.0 < p1 < 1.0):
            raise ValueError(f"p1 must be in (0, 1), got {p1}")
        self.n_masks = n_masks
        self.grid_size = grid_size
        self.p1 = p1
        self.baseline = baseline
        self.blur_sigma = blur_sigma
        self.batch_size = batch_size
        self.use_softmax = use_softmax
        self.seed = seed
        self.cache_masks = cache_masks
        self.signed = not use_softmax
        self._mask_cache: dict[tuple[int, int, torch.device, torch.dtype], Tensor] = {}

    def _generate_masks(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (h, w, device, dtype)
        if self.cache_masks and key in self._mask_cache:
            return self._mask_cache[key]

        cell_h = math.ceil(h / self.grid_size)
        cell_w = math.ceil(w / self.grid_size)
        up_h = (self.grid_size + 1) * cell_h
        up_w = (self.grid_size + 1) * cell_w

        gen = torch.Generator(device="cpu")
        if self.seed is not None:
            gen.manual_seed(self.seed)

        grid = (torch.rand(self.n_masks, 1, self.grid_size, self.grid_size, generator=gen) < self.p1).float()
        up = F.interpolate(grid, size=(up_h, up_w), mode="bilinear", align_corners=False)

        dy = torch.randint(0, cell_h, (self.n_masks,), generator=gen)
        dx = torch.randint(0, cell_w, (self.n_masks,), generator=gen)
        masks = torch.empty((self.n_masks, 1, h, w), dtype=torch.float32)
        for i in range(self.n_masks):
            y0, x0 = int(dy[i]), int(dx[i])
            masks[i] = up[i, :, y0 : y0 + h, x0 : x0 + w]

        masks = masks.to(device=device, dtype=dtype)
        if self.cache_masks:
            self._mask_cache[key] = masks
        return masks

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        h, w = x.shape[-2:]
        with eval_mode(self.model), torch.no_grad():
            tgt = resolve_target(self.model, x, target)
            masks = self._generate_masks(h, w, x.device, x.dtype)  # [N, 1, H, W]
            base = make_baseline(x, self.baseline, blur_sigma=self.blur_sigma)

            out = []
            for i in range(x.shape[0]):
                xi = x[i : i + 1]
                bi = base[i : i + 1]
                cls = int(tgt[i].item())
                sal = torch.zeros((h, w), device=x.device, dtype=torch.float32)
                for start in range(0, self.n_masks, self.batch_size):
                    m = masks[start : start + self.batch_size]
                    perturbed = m * xi + (1.0 - m) * bi
                    scores = forward_scores(self.model, perturbed, self.use_softmax)[:, cls]
                    sal += (scores[:, None, None] * m[:, 0]).sum(dim=0).float()
                out.append(sal / (self.n_masks * self.p1))
        return torch.stack(out, dim=0).detach()
