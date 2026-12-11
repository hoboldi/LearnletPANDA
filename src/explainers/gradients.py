"""Input-gradient explainers built on Captum: SmoothGrad and Integrated Gradients.

Both work on any `Classifier` (ResNet-50, ViT-S/16, CLAM), including frozen backbones,
because gradients propagate through `Classifier.normalize` to `x`.
"""
import torch
from captum.attr import IntegratedGradients as CaptumIG
from captum.attr import NoiseTunnel, Saliency
from torch import Tensor

from src.models.base import Classifier
from .base import Explainer, eval_mode, forward_scores, make_baseline, reduce_channels, resolve_target


class SmoothGrad(Explainer):
    """SmoothGrad (Smilkov et al., 2017): averaged input gradients under Gaussian noise.

    Supports `nt_type="smoothgrad"` (mean), `"smoothgrad_sq"` (mean of squares), and
    `"vargrad"` (variance) via Captum's `NoiseTunnel(Saliency(...))`.
    """

    def __init__(
        self,
        model: Classifier,
        n_samples: int = 50,
        noise_level: float = 0.15,
        relative_noise: bool = True,
        nt_type: str = "smoothgrad",
        absolute: bool = True,
        reduction: str = "max_abs",
        use_softmax: bool = False,
        batch_size: int | None = 16,
        seed: int | None = 0,
    ):
        super().__init__(model)
        if nt_type not in ("smoothgrad", "smoothgrad_sq", "vargrad"):
            raise ValueError(f"nt_type must be smoothgrad, smoothgrad_sq or vargrad, not {nt_type!r}")
        self.n_samples = n_samples
        self.noise_level = noise_level
        self.relative_noise = relative_noise
        self.nt_type = nt_type
        self.absolute = absolute
        self.reduction = reduction
        self.use_softmax = use_softmax
        self.batch_size = batch_size
        self.seed = seed
        self.signed = (nt_type == "smoothgrad") and (not absolute) and (reduction in ("sum", "mean"))

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        with eval_mode(self.model):
            tgt = resolve_target(self.model, x, target)
            saliency = Saliency(lambda inp: forward_scores(self.model, inp, self.use_softmax))
            tunnel = NoiseTunnel(saliency)

            if self.relative_noise:
                span = float((x.max() - x.min()).item())
                stdevs = self.noise_level * (span if span > 0 else 1.0)
            else:
                stdevs = self.noise_level

            devices = [x.device] if x.is_cuda else []
            with torch.random.fork_rng(devices=devices, enabled=self.seed is not None):
                if self.seed is not None:
                    torch.manual_seed(self.seed)
                x_in = x.detach().requires_grad_(True)
                attr = tunnel.attribute(
                    x_in,
                    nt_type=self.nt_type,
                    nt_samples=self.n_samples,
                    nt_samples_batch_size=self.batch_size,
                    stdevs=stdevs,
                    target=tgt,
                    abs=self.absolute,
                )
        return reduce_channels(attr.detach(), self.reduction).float()


class IntegratedGradients(Explainer):
    """Integrated Gradients (Sundararajan et al., ICML 2017).

    Default `reduction="sum"` preserves completeness: sum_ij attr[i,j] ≈ f(x) - f(baseline).
    For brightfield H&E histopathology tiles, `baseline="white"` (glass background) or
    `baseline="blur"` is often preferable to `baseline="zero"` (black).
    """

    signed: bool = True

    def __init__(
        self,
        model: Classifier,
        n_steps: int = 50,
        baseline: str | float | tuple[float, float, float] | Tensor = "zero",
        blur_sigma: float = 10.0,
        method: str = "gausslegendre",
        reduction: str = "sum",
        use_softmax: bool = False,
        internal_batch_size: int | None = 16,
    ):
        super().__init__(model)
        self.n_steps = n_steps
        self.baseline = baseline
        self.blur_sigma = blur_sigma
        self.method = method
        self.reduction = reduction
        self.use_softmax = use_softmax
        self.internal_batch_size = internal_batch_size
        self.signed = reduction in ("sum", "mean")

    def explain(self, x: Tensor, target: Tensor | int | None = None) -> Tensor:
        with eval_mode(self.model):
            tgt = resolve_target(self.model, x, target)
            base = make_baseline(x, self.baseline, blur_sigma=self.blur_sigma)
            ig = CaptumIG(lambda inp: forward_scores(self.model, inp, self.use_softmax))
            x_in = x.detach().requires_grad_(True)
            attr = ig.attribute(
                x_in,
                baselines=base,
                target=tgt,
                n_steps=self.n_steps,
                method=self.method,
                internal_batch_size=self.internal_batch_size,
            )
        return reduce_channels(attr.detach(), self.reduction).float()
