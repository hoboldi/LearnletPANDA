"""Tiles of the shared grids, read on the fly from the slides (from WaveletPANDA's
src/data/tiles.py, code unchanged; its grid making is in scripts/data/tiling.py and its
explanation ground truth is left out until there is evaluation).

`scripts/data/tiling.py` lays square grids over every slide (one CSV per grid). The
datasets read the cells at any resolution `mpp`, so the grid (field of view) and the
resolution are both config choices.
"""
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEVEL0_MPP = 0.486          # µm per pixel at PANDA level 0
LABELS = {"benign": 0, "3": 1, "4": 2, "5": 3}  # tile classes: benign, Gleason 3/4/5
SLIDE_CACHE = 64 << 20      # bytes of decoded slide tiles kept per process, shared by all its slides
                            # (OpenSlide's default, 32 MiB per slide, ran 8 workers past 64 GB)
COLOR_JITTER = 0.0          # off, as in Kabir et al. (2025); e.g. 0.05 scales/shifts stain amounts by up to 5% (sweep)

# Ruifrok & Johnston (2001) stain vectors in optical density (rows: haematoxylin, eosin, DAB),
# the same matrix as scikit-image's rgb2hed.
RGB_FROM_HED = torch.tensor([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = torch.linalg.inv(RGB_FROM_HED)


def augment(image: torch.Tensor, mask: torch.Tensor | None = None, jitter: float = COLOR_JITTER):
    """One of the 8 flips/90° rotations (the same for image and mask), plus HED colour jitter if `jitter` > 0."""
    k, flip = int(torch.randint(4, ())), bool(torch.rand(()) < 0.5)
    image = torch.rot90(image, k, (1, 2))
    image = image.flip(2) if flip else image
    if jitter:
        density = -torch.log(image.clamp(min=1 / 255))
        stains = torch.einsum("chw,cd->dhw", density, HED_FROM_RGB)
        scale, shift = 1 + jitter * (2 * torch.rand(3) - 1), jitter * (2 * torch.rand(3) - 1)
        stains = stains * scale[:, None, None] + shift[:, None, None]
        image = torch.exp(-torch.einsum("dhw,dc->chw", stains, RGB_FROM_HED)).clamp(0, 1)
    if mask is None:
        return image
    mask = torch.rot90(mask, k, (0, 1))
    return image, (mask.flip(1) if flip else mask)


class Tiles(Dataset):
    """Labelled tiles of one grid CSV: (image [3, H, W], class 0-3 = benign/G3/G4/G5, mask [H, W]).

    Slides are opened lazily (one handle per worker, one tile cache per worker).
    """

    def __init__(self, grid, mpp=0.97, folds=None, root="data/processed", splits="data/splits.csv", augment=False):
        self.root = PROJECT_ROOT / root
        self.augment = augment  # training only; explanations are scored on un-augmented tiles
        self.factor = max(1, round(mpp / LEVEL0_MPP))  # level-0 pixels per output pixel
        cells = pd.read_csv(PROJECT_ROOT / grid, dtype={"image_id": str, "label": str})
        self.splits = pd.read_csv(PROJECT_ROOT / splits, dtype={"image_id": str}).set_index("image_id")
        if folds is not None:
            cells = cells[cells.image_id.map(self.splits.fold).isin(folds)]
        self.cells = cells[cells.label.notna()].reset_index(drop=True)
        self._slides, self._cache = {}, None

    def _open(self, image_id, mask=False):
        key = (image_id, mask)
        if key not in self._slides:
            name = f"masks/{image_id}_mask.tiff" if mask else f"images/{image_id}.tiff"
            self._cache = self._cache or openslide.OpenSlideCache(SLIDE_CACHE)  # made here: workers can't receive one
            self._slides[key] = openslide.OpenSlide(self.root / name)
            self._slides[key].set_cache(self._cache)
        return self._slides[key]

    def read(self, cell) -> torch.Tensor:
        """RGB [3, H, W] in [0, 1]; H = size0 / factor, averaged over factor x factor pixels."""
        region = self._open(cell.image_id).read_region((int(cell.x), int(cell.y)), 0, (int(cell.size0),) * 2)
        rgb = np.asarray(region.convert("RGB"), dtype=np.float32) / 255
        n, f = int(cell.size0) // self.factor, self.factor
        rgb = rgb.reshape(n, f, n, f, 3).mean(axis=(1, 3))
        return torch.from_numpy(rgb).permute(2, 0, 1)

    def read_mask(self, cell) -> torch.Tensor:
        """Mask labels [H, W] (0-5), reduced by majority vote over factor x factor pixels."""
        region = self._open(cell.image_id, mask=True).read_region((int(cell.x), int(cell.y)), 0, (int(cell.size0),) * 2)
        labels = np.asarray(region)[..., 0]
        n, f = int(cell.size0) // self.factor, self.factor
        votes = np.stack([(labels == k).reshape(n, f, n, f).sum(axis=(1, 3)) for k in range(6)])
        return torch.from_numpy(votes.argmax(0))

    def __len__(self):
        return len(self.cells)

    def __getitem__(self, i):
        cell = self.cells.iloc[i]
        image, mask = self.read(cell), self.read_mask(cell)
        if self.augment:
            image, mask = augment(image, mask)
        return image, LABELS[cell.label], mask


def balanced_sampler(tiles: Tiles, num_samples: int, generator=None) -> WeightedRandomSampler:
    """Draws `num_samples` tiles with equal probability per class (benign tiles outnumber the rest)."""
    labels = torch.tensor(tiles.cells.label.map(LABELS).values)
    return WeightedRandomSampler(1.0 / torch.bincount(labels).float()[labels], num_samples, generator=generator)

