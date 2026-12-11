"""Lay the shared tile grids over every processed slide (from WaveletPANDA's
scripts/data.py `tile` and src/data/tiles.py `grid_rows`, code unchanged).

Writes one CSV per grid size (level-0 pixels) to data/tiles/: grid256.csv
(124 µm cells), grid512.csv (249 µm) and grid1024.csv (498 µm).

uv run python scripts/data/tiling.py [256 ...]   # default all three
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openslide
import pandas as pd
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIN_TISSUE = 0.5            # keep cells that are at least half tissue
MIN_PATTERN = 0.05          # a pattern counts if it covers >= 5% of the annotated tissue


def otsu(values: np.ndarray) -> float:
    """Otsu threshold of uint8 values."""
    hist = np.bincount(values.ravel(), minlength=256).astype(float)
    weight = np.cumsum(hist)
    mean = np.cumsum(hist * np.arange(256))
    between = (mean[-1] * weight - mean * weight[-1]) ** 2 / (weight * (weight[-1] - weight) + 1e-12)
    return float(np.argmax(between))


def tile_label(fractions: np.ndarray, tissue: float) -> str:
    """Highest Gleason pattern covering >= MIN_PATTERN of the annotated tissue,
    'benign' without cancer, '' when unclear or mostly unannotated."""
    annotated = 1 - fractions[0]  # mask 0 = background or unknown
    if annotated < MIN_TISSUE * tissue or annotated == 0:
        return ""
    if fractions[3:].sum() == 0:
        return "benign"
    for grade in (5, 4, 3):
        if fractions[grade] >= MIN_PATTERN * annotated:
            return str(grade)
    return ""


def grid_rows(image_path, mask_path, sizes=(512, 1024)) -> dict[int, list[dict]]:
    """Cells of a non-overlapping level-0 grid per cell size.

    Tissue comes from the image (Otsu on saturation at level 2, closed with a
    5 px ~ 39 µm filter so gland lumens count as tissue), never from the mask.
    The mask only gives the class fractions f0..f5 (level 1, exact labels).
    """
    slide, mask = openslide.OpenSlide(image_path), openslide.OpenSlide(mask_path)
    thumb = slide.read_region((0, 0), 2, slide.level_dimensions[2]).convert("RGB")
    saturation = np.asarray(thumb.convert("HSV"))[..., 1]
    tissue = Image.fromarray(((saturation > otsu(saturation)) * 255).astype(np.uint8))
    tissue = np.asarray(tissue.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))) > 0
    labels = np.asarray(mask.read_region((0, 0), 1, mask.level_dimensions[1]))[..., 0]
    down2, down1 = round(slide.level_downsamples[2]), round(mask.level_downsamples[1])

    rows = {}
    for size in sizes:
        c2, c1 = size // down2, size // down1  # cell size at level 2 and level 1
        n_y = min(tissue.shape[0] // c2, labels.shape[0] // c1)
        n_x = min(tissue.shape[1] // c2, labels.shape[1] // c1)
        cell_tissue = tissue[:n_y * c2, :n_x * c2].reshape(n_y, c2, n_x, c2).mean(axis=(1, 3))
        crop = labels[:n_y * c1, :n_x * c1]
        fractions = np.stack([(crop == k).reshape(n_y, c1, n_x, c1).mean(axis=(1, 3)) for k in range(6)], -1)
        rows[size] = [
            dict(image_id=Path(image_path).stem, x=j * size, y=i * size, size0=size,
                 tissue=round(float(cell_tissue[i, j]), 4),
                 **{f"f{k}": round(float(fractions[i, j, k]), 4) for k in range(6)},
                 label=tile_label(fractions[i, j], cell_tissue[i, j]))
            for i, j in zip(*np.nonzero(cell_tissue >= MIN_TISSUE))
        ]
    return rows


def tile(sizes):
    image_dir = PROJECT_ROOT / "data/processed/images"
    mask_dir = PROJECT_ROOT / "data/processed/masks"
    out_dir = PROJECT_ROOT / "data/tiles"
    out_dir.mkdir(exist_ok=True)

    images = sorted(image_dir.glob("*.tiff"))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda p: grid_rows(p, mask_dir / f"{p.stem}_mask.tiff", sizes), images))

    for size in sizes:
        cells = pd.DataFrame([row for rows in results for row in rows[size]])
        cells.to_csv(out_dir / f"grid{size}.csv", index=False)
        per_slide = cells.groupby("image_id").size()
        print(f"grid{size}: {len(cells)} tiles from {per_slide.size} slides "
              f"(median {per_slide.median():.0f} per slide), labels: {cells.label.value_counts().to_dict()}")


if __name__ == "__main__":
    tile([int(s) for s in sys.argv[1:]] or [256, 512, 1024])
