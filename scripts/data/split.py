"""Fixed 5-fold split of the processed slides, stratified by ISUP grade
(from WaveletPANDA's scripts/data.py, code unchanged).

PANDA has no patient IDs, so biopsies of one patient can end up in different
folds; keeping the split fixed gives every model the same (small) optimism.
Writes data/splits.csv (image_id, isup_grade, fold).

uv run python scripts/data/split.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
N_FOLDS = 5


def split():
    slides = pd.read_csv(PROJECT_ROOT / "data/raw/train.csv")
    kept = {p.stem for p in (PROJECT_ROOT / "data/processed/images").glob("*.tiff")}
    slides = slides[slides.image_id.isin(kept)][["image_id", "isup_grade"]].reset_index(drop=True)

    rng = np.random.default_rng(0)
    slides["fold"] = -1
    for _, group in slides.groupby("isup_grade"):
        order = rng.permutation(group.index)
        slides.loc[order, "fold"] = np.arange(len(order)) % N_FOLDS

    slides.to_csv(PROJECT_ROOT / "data/splits.csv", index=False)
    print(pd.crosstab(slides.isup_grade, slides.fold))


if __name__ == "__main__":
    split()
