"""Datasets. Each one returns a torch Dataset; its size settings (slide/tile size,
pyramid level, ...) are keyword arguments, so they live in the config.

To add one: write it in a new file here, add it to DATASETS and pick it in a
config with `data: {name: <key>, ...}`.
"""
from torch.utils.data import Dataset

from .tiles import Tiles

DATASETS = {
    "tiles": Tiles,           # one tile -> benign/G3/G4/G5 (+ its mask)
}


def build_dataset(name: str, **kwargs) -> Dataset:
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}, choose from {list(DATASETS)}")
    return DATASETS[name](**kwargs)
