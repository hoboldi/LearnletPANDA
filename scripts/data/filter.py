"""Filter out the wrong WSIs -> data/processed (from WaveletPANDA's scripts/data.py, code unchanged).

Based on Kabir et al. (https://doi.org/10.1007/s10278-025-01429-2). Needs
data/clean_file_list.csv and data/PANDA_Suspicious_Slides.csv next to data/raw.

uv run python scripts/data/filter.py
"""
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # whole-slide masks are bigger than PIL's safety limit

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def mask_gleason_score(mask_path):
    """Gleason score from the mask: the largest pattern plus the second largest
    if it covers more than 5% of the tumour, otherwise the largest twice."""
    mask = Image.open(mask_path)
    mask.seek(1)  # level 1 (4x smaller) keeps the exact labels
    labels = np.asarray(mask)[..., 0]  # the label is stored in the red channel
    areas = np.bincount(labels.ravel(), minlength=6)[3:6]  # Gleason 3, 4, 5
    patterns = sorted(((area, grade) for grade, area in zip((3, 4, 5), areas) if area > 0), reverse=True)
    if not patterns:
        return "negative"
    primary = patterns[0][1]
    if len(patterns) > 1 and patterns[1][0] > 0.05 * areas.sum():
        return f"{primary}+{patterns[1][1]}"
    return f"{primary}+{primary}"


def filter_slides():
    # Cleaning 1: keep only the Radboud slides from the clean file list
    image_list = pd.read_csv(PROJECT_ROOT / "data/clean_file_list.csv")
    image_list = image_list[image_list['data_provider'] == "radboud"]

    # Cleaning 2: drop the slides listed as suspicious
    suspicious_list = pd.read_csv(PROJECT_ROOT / "data/PANDA_Suspicious_Slides.csv")
    image_list = image_list[~image_list['image_id'].isin(suspicious_list['image_id'])]

    image_dir = Path(PROJECT_ROOT / "data/raw/images")
    mask_dir = Path(PROJECT_ROOT / "data/raw/masks")

    image_dst = Path(PROJECT_ROOT / "data/processed/images")
    mask_dst = Path(PROJECT_ROOT / "data/processed/masks")

    image_dst.mkdir(exist_ok=True)
    mask_dst.mkdir(exist_ok=True)

    for image in image_list['image_id']:
        src = Path(image_dir / (image + ".tiff"))
        dst = Path(image_dst / (image + ".tiff"))

        if not dst.exists():
            shutil.copy2(src, dst)

    for mask in image_list['image_id']:
        src = Path(mask_dir / (mask + "_mask.tiff"))
        dst = Path(mask_dst / (mask + "_mask.tiff"))

        if not dst.exists():
            shutil.copy2(src, dst)

    # Cleaning 3: drop the slides whose mask disagrees with their Gleason score
    mask_paths = [mask_dst / (image + "_mask.tiff") for image in image_list['image_id']]
    with ThreadPoolExecutor(8) as pool:
        image_list['mask_gleason_score'] = list(pool.map(mask_gleason_score, mask_paths))
    mismatch = image_list[image_list['mask_gleason_score'] != image_list['gleason_score']]
    mismatch[['image_id', 'isup_grade', 'gleason_score', 'mask_gleason_score']].to_csv(
        PROJECT_ROOT / "data/mask_mismatch_slides.csv", index=False)

    for image in mismatch['image_id']:
        Path(image_dst / (image + ".tiff")).unlink(missing_ok=True)
        Path(mask_dst / (image + "_mask.tiff")).unlink(missing_ok=True)

    print(f"Kept {len(image_list) - len(mismatch)} slides, removed {len(mismatch)} "
          f"(listed in data/mask_mismatch_slides.csv)")


if __name__ == "__main__":
    filter_slides()
