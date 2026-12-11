"""Download PANDA from Kaggle (from WaveletPANDA's scripts/data.py, code unchanged).

To use this, accept the competition rules and use the Kaggle API.
See https://www.kaggle.com/docs/api#auth and https://www.kaggle.com/c/prostate-cancer-grade-assessment/

Set the path with: KAGGLEHUB_CACHE=path uv run python scripts/data/download.py
"""
import kagglehub

path = kagglehub.competition_download('prostate-cancer-grade-assessment')
print("Path to competition files:", path)
