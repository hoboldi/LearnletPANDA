#!/bin/bash
# Train every config in configs/complete_finetune and configs/head_finetune as one SLURM array,
# at most 4 jobs at once (%4). Submit from the project root on cc-gpu01-l01:
#   sbatch jobs/train.sh            # start: a new MLflow run per config
#   sbatch jobs/train.sh resume     # continue each config's latest run from its last.pt
#   sbatch --array=3 jobs/train.sh  # only task 3 (index into CONFIGS below)
# train.py writes last.pt on SIGTERM, so a run stopped at the time limit can be resumed.
# Log: logs/train_<array job id>_<task id>.out
#SBATCH --job-name=train
#SBATCH --array=0-11%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1  # uv

CONFIGS=(configs/complete_finetune/*.yaml configs/head_finetune/*.yaml)
config=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
echo "$config on $(hostname)"

nvidia-smi
uv run python -c "import torch; assert torch.cuda.is_available(), torch.version.cuda"  # stop here rather than run on the CPU
exec uv run python scripts/training/train.py "$config" "$@"  # exec: SIGTERM reaches train.py
