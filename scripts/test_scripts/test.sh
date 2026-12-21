#!/usr/bin/env bash

#SBATCH --cpus-per-task 1
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 4:00:00
#SBATCH --gres gpu:v100:1

set -euo pipefail

source .venv/bin/activate
mkdir -p ./output/smoke/density_1ep
export WANDB_MODE=offline PYTHONUNBUFFERED=1 AMAR_CSI_PREPROCESS=none
python scripts/run_cross_domain.py \
  --model density_map --task localization \
  --train_envs meeting_room,classroom --test_envs empty_room \
  --repeat 1 --epochs 1 \
  --run_dir output/smoke/density_1ep \
  --hp density.head=density

