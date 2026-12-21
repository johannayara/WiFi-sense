#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 40G
#SBATCH --qos normal
#SBATCH --time 8:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --array=0-2

#
## Few-shot knowledge distillation for the density-map group-counting model: train the teacher on one
## room, then fine-tune the student on a few-shot fraction of the other rooms' support pool and score
## the held-out query frames. One array task per teacher room. Each room's map is rendered with that
## room's own layout kernels.
#
set -euo pipefail

source .venv/bin/activate

envs=(empty_room meeting_room classroom)
env=${envs[$SLURM_ARRAY_TASK_ID]}

mkdir -p ./output/few_shot_density

start=$(date +%s)
WANDB_MODE=offline python scripts/run_few_shot_multi_rooms.py \
    --model density_map --task localization --repeat 3 --env "$env" \
    --few_shot_ratio 0.05 --epochs 200 --kd_weight 1.0 \
    > "./output/few_shot_density/density_map_${env}_$(date +%Y%m%d_%H%M%S).log" 2>&1
echo "Total runtime $env: $(( $(date +%s) - start )) seconds"
