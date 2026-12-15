#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 40G
#SBATCH --qos normal
#SBATCH --time 8:00:00
#SBATCH --gres gpu:a100:1

set -euo pipefail

source .venv/bin/activate
model=resnet1d
start=$(date +%s)
mkdir -p "./output/amp_vs_phase/few_shot/csi_amp/${model}/"
mkdir -p "./output/amp_vs_phase/few_shot/csi_phase/${model}/"

# amplitude arm (baseline; default)
python scripts/run_few_shot.py --model room_localizer --backbone resnet1d --task localization \
  --few_shot_ratio 0.01 --kd_weight 1.0 \
  --train_rooms "empty_room,classroom" --repeat 3 --epochs 70 \
  > "./output/amp_vs_phase/few_shot/csi_amp/${model}/run_$(date +%Y%m%d_%H%M%S).log" 2>&1
# phase arm
python scripts/run_few_shot.py --model room_localizer --backbone resnet1d --task localization \
  --few_shot_ratio 0.01 --kd_weight 1.0 \
  --train_rooms "empty_room,classroom" --repeat 3 --epochs 70 \
  --hp data.csi_type=phase --hp data.phase.sanitize=linear \
  > "./output/amp_vs_phase/few_shot/csi_phase/${model}/run_$(date +%Y%m%d_%H%M%S).log" 2>&1
end=$(date +%s)
echo "Total runtime: $((end - start)) seconds"
