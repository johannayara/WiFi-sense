#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 16G
#SBATCH --qos normal
#SBATCH --time 4:00:00
#SBATCH --gres gpu:v100:1

set -euo pipefail

source .venv/bin/activate

model=resnet1d
#env=meeting_room

mkdir -p "./output/sim_wimans/${model}"

start=$(date +%s)
echo "Start: $(date)"
export WANDB_MODE=offline 

python scripts/diagnose_lr_batch.py --protocol few_shot \
                        --train_rooms "anywhere" \
                        --hp data.csi_type=phase --hp data.phase.sanitize=linear \
                        --test_rooms "meeting_room, empty_room, meeting_room_synth, empty_room_synth, classroom_synth" \
                        --support_rooms classroom
# python scripts/run_main.py --model "${model}" --task location\
#   --repeat 3 --env "${env}" --epochs 150 --hp density.count_rule=layout_free\
  > "./output/sim_wimans/${model}/run_$(date +%Y%m%d_%H%M).log" 2>&1
end=$(date +%s)

echo "Total runtime: $((end - start)) seconds"