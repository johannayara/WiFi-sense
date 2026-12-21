#!/usr/bin/env bash
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 6:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --output=/dev/null

#
## Train the density checkpoint a later diagnostic needs.
## Standalone: sbatch scripts/density_checkpoint.sh meeting_room,classroom empty_room 70
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline
export AMAR_CSI_PREPROCESS=none

train_envs="${1:?usage: $0 TRAIN_ENVS TEST_ENV [EPOCHS]}"
test_env="${2:?usage: $0 TRAIN_ENVS TEST_ENV [EPOCHS]}"
epochs="${3:-70}"
slug="${train_envs//,/_}"
run_dir="output/density_checkpoints/${slug}"

mkdir -p output/logs "${run_dir}"
log="output/logs/density_checkpoint_${slug}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"
start=$(date +%s)

python scripts/run_cross_domain.py \
    --model density_map --task localization \
    --train_envs "${train_envs}" --test_envs "${test_env}" \
    --repeat 1 --epochs "${epochs}" \
    --hp density.head=density \
    --hp density.count_rule=layout_free \
    --hp density.staged_count=false \
    --hp density.eval_threshold=0.5 \
    --hp nn.backbone=default \
    --run_dir "${run_dir}"

echo "Total runtime: $(( $(date +%s) - start )) seconds"
