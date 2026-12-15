#!/usr/bin/env bash
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 1:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --output=/dev/null

#
## Density input-dependence for one held-out room and checkpoint.
## Standalone: sbatch scripts/density_diagnostic.sh empty_room meeting_room,classroom
#             sbatch scripts/density_diagnostic.sh empty_room meeting_room,classroom PATH/model.pth
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline
export AMAR_CSI_PREPROCESS="${PREPROCESS:-none}"

test_env="${1:?usage: $0 TEST_ENV [TRAIN_ENVS] [CHECKPOINT]}"
train_envs="${2:-meeting_room,classroom}"
slug="${train_envs//,/_}"
checkpoint="${3:-output/density_checkpoints/${slug}/model.pth}"

mkdir -p output/logs output/diagnose
log="output/logs/density_diagnostic_${test_env}_${slug}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

CHECKPOINT="${checkpoint}" TEST_ENV="${test_env}" TRAIN_ENVS="${train_envs}" \
    bash scripts/test_scripts/diagnose_density_input_dependence.sh
