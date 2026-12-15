#!/usr/bin/env bash
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 2:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --output=/dev/null

#
## Count feasibility for one room and one scalar count model.
## Standalone: sbatch scripts/diagnose_count.sh meeting_room resnet_count 600
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline
export AMAR_CSI_PREPROCESS=none

room="${1:?usage: $0 ROOM MODEL [STEPS]}"
model="${2:?usage: $0 ROOM MODEL [STEPS]}"
steps="${3:-600}"

mkdir -p output/logs output/count_diagnostics
log="output/logs/diagnose_count_${room}_${model}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"
start=$(date +%s)

python scripts/test_scripts/diagnose_count_fit.py \
    --room "${room}" --model "${model}" --steps "${steps}" \
    --out "output/count_diagnostics/${room}_${model}.json"

echo "Total runtime: $(( $(date +%s) - start )) seconds"
