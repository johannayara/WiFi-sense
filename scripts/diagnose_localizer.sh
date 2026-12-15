#!/usr/bin/env bash
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 2:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --output=/dev/null

#
## Localization feasibility for one room and one regression backbone.
## Standalone: sbatch scripts/diagnose_localizer.sh meeting_room resnet1d 400
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline
export AMAR_CSI_PREPROCESS=none

room="${1:?usage: $0 ROOM BACKBONE [STEPS]}"
backbone="${2:?usage: $0 ROOM BACKBONE [STEPS]}"
steps="${3:-400}"

mkdir -p output/logs output/localizer_diagnostics
log="output/logs/diagnose_localizer_${room}_${backbone}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"
start=$(date +%s)

python scripts/test_scripts/diagnose_localizer_fit.py \
    --room "${room}" --backbone "${backbone}" --steps "${steps}" \
    --out "output/localizer_diagnostics/${room}_${backbone}.json"

echo "Total runtime: $(( $(date +%s) - start )) seconds"
