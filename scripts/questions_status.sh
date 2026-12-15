#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 8G
#SBATCH --qos normal
#SBATCH --time 0:30:00
#SBATCH --output=/dev/null

#
## Show question-cell status from the manifest.
## Standalone: bash scripts/questions_status.sh [QUESTION]
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline

question="${1:-}"
args=()
[[ -n "${question}" ]] && args+=(--question "${question}")

mkdir -p output/logs
log="output/logs/questions_status${question:+_${question//\//_}}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

python scripts/test_scripts/questions_plan.py --status "${args[@]}"
