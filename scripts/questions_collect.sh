#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 8G
#SBATCH --qos normal
#SBATCH --time 0:30:00
#SBATCH --output=/dev/null

#
## Produce question answer tables under output/questions/.
## Standalone: bash scripts/questions_collect.sh Q5
#             bash scripts/questions_collect.sh        # all questions
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline

question="${1:-}"
args=()
[[ -n "${question}" ]] && args+=(--question "${question}")

mkdir -p output/logs output/questions
log="output/logs/collect_questions${question:+_${question//\//_}}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

python scripts/test_scripts/questions_plan.py --collect "${args[@]}"
