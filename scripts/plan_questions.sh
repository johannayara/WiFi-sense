#!/usr/bin/env bash
#SBATCH --cpus-per-task 2
#SBATCH --mem 16G
#SBATCH --qos normal
#SBATCH --time 0:30:00
#SBATCH --output=/dev/null

#
## Print the question plan, preflight the encoders and count cells per question.
## Standalone: bash scripts/plan_questions.sh
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline
mkdir -p output/logs
log="output/logs/plan_questions_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"
start=$(date +%s)

python scripts/test_scripts/questions_plan.py --preflight
python scripts/test_scripts/questions_plan.py --list
for q in Q1 Q2 Q3/Q4 Q5 Q6; do
    printf '%s ' "$q"
    python scripts/test_scripts/questions_plan.py --list --question "$q" \
        | awk '/^[[:space:]]*[0-9]+ / && $2 != "cells" {n++} END{print n+0}'
done

echo "Total runtime: $(( $(date +%s) - start )) seconds"
