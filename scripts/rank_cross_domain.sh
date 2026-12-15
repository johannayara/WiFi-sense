#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 8G
#SBATCH --qos normal
#SBATCH --time 0:30:00
#SBATCH --output=/dev/null

#
## Rank completed cross-domain runs against the trivial baselines.
## Standalone: bash scripts/rank_cross_domain.sh
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline

mkdir -p output/logs
log="output/logs/rank_cross_domain_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

python scripts/test_scripts/rank_cross_domain.py
