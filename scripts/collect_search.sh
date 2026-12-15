#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 8G
#SBATCH --qos normal
#SBATCH --time 0:30:00
#SBATCH --output=/dev/null

#
## Collect and rank completed hyperparameter searches.
## Standalone: bash scripts/collect_search.sh real
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline

profile="${1:-real}"
mkdir -p output/logs
log="output/logs/collect_search_${profile}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

python scripts/test_scripts/hyperparameter_search/search_cross_domain.py \
    --collect --test-profile "${profile}"
