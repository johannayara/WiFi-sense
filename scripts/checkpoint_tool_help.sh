#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 8G
#SBATCH --qos normal
#SBATCH --time 0:10:00
#SBATCH --output=/dev/null

#
## Print usage of the optional checkpoint analysis tools.
## Standalone: bash scripts/checkpoint_tool_help.sh
#
set -euo pipefail
source .venv/bin/activate
export WANDB_MODE=offline

mkdir -p output/logs
log="output/logs/checkpoint_tool_help_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

python scripts/test_scripts/reeval_density_checkpoint.py --help
echo
python scripts/test_scripts/sweep_gate_checkpoint.py --help
