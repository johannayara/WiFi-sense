#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 12:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --array=0-5
set -euo pipefail

source .venv/bin/activate
export WANDB_MODE=offline
start=$(date +%s)
questions=(q1_empty_gate.py q2_empty_balance.py q3_q4_backbones.py q5_localization.py q6_count_rules.py)
question=${questions[$SLURM_ARRAY_TASK_ID]}

mkdir -p "./output/questions/"

python scripts/test_scripts/${question} 
  > "./output/questions/${question}_run_$(date +%Y%m%d_%H%M).log" 2>&1

end=$(date +%s)
echo "Total runtime: $((end - start)) seconds"