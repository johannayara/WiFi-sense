#!/usr/bin/env bash
#SBATCH --cpus-per-task 1
#SBATCH --mem 1G
#SBATCH --time 0:05:00
#SBATCH --output=/dev/null

#
## Show this user's SLURM queue.
## Standalone: bash scripts/show_queue.sh
#
set -euo pipefail
squeue -u "${USER}" -o "%.18i %.12j %.8T %.10M %.6D %R"
