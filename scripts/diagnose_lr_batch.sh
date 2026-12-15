#!/usr/bin/env bash
#SBATCH --job-name=diag_lr_batch
#SBATCH --cpus-per-task 1
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 24:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#
## Standalone launcher for scripts/diagnose_lr_batch.py. Arguments are forwarded unchanged, so the
## same script covers diag, cross_domain and few_shot. Every cell is a fresh process; this job is
## sequential and therefore uses one GPU at a time.
##
## Few-shot teacher sweep (the reason this launcher exists):
##     sbatch scripts/diagnose_lr_batch.sh --protocol few_shot \
##         --lrs 1e-3 --batches 32 \
##         --teacher_lrs "3e-4 1e-3 3e-3" --teacher_batches "16 32" \
##         --train_rooms "meeting_room, empty_room, anywhere" \
##         --test_rooms "classroom, meeting_room_synth, empty_room_synth, classroom_synth" \
##         --support_rooms classroom
##
## Output: output/diagnose/<protocol>_<timestamp>.txt and .csv; this job's log is
## output/logs/diagnose_lr_batch_<timestamp>.log.
##
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -f "${VENV:-.venv}/bin/activate" ]]; then
    source "${VENV:-.venv}/bin/activate"
else
    echo "ERROR: no venv at ${VENV:-.venv}; run 'uv sync' here first" >&2
    exit 1
fi

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export AMAR_CSI_PREPROCESS="${AMAR_CSI_PREPROCESS:-none}"
mkdir -p output/logs output/diagnose

log="output/logs/diagnose_lr_batch_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"
echo "Start: $(date) | host $(hostname)"
python scripts/diagnose_lr_batch.py "$@"
echo "Done: $(date)"
