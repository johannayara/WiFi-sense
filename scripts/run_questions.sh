#!/usr/bin/env bash
#SBATCH --job-name=questions
#SBATCH --cpus-per-task 4
#SBATCH --mem 48G
#SBATCH --qos normal
#SBATCH --time 12:00:00
#SBATCH --gres gpu:a100:1
## 146 cells with the current axes; size it from `questions_plan.py --list` after any axis change
#SBATCH --array=0-145
#SBATCH --output=slurm_questions_%A_%a.out
#
## Run the cells of scripts/test_scripts/questions_plan.py, one per array task.
##
## The cell list is owned by the python planner, not by this shell: the array index IS the cell index,
## so `--array` must match `questions_plan.py --list`. Resize it after any axis change:
##
##     python scripts/test_scripts/questions_plan.py --list | tail -3
##     sbatch --array=0-<N-1> scripts/run_questions.sh
##
## Every cell records its exact command, the knob it isolates and its artifact paths in the append-only
## manifest output/questions/manifest.jsonl; `--collect` reads that and prints the answer tables.
##
##   sbatch scripts/run_questions.sh                     # all cells
##   sbatch --array=0-5 scripts/run_questions.sh         # only the Q2 balancing pairs
##   sbatch --array=6-8 scripts/run_questions.sh         # only the Q1 empty-gate folds
##   sbatch --array=45-49 scripts/run_questions.sh       # only the Q6 count comparison
##
##   python scripts/test_scripts/questions_plan.py --status    # what finished
##   python scripts/test_scripts/questions_plan.py --collect   # the answer tables
##
## Environment:
##     VENV          path of the uv venv to activate (default .venv)
##     EXTRA_ARGS    passed to questions_plan.py, e.g. "--epochs 20" for a smoke test on every cell
##     EPOCHS / REPEAT / MATRIX_EPOCHS / MATRIX_REPEAT / LOR_EPOCHS / LOR_REPEAT
##                   override the planner's cost knobs by name
##
set -euo pipefail

## uv venv relative to the repo root, so the wrapper works from any submit directory
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -f "${VENV:-.venv}/bin/activate" ]]; then
    source "${VENV:-.venv}/bin/activate"
else
    echo "ERROR: no venv at ${VENV:-.venv}; run 'uv sync' here first" >&2
    exit 1
fi

## offline wandb: every model below calls wandb.init, and a compute node has no network
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
## the dump/gate cells read raw amplitude; a stale export would silently preprocess the input
export AMAR_CSI_PREPROCESS="${AMAR_CSI_PREPROCESS:-none}"

var_args=()
[[ -n "${EPOCHS:-}" ]] && var_args+=("--epochs" "${EPOCHS}")
[[ -n "${REPEAT:-}" ]] && var_args+=("--repeat" "${REPEAT}")
[[ -n "${MATRIX_EPOCHS:-}" ]] && var_args+=("--matrix_epochs" "${MATRIX_EPOCHS}")
[[ -n "${MATRIX_REPEAT:-}" ]] && var_args+=("--matrix_repeat" "${MATRIX_REPEAT}")
[[ -n "${LOR_EPOCHS:-}" ]] && var_args+=("--lor_epochs" "${LOR_EPOCHS}")
[[ -n "${LOR_REPEAT:-}" ]] && var_args+=("--lor_repeat" "${LOR_REPEAT}")
[[ -n "${LOR_MAX_PER_ROOM:-}" ]] && var_args+=("--lor_max_per_room" "${LOR_MAX_PER_ROOM}")
[[ -n "${HWILD_EPOCHS:-}" ]] && var_args+=("--hwild_epochs" "${HWILD_EPOCHS}")
[[ -n "${HWILD_REPEAT:-}" ]] && var_args+=("--hwild_repeat" "${HWILD_REPEAT}")
[[ -n "${EXTRA_ARGS:-}" ]] && var_args+=(${EXTRA_ARGS})

## the planner prints the cell list; a mismatched --array silently skips cells otherwise
var_cell_count=$(python scripts/test_scripts/questions_plan.py --list "${var_args[@]}" \
    | awk '/^[[:space:]]*[0-9]+ / && $2 != "cells" {n++} END{print n+0}')
if [[ -n "${SLURM_ARRAY_TASK_COUNT:-}" && "${var_cell_count}" -ne "${SLURM_ARRAY_TASK_COUNT}" ]]; then
    echo "WARNING: --array has ${SLURM_ARRAY_TASK_COUNT} tasks but the planner lists" \
         "${var_cell_count} cells; cells outside the array range will not run" >&2
fi

echo "Start: $(date) | array task ${SLURM_ARRAY_TASK_ID:-none} | host $(hostname)"
python scripts/test_scripts/questions_plan.py --run "${SLURM_ARRAY_TASK_ID}" "${var_args[@]}"
echo "Done: $(date)"
