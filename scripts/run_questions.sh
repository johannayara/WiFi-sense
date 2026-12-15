#!/usr/bin/env bash
#SBATCH --job-name=questions
#SBATCH --cpus-per-task 4
#SBATCH --mem 48G
#SBATCH --qos normal
#SBATCH --time 12:00:00
#SBATCH --gres gpu:a100:1
## 204 cells with the current axes (four model families); size it from `questions_plan.py --list`
## after any axis change
#SBATCH --array=0-203
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#
## Run the cells of scripts/test_scripts/questions_plan.py, one per array task.
##
## The cell list is owned by the python planner, not by this shell: the array index IS the cell index,
## so `--array` must match `questions_plan.py --list` (or `--list --question Qn` when a question is
## passed). Resize it after any axis change:
##
##     python scripts/test_scripts/questions_plan.py --list | tail -3
##     sbatch --array=0-<N-1> scripts/run_questions.sh
##
## Every cell records its exact command, the knob it isolates and its artifact paths in the append-only
## manifest output/questions/manifest.jsonl; `--collect` reads that and prints the answer tables.
##
##   sbatch scripts/run_questions.sh                     # all cells
##   sbatch --array=0-23 scripts/run_questions.sh Q2     # only the Q2 balancing pairs
##   sbatch --array=0-11 scripts/run_questions.sh Q1     # only the Q1 empty-gate folds
##   sbatch --array=0-60 scripts/run_questions.sh Q6     # Q6 cells (includes Q3/Q5 tagged rows)
##
## When a question is given, --run IDs are relative to that question's filtered cell list. Size
## --array from `questions_plan.py --list --question Qn`, or use scripts/submit_question.sh, which
## computes the array for you and lets you request that question's resources:
##
##   scripts/submit_question.sh Q1 --time=06:00:00 --mem=32G --gres=gpu:a100:1
##
##   python scripts/test_scripts/questions_plan.py --status --question Q1
##   python scripts/test_scripts/questions_plan.py --collect --question Q1
##
## Environment:
##     VENV          path of the uv venv to activate (default .venv)
##     EXTRA_ARGS    passed to questions_plan.py, e.g. "--epochs 20" for a smoke test on every cell
##     EPOCHS / REPEAT / MATRIX_EPOCHS / MATRIX_REPEAT / LOR_EPOCHS / LOR_REPEAT
##                   override the planner's cost knobs by name
##
set -euo pipefail

## The question is optional: with it, every --run index below is relative to that question's cells.
var_question="${1:-${QUESTION:-}}"
case "${var_question}" in
    ""|Q1|Q2|Q3/Q4|Q5|Q6) ;;
    *) echo "ERROR: unknown question '${var_question}' (use Q1, Q2, Q3/Q4, Q5, Q6 or omit)" >&2
       exit 2 ;;
esac

## uv venv relative to the repo root, so the wrapper works from any submit directory
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p output/logs
var_log="output/logs/questions_${var_question//\//_}_${SLURM_ARRAY_TASK_ID:-manual}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${var_log}") 2>&1
echo "Log: ${var_log}"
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
[[ -n "${var_question}" ]] && var_args+=("--question" "${var_question}")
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

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID is unset; submit with sbatch, not bash" >&2
    exit 1
fi
if (( SLURM_ARRAY_TASK_ID >= var_cell_count )); then
    echo "SKIP: question '${var_question:-all}' has ${var_cell_count} cells; array task" \
         "${SLURM_ARRAY_TASK_ID} is out of range"
    exit 0
fi

echo "Start: $(date) | question ${var_question:-all} | array task ${SLURM_ARRAY_TASK_ID} |" \
     "host $(hostname)"
python scripts/test_scripts/questions_plan.py --run "${SLURM_ARRAY_TASK_ID}" "${var_args[@]}"
echo "Done: $(date)"
