#!/usr/bin/env bash
#
## Submit one question's cells as a SLURM array with that question's resources.
##
## The array size is not hard-coded here: it is read from the planner's own cell list for the
## selected question. Pass any sbatch resource overrides after the question name.
##
##   scripts/submit_question.sh Q1 --time=06:00:00 --mem=32G --gres=gpu:a100:1
##   scripts/submit_question.sh Q2 --time=12:00:00 --mem=48G --gres=gpu:a100:1
##   scripts/submit_question.sh Q3/Q4 --time=24:00:00 --mem=48G --gres=gpu:a100:1
##   scripts/submit_question.sh Q5 --time=24:00:00 --mem=64G --gres=gpu:a100:1
##   scripts/submit_question.sh Q6 --time=12:00:00 --mem=48G --gres=gpu:a100:1
##
## All stdout/stderr goes to output/logs/questions_<question>_%A_%a.{out,err}.
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ $# -lt 1 ]]; then
    echo "usage: $0 Q1|Q2|Q3/Q4|Q5|Q6 [sbatch options...]" >&2
    exit 2
fi

var_question="$1"
shift

case "${var_question}" in
    Q1|Q2|Q3/Q4|Q5|Q6) ;;
    *) echo "ERROR: unknown question '${var_question}'" >&2
       exit 2 ;;
esac

var_python="${VENV:-.venv}/bin/python"
if [[ ! -x "${var_python}" ]]; then
    var_python="python"
fi

var_cell_count=$("${var_python}" scripts/test_scripts/questions_plan.py \
    --list --question "${var_question}" \
    | awk '/^[[:space:]]*[0-9]+ / && $2 != "cells" {n++} END {print n+0}')
if (( var_cell_count == 0 )); then
    echo "ERROR: the planner lists no cells for ${var_question}" >&2
    exit 1
fi

mkdir -p output/logs
var_slug="${var_question//\//_}"
var_array="0-$((var_cell_count - 1))"

echo "Submitting ${var_question}: ${var_cell_count} cells, array ${var_array}"
echo "Logs: output/logs/questions_${var_slug}_%A_%a.{out,err}"

exec sbatch \
    --job-name="questions_${var_slug}" \
    --array="${var_array}" \
    --output="output/logs/questions_${var_slug}_%A_%a.out" \
    --error="output/logs/questions_${var_slug}_%A_%a.err" \
    "$@" \
    scripts/run_questions.sh "${var_question}"
