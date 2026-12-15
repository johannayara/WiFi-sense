#!/usr/bin/env bash
#SBATCH --job-name=hp_search_cd
#SBATCH --cpus-per-task 1
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 24:00:00
#SBATCH --gres gpu:a100:1
# 12 variants in the default VARIANTS list; size this to the list you actually submit.
#SBATCH --array=0-11
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#
## One array task per model variant. Each task runs the nested WiMANS leave-one-room-out search for
## that variant (12 configs x 3 outer folds x 2 inner folds + 3 final runs) and writes
## output/hyperparameter_search/<variant>/search.json for the real profile.
##
## TEST_PROFILE selects the outer target: real (default), synth, anywhere (localizer only), or all.
## Non-real profiles write under output/hyperparameter_search/<profile>/<variant>/search.json.
##
## After each array finishes, rank the completed variants in a new job:
##     python .../search_cross_domain.py --collect --test-profile real
##     python .../search_cross_domain.py --collect --test-profile synth
##     python .../search_cross_domain.py --collect --test-profile anywhere
##     python .../search_cross_domain.py --collect --test-profile all
##
## To run a subset, override VARIANTS with the same comma-separated names and size --array to match:
##     VARIANTS=density,density_resnet1d sbatch --array=0-1 scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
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
mkdir -p output/logs

IFS=',' read -r -a variants <<< "${VARIANTS:-that,resnet1d,resnet_count,density,density_resnet1d,coords,coords_resnet1d,density_dem,density_dem_resnet1d,amar,amar_thatv,amar_count}"
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID is unset; submit with sbatch, not bash" >&2
    exit 1
fi
if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#variants[@]} )); then
    echo "ERROR: array index ${SLURM_ARRAY_TASK_ID} is outside 0..$((${#variants[@]} - 1))" >&2
    echo "       size --array to the number of names in VARIANTS" >&2
    exit 1
fi
variant=${variants[$SLURM_ARRAY_TASK_ID]}

mkdir -p output/logs
log="output/logs/hp_search_cd_${variant}_${TEST_PROFILE:-real}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

echo "Start: $(date) | array task ${SLURM_ARRAY_TASK_ID} | variant ${variant} | profile ${TEST_PROFILE:-real} | host $(hostname)"
python scripts/test_scripts/hyperparameter_search/search_cross_domain.py \
    --run --no-collect --variants "${variant}" --test-profile "${TEST_PROFILE:-real}" \
    --epochs "${EPOCHS:-60}" --search-repeat "${SEARCH_REPEAT:-1}" \
    --final-repeat "${FINAL_REPEAT:-3}"
echo "Done: $(date) | variant ${variant} | profile ${TEST_PROFILE:-real}"
