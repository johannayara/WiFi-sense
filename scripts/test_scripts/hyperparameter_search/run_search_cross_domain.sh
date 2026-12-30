#!/usr/bin/env bash
#SBATCH --job-name=hp_search_cd
#SBATCH --cpus-per-task 1
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 24:00:00
#SBATCH --gres gpu:a100:1
# 12 variants in the default VARIANTS list; size this to the list you actually submit.
#SBATCH --array=0-11
# Slurm-level logs. These capture errors written by slurmstepd (notably OOM kills) that the
# in-process tee cannot see. output/logs must exist when sbatch runs.
#SBATCH --output=output/logs/slurm_hp_search_cd_%A_%a.out
#SBATCH --error=output/logs/slurm_hp_search_cd_%A_%a.err
#
# One array task per model variant. Each task runs the nested WiMANS leave-one-room-out search for
# that variant (12 base configs x 3 outer folds x 2 inner folds + 3 final runs; density heads add
# a 3-value sigma axis and use search-only grid_size=64 = 36 configs) and writes
# output/hyperparameter_search/<variant>/search.json
# for the real profile.
#
# TEST_PROFILE selects the outer target: real (default), synth, anywhere (localizer, coords, density and DEM variants), or all.
# Non-real profiles write under output/hyperparameter_search/<profile>/<variant>/search.json.
#
# After each array finishes, rank the completed variants in a new job:
#     python .../search_cross_domain.py --collect --test-profile real
#     python .../search_cross_domain.py --collect --test-profile synth
#     python .../search_cross_domain.py --collect --test-profile anywhere
#     python .../search_cross_domain.py --collect --test-profile all
#
# To run a subset, override VARIANTS with the same comma-separated names and size --array to match:
#     VARIANTS=density,density_resnet1d sbatch --array=0-1 scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
#
# The default base grid is 12 configs (lr 3e-4,1.2e-3,3e-3 x weight_decay 0,1e-4 x batch 16,32).
# density, density_resnet1d, density_dem and density_dem_resnet1d also search
# density.sigma over 0.4,0.6,0.8 metres and use search-only density.grid_size=64 (36 configs);
# coords and non-density variants keep the base grid. The global preset default grid stays 32.
# Override an axis per launch without editing search.py:
#     SEARCH_BATCHES=16,32,64 sbatch scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
#     SEARCH_SIGMAS=0.3,0.4,0.6,0.8 sbatch scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
#     SEARCH_GRID_SIZES=64,128 sbatch scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
#     SEARCH_LRS=3e-4,1e-3,1.2e-3,3e-3 SEARCH_BATCHES=16,32,64 SEARCH_WEIGHT_DECAYS=0,1e-4 \
#         sbatch scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
# Unset variables keep the historical grid, so jobs submitted before an override stay comparable.
#
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# Start the task log before the venv and array checks: a missing venv or a bad
# SLURM_ARRAY_TASK_ID otherwise exits before the redirect and leaves no log at all (Slurm
# output is /dev/null). The filename is per task, not per variant, because the variant is not
# known until the array index has been validated.
mkdir -p output/logs
log="output/logs/hp_search_cd_task${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-local}_${TEST_PROFILE:-real}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

if [[ -f "${VENV:-.venv}/bin/activate" ]]; then
    source "${VENV:-.venv}/bin/activate"
else
    echo "ERROR: no venv at ${VENV:-.venv}; run 'uv sync' here first" >&2
    exit 1
fi

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export AMAR_CSI_PREPROCESS="${AMAR_CSI_PREPROCESS:-none}"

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

echo "Start: $(date) | array task ${SLURM_ARRAY_TASK_ID} | variant ${variant} | profile ${TEST_PROFILE:-real} | host $(hostname)"
python scripts/test_scripts/hyperparameter_search/search_cross_domain.py \
    --run --no-collect --variants "${variant}" --test-profile "${TEST_PROFILE:-real}" \
    --epochs "${EPOCHS:-60}" --search-repeat "${SEARCH_REPEAT:-1}" \
    --final-repeat "${FINAL_REPEAT:-3}"
echo "Done: $(date) | variant ${variant} | profile ${TEST_PROFILE:-real}"
