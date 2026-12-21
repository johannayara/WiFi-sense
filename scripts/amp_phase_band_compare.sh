#!/usr/bin/env bash
#SBATCH --job-name=amp_phase_band
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 12:00:00
#SBATCH --gres gpu:a100:1
#
## Compare amplitude vs phase CSI for the density-map localizer at 2.4 GHz and 5 GHz.
##
## "Same room capacity" means the run_main density-map protocol: one room, one random 80/20
## train/test split of that room's frames, not a cross-room holdout. The model is the ordinary
## density map with the layout-free count rule, so it reports a real position error (m) rather
## than only the five-location occupancy readout.
##
## Four arms per room:
##     amplitude @ 2.4 GHz
##     phase     @ 2.4 GHz
##     amplitude @ 5 GHz
##     phase     @ 5 GHz
##
## Usage:
##     sbatch scripts/amp_phase_band_compare.sh
##     ROOMS="empty_room,classroom" BANDS="2.4,5" REPEAT=3 EPOCHS=70 \
##         sbatch scripts/amp_phase_band_compare.sh
##     bash scripts/amp_phase_band_compare.sh          # direct run in an interactive shell
##
## Phase must already be extracted for every band you request:
##     python src/data/preprocess.py --what phase
##
## Outputs, one folder per band and representation:
##     output/phase_vs_amp/<band>/amplitude/<room>/single/*.json
##     output/phase_vs_amp/<band>/phase/<room>/single/*.json
##     output/phase_vs_amp/logs/*.log
##
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

ROOMS="${ROOMS:-empty_room}"
BANDS="${BANDS:-2.4,5}"
TYPES="${TYPES:-amplitude,phase}"
REPEAT="${REPEAT:-3}"
EPOCHS="${EPOCHS:-70}"
USERS="${USERS:-0,1,2,3,4,5}"
COUNT_RULE="${COUNT_RULE:-layout_free}"
SANITIZE="${SANITIZE:-linear}"
ROOT="${ROOT:-output/phase_vs_amp}"
VENV="${VENV:-.venv}"

mkdir -p "${ROOT}/logs"
log="${ROOT}/logs/amp_phase_band_${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-local}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${log}") 2>&1
echo "Log: ${log}"

if [[ -f "${VENV}/bin/activate" ]]; then
    source "${VENV}/bin/activate"
else
    echo "ERROR: no venv at ${VENV}; create it with 'uv sync' first" >&2
    exit 1
fi

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
## The density path does not read AMAR_CSI_PREPROCESS, but pin it so a parent shell cannot
## accidentally change the input between the amp and phase arms.
export AMAR_CSI_PREPROCESS="${AMAR_CSI_PREPROCESS:-none}"

if [[ ",${TYPES}," == *",phase,"* && ! -d "dataset/wifi_csi/phase" ]]; then
    echo "ERROR: phase arm requested but dataset/wifi_csi/phase is missing." >&2
    echo "       Run: python src/data/preprocess.py --what phase" >&2
    exit 1
fi

IFS=',' read -r -a rooms <<< "${ROOMS}"
IFS=',' read -r -a bands <<< "${BANDS}"
IFS=',' read -r -a types <<< "${TYPES}"

failed=0
for room in "${rooms[@]}"; do
    for band in "${bands[@]}"; do
        for csi_type in "${types[@]}"; do
            out_dir="${ROOT}/${band}/${csi_type}/${room}"
            mkdir -p "${out_dir}"
            echo
            echo "=== room=${room} band=${band} csi_type=${csi_type} ==="
            echo "    output: ${out_dir}"
            ## data.wifi_band is a list in preset; pass JSON so parse_hp_value keeps it a list.
            if ! python scripts/run_cross_domain.py \
                --model resnet1d \
                --task localization \
                --train_envs meeting_room,classroom \
                --test_envs empty_room \
                --train_dataset wimans --test_dataset wimans \
                --users "${USERS}" \
                --repeat "${REPEAT}" \
                --epochs "${EPOCHS}" \
                --hp "data.wifi_band=[\"${band}\"]" \
                --hp "data.csi_type=${csi_type}" \
                --hp "data.phase.sanitize=${SANITIZE}" \
                --hp "data.synth_wimans.enabled=false" \
                --hp "density.count_rule=${COUNT_RULE}" \
                --hp "path.save_dir=${out_dir}"; then
                echo "FAILED: room=${room} band=${band} csi_type=${csi_type}" >&2
                failed=$((failed + 1))
            fi
        done
    done
done

echo
echo "Outputs are under: ${ROOT}/<band>/<amplitude|phase>/<room>/single"
if (( failed > 0 )); then
    echo "ERROR: ${failed} arm(s) failed; see ${ROOT}/logs" >&2
    exit 1
fi
