#!/usr/bin/env bash
#SBATCH --job-name=analysis_matrix
#SBATCH --cpus-per-task 4
#SBATCH --mem 32G
#SBATCH --qos normal
#SBATCH --time 12:00:00
#SBATCH --gres gpu:a100:1
#SBATCH --array=0-99
#SBATCH --output=slurm_analysis_%A_%a.out

#
## One comparable matrix over every axis that is currently in doubt, so the report can say what
## changed a number and what did not. Four families, all on the rotated "anywhere" frame and with a
## pinned teacher (configs/preset.py -> hwild.teacher_*):
##
##   loc_inroom  the capability ceiling: one room, train/valid frame split, no transfer.
##               scripts/test_scripts/diagnose_localizer_fit.py, SEEDS seeds each.
##   loc_fold    the deployability number: train on two real rooms, score the third.
##               scripts/run_cross_domain.py --model localizer --backbone <choice>. ANYWHERE=with
##               adds the simulated anywhere source to the TRAINING rooms, which is the only thing
##               that differs.
##   cnt_single  the counting knobs, in-room: balance_empty_class x staged_count x preprocessing.
##               scripts/run_main.py --model density_map.
##   cnt_fold    the same knobs cross-room (train two, score the third), preprocessing none.
##
## BACKBONES defaults to "resnet1d that", so loc_inroom and loc_fold pair the two regression
## backbones under every preprocessing. Run this only after the search-selected hyperparameters have
## been written to configs/preset.py: the matrix does not read search.json, it inherits the preset.
##
## Every cell is a fresh process writing to its own directory, so nothing overwrites and a crashed
## cell cannot poison the others. Seeds are fixed inside the runners, so cells are comparable.
##
##   ./scripts/analysis_matrix.sh --list            # print the combos and the array range
##   sbatch scripts/analysis_matrix.sh              # default 100-cell array; one cell per task
##   sbatch --array=0-<N-1> scripts/analysis_matrix.sh   # after changing FAMILIES/PREPROCESS
##   MAX_JOBS=4 ./scripts/analysis_matrix.sh        # locally, bounded parallelism
##
## The #SBATCH --array below matches the default axis product (100 cells, both localizer backbones).
## Override --array on the command line whenever FAMILIES, PREPROCESS, ROOMS, BACKBONES, SEEDS, or the
## count knobs change; --list prints the exact range.
##
##   COLLECT=1 / see scripts/test_scripts/collect_analysis_matrix.py afterwards.
##
## Axes are overridable through the environment:
##   FAMILIES     loc_inroom loc_fold cnt_single cnt_fold     (default: all four)
##   PREPROCESS   none static temporal zscore                 (default: all four)
##   ROOMS        the real WiMANS rooms                       (default: the three)
##   BACKBONES    resnet1d that for localizer regression       (default: both)
##   REPEAT       repeats for the runner-backed cells         (default: 3)
##   LOC_EPOCHS   localizer epochs                            (default: 60)
##   CNT_EPOCHS   density epochs                              (default: 100)
##   STEPS        diagnostic gradient steps                   (default: 2000)
##   SEEDS        diagnostic seeds, space separated           (default: "39 40 41")
##   FEATURES     full|avg for the localizer                  (default: full)
##   MAX_JOBS     local parallelism                           (default: 4)
##   OUT_ROOT     output root                                 (default: output/matrix)
#
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

FAMILIES="${FAMILIES:-loc_inroom loc_fold cnt_single cnt_fold}"
PREPROCESS="${PREPROCESS:-none static temporal zscore}"
ROOMS="${ROOMS:-empty_room meeting_room classroom}"
BACKBONES="${BACKBONES:-resnet1d that}"
REPEAT="${REPEAT:-3}"
LOC_EPOCHS="${LOC_EPOCHS:-60}"
CNT_EPOCHS="${CNT_EPOCHS:-100}"
STEPS="${STEPS:-2000}"
SEEDS="${SEEDS:-39 40 41}"
FEATURES="${FEATURES:-full}"
MAX_JOBS="${MAX_JOBS:-4}"
OUT_ROOT="${OUT_ROOT:-output/matrix}"

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1

## ---- combo list: kind|preprocess|room-or-fold|anywhere|balance|gate|backbone ---------------------
combos=()
add_combo() { combos+=("$1|$2|$3|$4|$5|$6|$7"); }

for pp in ${PREPROCESS}; do
    for room in ${ROOMS}; do
        for backbone in ${BACKBONES}; do
            case " ${FAMILIES} " in *" loc_inroom "*) add_combo loc_inroom "${pp}" "${room}" "-" "-" "-" "${backbone}" ;; esac
        done
    done
    for holdout in ${ROOMS}; do
        for backbone in ${BACKBONES}; do
            case " ${FAMILIES} " in *" loc_fold "*)
                add_combo loc_fold "${pp}" "${holdout}" without "-" "-" "${backbone}"
                add_combo loc_fold "${pp}" "${holdout}" with "-" "-" "${backbone}" ;;
            esac
        done
    done
done
for pp in ${PREPROCESS}; do
    for balance in true false; do
        for gate in true false; do
            case " ${FAMILIES} " in
                *" cnt_single "*) add_combo cnt_single "${pp}" classroom "-" "${balance}" "${gate}" "-" ;;
            esac
        done
    done
done
for holdout in ${ROOMS}; do
    for balance in true false; do
        for gate in true false; do
            case " ${FAMILIES} " in
                *" cnt_fold "*) add_combo cnt_fold none "${holdout}" without "${balance}" "${gate}" "-" ;;
            esac
        done
    done
done

if [[ "${1:-}" == "--list" ]]; then
    var_idx=0
    for combo in "${combos[@]}"; do echo "${var_idx}: ${combo}"; var_idx=$((var_idx + 1)); done
    echo "${#combos[@]} combos -> sbatch --array=0-$(( ${#combos[@]} - 1 ))"
    exit 0
fi

source .venv/bin/activate

## ---- helpers ------------------------------------------------------------------------------------
## the other real rooms become the training set, so a fold really leaves its held-out room unseen
train_envs_for() {
    local holdout="$1" var_out=""
    for room in ${ROOMS}; do
        [[ "${room}" == "${holdout}" ]] && continue
        var_out="${var_out:+${var_out},}${room}"
    done
    echo "${var_out}"
}

## preprocessing is an env override in both runners, so a cell never edits the preset. "none" must be
## spelled out: an unset variable means "whatever the preset says", which is not the same thing.
preprocess_env() { echo "AMAR_CSI_PREPROCESS=$1"; }

cell_dir() { echo "${OUT_ROOT}/$1/pp-$2/$3"$([[ "$7" != "-" ]] && echo "/bb-$7")$([[ "$4" != "-" ]] && echo "/anywhere-$4")$([[ "$5" != "-" ]] && echo "/bal-$5")$([[ "$6" != "-" ]] && echo "/gate-$6"); }

## ---- one cell -----------------------------------------------------------------------------------
run_combo() {
    local combo="$1"
    local kind pp target anywhere balance gate backbone dir
    IFS='|' read -r kind pp target anywhere balance gate backbone <<< "${combo}"
    dir="$(cell_dir "${kind}" "${pp}" "${target}" "${anywhere}" "${balance}" "${gate}" "${backbone}")"
    mkdir -p "${dir}"
    echo "=== ${kind} pp=${pp} target=${target} anywhere=${anywhere} balance=${balance} gate=${gate} backbone=${backbone}"
    echo "    -> ${dir}"

    case "${kind}" in
    loc_inroom)
        ## one room, frame split, no transfer: the "is it learnable at all" ceiling. Rerun per seed so
        ## the cell has a spread rather than one lucky draw; the diagnostic has no --repeat.
        for seed in ${SEEDS}; do
            env "$(preprocess_env "${pp}")" python scripts/test_scripts/diagnose_localizer_fit.py \
                --room "${target}" --backbone "${backbone}" --features "${FEATURES}" \
                --steps "${STEPS}" --seed "${seed}" --ema_decay 0 \
                > "${dir}/seed_${seed}.log" 2>&1 || echo "  seed ${seed} failed"
        done
        ;;
    loc_fold)
        local envs; envs="$(train_envs_for "${target}")"
        [[ "${anywhere}" == "with" ]] && envs="${envs},anywhere"
        env "$(preprocess_env "${pp}")" python scripts/run_cross_domain.py \
            --model localizer --backbone "${backbone}" --task localization --train_envs "${envs}" \
            --repeat "${REPEAT}" --epochs "${LOC_EPOCHS}" \
            --features "${FEATURES}" --standardize none \
            --hp data.synth_wimans.enabled=false \
            --hp path.save_dir="${dir}" \
            > "${dir}/run.log" 2>&1
        ;;
    cnt_single)
        ## the counting knobs only reach the density head; layout_free is the rule that needs no room
        ## layout at inference, so every cell is scored under it.
        env "$(preprocess_env "${pp}")" python scripts/run_main.py \
            --model density_map --task localization --env "${target}" \
            --repeat "${REPEAT}" --epochs "${CNT_EPOCHS}" \
            --hp density.head=density \
            --hp density.count_rule=layout_free \
            --hp density.balance_empty_class="${balance}" \
            --hp density.staged_count="${gate}" \
            --hp path.save_dir="${dir}" \
            > "${dir}/run.log" 2>&1
        ;;
    cnt_fold)
        local envs; envs="$(train_envs_for "${target}")"
        env "$(preprocess_env "${pp}")" python scripts/run_cross_domain.py \
            --model density_map --task localization --train_envs "${envs}" \
            --repeat "${REPEAT}" --epochs "${CNT_EPOCHS}" \
            --hp density.head=density \
            --hp density.count_rule=layout_free \
            --hp density.balance_empty_class="${balance}" \
            --hp density.staged_count="${gate}" \
            --hp data.synth_wimans.enabled=false \
            --hp path.save_dir="${dir}" \
            > "${dir}/run.log" 2>&1
        ;;
    *)
        echo "  unknown family ${kind}" >&2; return 1 ;;
    esac
}

## ---- SLURM array: this task runs exactly one cell ------------------------------------------------
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    if (( SLURM_ARRAY_TASK_ID >= ${#combos[@]} )); then
        echo "array index ${SLURM_ARRAY_TASK_ID} >= combo count ${#combos[@]}; nothing to do"
        exit 0
    fi
    run_combo "${combos[$SLURM_ARRAY_TASK_ID]}"
    exit 0
fi

## ---- local: bounded background parallelism -------------------------------------------------------
echo "Running ${#combos[@]} cells, up to ${MAX_JOBS} at a time"
var_fail=0
for combo in "${combos[@]}"; do
    run_combo "${combo}" &
    while (( $(jobs -rp | wc -l) >= MAX_JOBS )); do
        if ! wait -n; then var_fail=$((var_fail + 1)); fi
    done
done
while (( $(jobs -rp | wc -l) > 0 )); do
    if ! wait -n; then var_fail=$((var_fail + 1)); fi
done

echo "Analysis matrix done: ${#combos[@]} cells, ${var_fail} failed (${OUT_ROOT})"
echo "Collect with: python scripts/test_scripts/collect_analysis_matrix.py --root ${OUT_ROOT}"
