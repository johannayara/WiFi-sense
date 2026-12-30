"""
[file]          run_few_shot_multi_rooms.py
[description]   Multi-room few-shot knowledge distillation across H-WILD, WiMANS, and NTU-Fi HAR:

                  room_localizer  (default) continuous position regression, single-occupant frames
                  density_map     occupancy map, BCE objective: it answers count AND location (the
                                  map's position error is reported next to the count metrics)
                  density_map_dem occupancy map, DEM (smooth-L1) objective: same count + location
                  AMAR_WO_RVQ     task-specific set prediction (activity or occupied locations)
                  dummy_model     constant baseline: support mean and training mean, count and position

                The teacher is trained on the selected source dataset; the student is trained on a
                small fraction of the target support pool while being distilled from the frozen
                teacher. The target loader follows the family and task: positions for the localizer,
                per-location occupancy for the density maps, and activity or location sets for AMAR.
"""

import gc
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.preset import preset
from src.data.activity_transfer import (
    ACTIVITY_VOCABULARIES,
    WIMANS_ACTIVITY_ALIASES,
    activity_classes_for_domains,
    build_activity_set_labels,
    build_task_set_labels,
    load_ntu_activity_sets,
    remap_activity_set_labels,
    wimans_activities,
)
from src.data.hwild import load_hwild_room
from src.data.hwild import room_names as hwild_room_names
from src.data.load_data import encode_data_y, load_data_y, wimans_room_source
from src.data.localization_domains import (
    LOCALIZATION_PROFILES,
    configure_localization_profiles,
    localization_profile_rooms,
)
from src.data.localization_frame import (
    shared_tx_frame_bounds_m,
    tx_xy_normalized_to_meters,
)
from src.data.unified_rooms import (
    load_wimans_room,
    load_wimans_room_targets,
    normalize_xy_meters,
    wimans_room_names,
)
from src.models.AMAR_WO_RVQ import run_AMAR_WO_RVQ_few_shot
from src.models.density_map import run_density_map_few_shot
from src.models.density_map_dem import run_density_map_dem_few_shot
from src.models.dummy_model import run_dummy_few_shot
from src.models.room_localization import (
    localizer_class,
    run_few_shot_localization,
)
from src.utils import (
    apply_hp_overrides,
    build_parser,
    build_run_stem,
    join_envs,
    reserve_viz_dir,
    run_timestamp,
    save_run_outputs,
    viz_path_for_output,
)

# the model families this runner can dispatch to; any other --model value is a plain run label
MODEL_FAMILIES = ("room_localizer", "density_map", "density_map_dem", "AMAR", "AMAR_WO_RVQ",
                  "dummy_model")
TASKS_BY_MODEL_FAMILY = {
    "room_localizer": ("localization",),
    # localization = continuous x,y position prediction (the density map predicts an occupancy grid
    # in the shared room frame and reports position error); location = discrete WiMANS a-e classes,
    # used by AMAR's set head. count is the scalar count readout.
    "density_map": ("localization", "count"),
    "density_map_dem": ("localization", "count"),
    "AMAR": ("activity", "location"),
    "AMAR_WO_RVQ": ("activity", "location"),
    "dummy_model": ("localization", "count"),
}
DEFAULT_TASK_BY_MODEL_FAMILY = {
    "room_localizer": "localization",
    "density_map": "localization",
    "density_map_dem": "localization",
    "AMAR": "location",
    "AMAR_WO_RVQ": "location",
    "dummy_model": "localization",
}


def resolve_task(var_model_family, var_requested_task):
    """Resolve the default task and reject tasks the selected family cannot consume."""
    var_supported_tasks = TASKS_BY_MODEL_FAMILY[var_model_family]
    if var_requested_task is None:
        return DEFAULT_TASK_BY_MODEL_FAMILY[var_model_family]
    if var_requested_task not in var_supported_tasks:
        raise ValueError(f"--model {var_model_family!r} supports tasks "
                         f"{', '.join(var_supported_tasks)}; got --task {var_requested_task!r}")
    return var_requested_task


def parse_args():
    """
    [description]
    : parse arguments from input
    """
    var_args = build_parser(var_flags=("model", "task", "repeat", "users", "hp"),
                            var_overrides={"model": {"default": None,
                                                     "help": "model family to run "
                                                             f"({', '.join(MODEL_FAMILIES)}) or a run "
                                                             "label (default: "
                                                             "room_localizer-<backbone>)"},
                                           "task": {"default": None,
                                                    "help": "task to run (inferred from --model by "
                                                            "default)"}})
    var_args.add_argument("--backbone", default="resnet1d", choices=("that", "resnet1d"),
                          help="which localizer to build (room_localizer only). Each choice is a "
                               "complete model, backbone plus its own regression head: 'resnet1d' "
                               "(default) is ResNet1DLocalizer over the CSI window "
                               "(src/models/resnet1d.py); 'that' is RoomLocalizer with the WiMANS "
                               "THAT backbone")
    var_args.add_argument("--window", default=None, type=int, help="window length in packets")
    var_args.add_argument("--env", default=None, type=str,
                          help="legacy WiMANS source-room alias; use --train_rooms for new runs")
    var_args.add_argument("--epochs", default=None, type=int,
                          help="legacy alias setting both teacher and student epoch counts")
    var_args.add_argument("--max_samples", default=None, type=int,
                          help="cap the WiMANS samples drawn per room (quick runs / smoke tests)")
    var_args.add_argument("--features", default="full", choices=("avg", "full"),
                          help="'full' (default) keeps the whole (time, 3 TX, 3 RX, 30) CSI grid as 270 "
                               "features; 'avg' averages one antenna axis to 90, matching the H-WILD "
                               "layout the cross-dataset (H-WILD -> WiMANS) runs need")
    var_args.add_argument("--csi_type", default=None, choices=("amplitude", "phase"),
                          help="CSI representation: amplitude (default) or phase. Equivalent to "
                               "--hp data.csi_type=...; phase reads the mirrored phase directory")
    var_args.add_argument("--phase_sanitize", default=None, choices=("linear", "none"),
                          help="phase unwrap/sanitize mode; only consulted when --csi_type phase. "
                               "Equivalent to --hp data.phase.sanitize=...")
    var_args.add_argument("--no_compile", action="store_true", help="disable torch.compile of the feature extractors")
    var_args.add_argument("--train_rooms", default=None, type=str,
                          help="comma-separated teacher rooms in --train_dataset")
    var_args.add_argument("--test_rooms", default=None, type=str,
                          help="comma-separated query rooms in --test_dataset")
    var_args.add_argument("--train_dataset", default=None,
                          choices=("hwild", "wimans", "wimans_synth", "anywhere", "mix", "ntu"),
                          help="teacher/source domain profile; defaults to H-WILD for localization, "
                               "NTU for activity, and WiMANS otherwise")
    var_args.add_argument("--test_dataset", default=None,
                          choices=("hwild", "wimans", "wimans_synth", "anywhere", "mix", "ntu"),
                          help="few-shot support/query domain profile; defaults to WiMANS")
    var_args.add_argument("--max_files", default=None, type=int,
                          help="cap H-WILD captures per room or NTU-Fi HAR files per class")
    var_args.add_argument("--hwild_users", default=None, type=str,
                          help="comma-separated H-WILD volunteer ids, e.g. '1,2,3'")
    var_args.add_argument("--support_rooms", default=None, type=str,
                          help="comma-separated rooms the few-shot support set is drawn from. "
                               "Default: the query pool itself, so the support is spread across "
                               "every --test_rooms room.")
    var_args.add_argument("--few_shot_ratio", default=0.05, type=float,
                          help="fraction of the support pool (see --support_rooms) used to "
                               "fine-tune the student")
    var_args.add_argument("--kd_weight", default=1.0, type=float,
                          help="weight of the teacher distillation term (0 = supervised few-shot only)")
    var_args.add_argument("--kd_temperature", default=1.0, type=float,
                          help="temperature of the distillation soft targets (density_map_dem matches "
                               "the raw maps with smooth L1, so it ignores this)")
    var_args.add_argument("--teacher_epochs", default=None, type=int,
                          help="override the teacher's epochs (default preset['hwild']['epoch'] for "
                               "the localizer, preset['nn']['epoch'] for the density and AMAR models)")
    var_args.add_argument("--student_epochs", default=None, type=int,
                          help="override the student's epochs (default preset['hwild']['epoch'] for "
                               "the localizer, preset['nn']['epoch'] for the density and AMAR models)")
    var_args.add_argument("--no_init_from_teacher", action="store_true",
                          help="start the student from random weights instead of the teacher's "
                               "(room_localizer and AMAR_WO_RVQ; the density students always start "
                               "from random weights)")
    var_args.add_argument("--standardize", default="none", choices=("none", "window"),
                          help="'window' z-scores each CSI window (removes the per-capture gain/AGC "
                               "scale that differs between the two datasets); 'none' feeds raw amplitude")
    var_args.add_argument("--activities", default="union", choices=ACTIVITY_VOCABULARIES,
                          help="activity class space: 'union' (default) includes all selected-domain "
                               "classes; 'shared' uses only common classes for mixed datasets; "
                               "'walk_nothing' uses walk and WiMANS idle where available")
    return var_args.parse_args()


def format_result(var_model, var_task, result, var_few_shot_ratio, var_kd_weight, var_env,
                  var_family="room_localizer"):
    """
    [description]
    : build a formatted string of the per-room few-shot results. The metric keys differ per family:
      the localizer reports student/teacher mean/RMSE/median error in meters and occupancy accuracy,
      the density map reports count accuracy/MAE and occupancy accuracy/F1, and AMAR_WO_RVQ reports
      set-classification scores. Each block prints only the keys its family actually returns.
    : result: room -> averaged metric dict with avg_/se_ prefixed entries.
    : var_family: which family produced var_result, so the header prints that family's optimizer.
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"EXPERIMENT RESULTS - Model: {var_model}, Task: {var_task}")
    lines.append(f"Train env: {var_env} | Few-shot ratio: {var_few_shot_ratio} | KD weight: {var_kd_weight}")
    # The sweep cells (scripts/diagnose_lr_batch.py) differ only in these, so they must be in the
    # report for a saved run to be attributable to a cell. The teacher's own keys are printed too:
    # they are pinned, so a student sweep cannot silently retrain the reference.
    if var_family == "room_localizer":
        lines.append(f"Student lr {preset['hwild']['lr']} | batch {preset['hwild']['batch_size']} | "
                     f"teacher lr {preset['hwild'].get('teacher_lr')} | "
                     f"teacher batch {preset['hwild'].get('teacher_batch_size')}")
    else:
        lines.append(f"Student lr {preset['nn']['lr']} | batch {preset['nn']['batch_size']} | "
                     f"optimizer {preset['nn']['optimizer']}")
    lines.append("=" * 80)
    lines.append("PER_ENV_RESULTS:")
    for env_name in sorted(result):
        stats = result[env_name]
        lines.append(f"\n{env_name.upper()}:")
        if "avg_student_mean_error_m" in stats:
            # ---- room_localizer: metric distances ----
            for var_tag, var_label in (("student", "Student"),
                                       ("teacher", "Teacher (frozen, no fine-tuning)")):
                if f"avg_{var_tag}_mean_error_m" not in stats:
                    continue
                lines.append(f"  {var_label} MDE: {stats[f'avg_{var_tag}_mean_error_m']:.4f} "
                             f"± {stats[f'se_{var_tag}_mean_error_m']:.4f} m (SE) | "
                             f"RMSE {stats[f'avg_{var_tag}_rmse_m']:.4f} "
                             f"± {stats[f'se_{var_tag}_rmse_m']:.4f} m (SE) | "
                             f"Median {stats[f'avg_{var_tag}_median_error_m']:.4f} "
                             f"± {stats[f'se_{var_tag}_median_error_m']:.4f} m (SE)")
                lines.append(f"  {var_label} Occupancy Accuracy: "
                             f"{stats[f'avg_{var_tag}_occupancy_accuracy']:.4f} "
                             f"± {stats[f'se_{var_tag}_occupancy_accuracy']:.4f} (SE)")
            if "avg_const_mean_error_m" in stats:
                lines.append(f"  Constant(training) MDE: {stats['avg_const_train_mean_error_m']:.4f} m | "
                             f"RMSE {stats['avg_const_train_rmse_m']:.4f} m | "
                             f"Median {stats['avg_const_train_median_error_m']:.4f} m | "
                             f"OccAcc {stats['avg_const_train_occupancy_accuracy']:.4f}  "
                             f"(mean training position; beat this to show a transferable mapping)")
                lines.append(f"  Constant(support) MDE: {stats['avg_const_mean_error_m']:.4f} m | "
                             f"RMSE {stats['avg_const_rmse_m']:.4f} m | "
                             f"Median {stats['avg_const_median_error_m']:.4f} m | "
                             f"OccAcc {stats['avg_const_occupancy_accuracy']:.4f}  "
                             f"(mean support position; beat this to show the few-shot step learned anything)")
        elif "avg_student_accuracy" in stats:
            # ---- AMAR_WO_RVQ: set-classification scores ----
            for var_tag, var_label in (("student", "Student"),
                                       ("teacher", "Teacher (frozen, no fine-tuning)")):
                if f"avg_{var_tag}_micro_f1" not in stats:
                    continue
                lines.append(f"  {var_label} micro-F1: {stats[f'avg_{var_tag}_micro_f1']:.4f} "
                             f"± {stats[f'se_{var_tag}_micro_f1']:.4f} (SE) | "
                             f"present-F1 {stats[f'avg_{var_tag}_present_f1']:.4f} | "
                             f"present-recall {stats[f'avg_{var_tag}_present_recall']:.4f}")
                lines.append(f"  {var_label} Accuracy: {stats[f'avg_{var_tag}_accuracy']:.4f} | "
                             f"Precision {stats[f'avg_{var_tag}_precision']:.4f} | "
                             f"Recall {stats[f'avg_{var_tag}_recall']:.4f} | "
                             f"F1 {stats[f'avg_{var_tag}_f1_score']:.4f} | "
                             f"PPP {stats[f'avg_{var_tag}_perfect_prediction_percentage']:.4f} | "
                             f"TotalError {stats[f'avg_{var_tag}_total_error']:.4f}")
                if f"avg_{var_tag}_position_error_m" in stats:
                    lines.append(f"  {var_label} Position Error (m): "
                                 f"{stats[f'avg_{var_tag}_position_error_m']:.4f} "
                                 f"± {stats[f'se_{var_tag}_position_error_m']:.4f} (SE) | "
                                 f"Miss {stats[f'avg_{var_tag}_position_miss_rate']:.4f} | "
                                 f"FP {stats[f'avg_{var_tag}_position_false_positive_rate']:.4f}")
            if "avg_const_train_position_error_m" in stats:
                lines.append(f"  Constant(training) Position Error (m): "
                             f"{stats['avg_const_train_position_error_m']:.4f} | "
                             f"Constant(support) Position Error (m): "
                             f"{stats['avg_const_support_position_error_m']:.4f}")
        else:
            # ---- density map: count + occupancy read off the predicted map ----
            for var_name, var_label in (("accuracy", "Count Accuracy"),
                                        ("balanced_accuracy", "Balanced Accuracy"),
                                        ("mae", "Count MAE"),
                                        ("occupancy_accuracy", "Occupancy Accuracy"),
                                        ("occupancy_f1", "Occupancy F1")):
                if f"avg_{var_name}" not in stats:
                    continue
                lines.append(f"  {var_label}: {stats[f'avg_{var_name}']:.4f} "
                             f"± {stats[f'se_{var_name}']:.4f} (SE)")
            if "avg_threshold" in stats:
                lines.append(f"  Occupancy threshold: {stats['avg_threshold']:.4f}")
    return "\n".join(lines)

def standardize_windows(var_x):
    """
    [description]
    : z-score every CSI window over its time x subcarrier entries, removing the per-device gain/AGC
      level so only the window's frequency-selective shape is left. The simulated WiMANS source has a
      different capture gain from the real one, so this is what makes a synthetic-room-trained model
      comparable with the real rooms at test time.
    : var_x: (N, window, features) float32
    : return: same shape, float32
    """
    var_mu = var_x.mean(axis=(1, 2), keepdims=True)
    var_sd = var_x.std(axis=(1, 2), keepdims=True) + 1e-6
    return ((var_x - var_mu) / var_sd).astype(np.float32)


def room_layout(var_room):
    """
    [description]
    : the preset layout of a room key, resolving a synthetic "<room><suffix>" key to its real base
      room. The density and location-task AMAR runners need preset["layouts"], so a room without one
      (e.g. the "anywhere" source, which has no fixed location grid) is rejected here with a clear
      message instead of a KeyError deep inside the model.
    """
    var_base = wimans_room_source(var_room)[0]
    var_layout = preset["layouts"].get(var_base)
    if var_layout is None:
        raise ValueError(f"room {var_room!r} (base {var_base!r}) has no preset['layouts'] entry; "
                         f"the density and AMAR runners need a room with the five fixed locations. "
                         f"Pass real WiMANS rooms via --train_rooms/--test_rooms/--support_rooms")
    return var_layout


def _dataset_rooms(var_dataset, var_family="room_localizer"):
    if var_dataset in LOCALIZATION_PROFILES:
        var_rooms = localization_profile_rooms(var_dataset)
        if var_family != "room_localizer":
            return [var_room for var_room in var_rooms if var_room != "anywhere"]
        return var_rooms
    if var_dataset == "ntu":
        return ["ntu_har"]
    raise ValueError(f"unknown dataset {var_dataset!r}")


def position_bank(var_rooms):
    """
    [description]
    : build the {room: {class index: (x, y) in meters}} bank the constant baselines use to turn
      occupancy labels into positions. The index order is sorted(layout), the same order the density
      and dummy loaders write their occupancy columns in. The preset layouts are normalized by
      1000 cm, so multiplying by 10 puts the bank in the metres-from-transmitter frame the position
      error metric expects.
    """
    var_bank = {}
    for var_room in var_rooms:
        var_layout = room_layout(var_room)
        var_bank[var_room] = {var_idx: tuple(float(var_coord) * 10.0 for var_coord in var_layout[var_name])
                              for var_idx, var_name in enumerate(sorted(var_layout))}
    return var_bank


def room_slot_classes(var_pos, var_mask, var_layout):
    """
    [description]
    : map the per-user positions of load_wimans_room back onto the room's discrete locations.
    : var_pos: (N, MAX_USERS, 2) normalized in the centered shared TX frame
    : var_mask: (N, MAX_USERS) 0/1 occupant mask
    : return: (slot_class (N, MAX_USERS) int, matched (N, MAX_USERS) bool, location_names).
      slot_class is the index into the sorted layout keys; a slot whose position matches no location
      is left as len(location_names), the no-object class.
    """
    var_names = sorted(var_layout)
    var_coords = np.asarray([var_layout[var_name] for var_name in var_names], dtype=np.float32)
    # centered shared normalized -> meters -> the layout's 10 m units
    var_units = tx_xy_normalized_to_meters(var_pos) / 10.0
    var_dist = np.linalg.norm(var_units[:, :, None, :] - var_coords[None, None, :, :], axis=-1)
    var_matched = var_dist.min(axis=-1) < 1e-4
    var_slot_class = np.where(var_matched, var_dist.argmin(axis=-1), len(var_names))
    var_slot_class = np.where(var_mask > 0, var_slot_class, len(var_names))
    return var_slot_class.astype(np.int64), var_matched, var_names


def load_room_targets(var_room, var_args, var_tag, var_family="room_localizer",
                      var_task="localization"):
    """
    [description]
    : load one room from H-WILD or WiMANS, real ("<room>") or synthetic ("<room><suffix>"), with the
      targets its model family consumes:
        room_localizer -- single-occupant (X, XY) samples in the transmitter-anchored metric frame
          (only one position can be regressed, so multi-occupant frames are dropped);
        density_map / density_map_dem -- every frame as (X, occupancy), one 0/1 column per location
          in the sorted layout order, i.e. the label encode_occupancy_y builds;
        AMAR_WO_RVQ -- every frame as (X, set labels), using the selected activity or location task;
        dummy_model -- scalar count for --task count, per-user one-hot locations for --task
          localization (the position constant is built from those labels).
      load_wimans_room routes a synthetic key to the simulated source through wimans_room_source
      (preset["data"]["synth_wimans"]) while keeping its real room's layout and physical frame.
      --features picks the CSI layout: 270 (full 3 x 3 grid, the default for this WiMANS-only run)
      or 90 (one antenna axis averaged).
    : return: (X, y)
    """
    if var_family == "room_localizer" and var_room in hwild_room_names():
        var_hwild_users = ([var_user.strip() for var_user in var_args.hwild_users.split(',')]
                           if var_args.hwild_users else None)
        var_x, var_y, var_meta = load_hwild_room(
            var_room, var_window=preset["hwild"]["window"],
            var_users=var_hwild_users, var_max_files=var_args.max_files, var_frame="tx")
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} XY {var_y.shape} "
              f"({var_meta['num_files']} captures)")
        return var_x, var_y
    if var_room not in wimans_room_names():
        raise ValueError(f"unknown room {var_room!r}; not in "
                         f"{wimans_room_names() + hwild_room_names()}")
    var_users = ([var_user.strip() for var_user in var_args.users.split(',')]
                 if var_args.users else None)
    if var_family == "room_localizer":
        var_x, var_y = load_wimans_room_targets(var_room, var_max_samples=var_args.max_samples,
                                                var_length=preset["hwild"]["window"],
                                                var_antennas=var_args.features)
        if len(var_x) == 0:
            raise ValueError(f"no single-occupant WiMANS frames for {var_room!r}")
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} XY {var_y.shape} "
              f"({len(np.unique(var_y.round(3), axis=0))} distinct positions)")
        return var_x, var_y
    #
    # density / AMAR: keep every frame (empty room and several occupants included)
    var_x, var_pos, var_mask = load_wimans_room(var_room, var_max_samples=var_args.max_samples,
                                                var_length=preset["hwild"]["window"],
                                                var_users=var_users,
                                                var_antennas=var_args.features)
    if var_family == "dummy_model":
        if var_task == "count":
            # scalar count, so the dummy's output is the mean number of people (the same target
            # encode_count gives the single-room and cross-domain count baselines)
            var_y = var_mask.sum(axis=1).astype(np.int64)
            print(f"[{var_tag}]{var_room:12s} X {var_x.shape} COUNT {var_y.shape} "
                  f"(counts {np.bincount(var_y)})")
        else:
            # per-user one-hot, so summing the user axis gives the number of people, not just the
            # number of occupied cells; the position constant can then repeat the mean people count
            var_layout = room_layout(var_room)
            var_slot_class, _, var_names = room_slot_classes(var_pos, var_mask, var_layout)
            var_y = np.zeros((len(var_x), var_slot_class.shape[1], len(var_names)), dtype=np.float32)
            for var_slot in range(var_slot_class.shape[1]):
                var_valid = ((var_mask[:, var_slot] > 0)
                             & (var_slot_class[:, var_slot] < len(var_names)))
                var_y[np.arange(len(var_x))[var_valid], var_slot,
                      var_slot_class[var_valid, var_slot]] = 1.0
            print(f"[{var_tag}]{var_room:12s} X {var_x.shape} LOC {var_y.shape} "
                  f"(counts {np.bincount(var_y.sum(axis=(1, 2)).astype(int))})")
    elif var_family in ("density_map", "density_map_dem"):
        var_layout = room_layout(var_room)
        var_slot_class, _, var_names = room_slot_classes(var_pos, var_mask, var_layout)
        var_y = np.zeros((len(var_x), len(var_names)), dtype=np.float32)
        for var_slot in range(var_slot_class.shape[1]):
            var_valid = var_mask[:, var_slot] > 0
            var_is_class = var_valid & (var_slot_class[:, var_slot] < len(var_names))
            var_y[np.arange(len(var_x))[var_is_class], var_slot_class[var_is_class, var_slot]] = 1.0
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} OCC {var_y.shape} "
              f"(counts {np.bincount(var_y.sum(axis=1).astype(int))})")
    elif var_task == "activity":
        var_base, _, var_data_y, var_bands = wimans_room_source(var_room)
        var_annotations = load_data_y(var_data_y, ["wimans-24" if var_base == "anywhere"
                                                   else var_base], var_bands,
                                      var_users if var_users is not None
                                      else preset["data"]["num_users"])
        if var_args.max_samples is not None and len(var_annotations) > var_args.max_samples:
            var_keep = np.sort(np.random.RandomState(39).choice(
                len(var_annotations), var_args.max_samples, replace=False))
            var_annotations = var_annotations.iloc[var_keep]
        if len(var_annotations) != len(var_x):
            raise ValueError(f"activity annotations for {var_room!r} have {len(var_annotations)} "
                             f"rows but the CSI loader returned {len(var_x)} frames")
        for var_col in (f"user_{var_idx}_activity" for var_idx in range(1, 7)):
            var_annotations[var_col] = var_annotations[var_col].replace(WIMANS_ACTIVITY_ALIASES)
        var_activity_labels = encode_data_y(var_annotations, var_task)
        var_y = build_task_set_labels(var_activity_labels, var_task,
                                      preset["nn"]["num_obj_queries"])
        var_activity_names = [var_name for var_name in preset["encoding"]["activity"]
                              if var_name != "nan"]
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} SET {var_y.shape} "
              f"(activities {', '.join(var_activity_names)})")
    else:
        var_layout = room_layout(var_room)
        var_slot_class, _, var_names = room_slot_classes(var_pos, var_mask, var_layout)
        var_class_lists = [var_slot_class[var_row][var_mask[var_row] > 0].tolist()
                           for var_row in range(len(var_x))]
        var_y = build_activity_set_labels(var_class_lists, preset["nn"]["num_obj_queries"],
                                          len(var_names) + 1)
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} SET {var_y.shape} "
              f"(locations {', '.join(var_names)})")
    return var_x, var_y


def _load_activity_rooms(var_dataset, var_rooms, var_args, var_tag, var_activity_classes):
    if var_dataset == "ntu":
        var_features = 90 if var_args.features == "avg" else 270
        var_x, var_y, _ = load_ntu_activity_sets(
            var_activity_classes, var_root=preset["ntu_har"]["path"],
            var_splits=preset["ntu_har"]["splits"], var_features=var_features,
            var_max_files=var_args.max_files, var_standardize="none")
        print(f"[{var_tag}]NTU-Fi HAR X {var_x.shape} SET {var_y.shape}")
        return {"ntu_har": (var_x, var_y)}
    if var_dataset != "wimans":
        raise ValueError(f"activity transfer supports 'wimans' or 'ntu', got {var_dataset!r}")
    var_sets = {}
    for var_room in var_rooms:
        var_x, var_y = load_room_targets(var_room, var_args, var_tag, "AMAR_WO_RVQ", "activity")
        var_y = remap_activity_set_labels(var_y, wimans_activities(), var_activity_classes)
        var_sets[var_room] = (var_x, var_y)
    return var_sets


def run():
    """
    [description]
    : run few-shot knowledge distillation for the --model family. The teacher is trained on the
      --train_rooms rooms (real or synthetic WiMANS), then frozen; the student is fine-tuned on a
      --few_shot_ratio fraction of the --support_rooms pool (default: the query rooms) with the
      family's supervised loss plus --kd_weight * the distillation term against the teacher. Every
      --test_rooms room is scored on the frames held out of both the support set and the student's
      validation slice.
    """
    SEED = 103
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    var_args = parse_args()
    if var_args.epochs is not None:
        if var_args.teacher_epochs is None:
            var_args.teacher_epochs = var_args.epochs
        if var_args.student_epochs is None:
            var_args.student_epochs = var_args.epochs
    var_hp_overrides = list(var_args.hp or [])
    if var_args.csi_type is not None:
        var_hp_overrides.append(f"data.csi_type={var_args.csi_type}")
    if var_args.phase_sanitize is not None:
        var_hp_overrides.append(f"data.phase.sanitize={var_args.phase_sanitize}")
    var_hp_applied = apply_hp_overrides(var_hp_overrides)
    var_model_family = var_args.model if var_args.model in MODEL_FAMILIES else "room_localizer"
    var_model = var_args.model or f"room_localizer-{var_args.backbone}"
    var_task = resolve_task(var_model_family, var_args.task)
    var_load_family = var_model_family
    var_repeat = var_args.repeat
    var_users = ([u.strip() for u in var_args.users.split(',')]
                 if var_args.users else preset["data"]["num_users"])
    if var_model_family == "room_localizer":
        var_default_train_dataset = "hwild"
    elif var_task == "activity":
        var_default_train_dataset = "ntu"
    else:
        var_default_train_dataset = "wimans"
    var_train_dataset = var_args.train_dataset or var_default_train_dataset
    var_test_dataset = var_args.test_dataset or "wimans"
    if var_args.env:
        if var_args.train_rooms:
            raise ValueError("use either legacy --env or --train_rooms, not both")
        if var_args.train_dataset is None:
            var_train_dataset = "wimans"
        if var_args.test_dataset is None:
            var_test_dataset = "wimans"
        if var_train_dataset != "wimans":
            raise ValueError("legacy --env selects a WiMANS room; use --train_rooms for other datasets")
    if var_train_dataset == "ntu" and var_args.train_rooms:
        raise ValueError("NTU-Fi HAR uses a deterministic sample split; --train_rooms is not supported")
    if var_test_dataset == "ntu" and var_args.test_rooms:
        raise ValueError("NTU-Fi HAR uses a deterministic sample split; --test_rooms is not supported")
    if var_model_family == "room_localizer":
        if (var_train_dataset not in ("hwild", "wimans", "wimans_synth", "anywhere", "mix")
                or var_test_dataset not in ("hwild", "wimans", "wimans_synth", "anywhere", "mix")):
            raise ValueError("localization supports hwild, wimans, wimans_synth, anywhere, or mix")
    elif var_task == "activity":
        if var_model_family not in ("AMAR", "AMAR_WO_RVQ"):
            raise ValueError("activity transfer requires --model AMAR_WO_RVQ")
        if var_train_dataset not in ("wimans", "ntu") or var_test_dataset not in ("wimans", "ntu"):
            raise ValueError("activity supports WiMANS and NTU-Fi HAR datasets only")
    elif var_train_dataset != "wimans" or var_test_dataset != "wimans":
        raise ValueError(f"{var_model_family} task {var_task!r} supports WiMANS rooms only")

    if var_model_family == "room_localizer":
        configure_localization_profiles((var_train_dataset, var_test_dataset))
    var_source_names = _dataset_rooms(var_train_dataset, var_model_family)
    var_target_names = _dataset_rooms(var_test_dataset, var_model_family)
    if var_args.train_rooms:
        var_train_rooms = [var_room.strip() for var_room in var_args.train_rooms.split(',')]
    elif var_args.env:
        var_train_rooms = [var_args.env]
    elif var_train_dataset == var_test_dataset and var_train_dataset != "ntu":
        var_train_rooms = var_source_names[:-1]
    else:
        var_train_rooms = list(var_source_names)
    if var_args.test_rooms:
        var_test_rooms = [var_room.strip() for var_room in var_args.test_rooms.split(',')]
    elif var_train_dataset == var_test_dataset and var_train_dataset != "ntu":
        var_test_rooms = [var_room for var_room in var_target_names
                          if var_room not in var_train_rooms]
    else:
        var_test_rooms = list(var_target_names)
    if (var_train_dataset == var_test_dataset and var_train_dataset != "ntu"
            and var_args.test_rooms and not var_args.train_rooms):
        var_train_rooms = [var_room for var_room in var_source_names
                           if var_room not in var_test_rooms]
    if var_train_dataset == "ntu":
        var_train_rooms = ["ntu_har"]
    if var_test_dataset == "ntu":
        var_test_rooms = ["ntu_har"]
    if not var_train_rooms or not var_test_rooms:
        raise ValueError("few-shot transfer requires non-empty source and target room sets")
    var_support_rooms = ([var_room.strip() for var_room in var_args.support_rooms.split(',')]
                         if var_args.support_rooms else None)
    if var_support_rooms:
        if var_test_dataset == "ntu":
            var_invalid_support = sorted(set(var_support_rooms) - {"ntu_har"})
        else:
            var_invalid_support = sorted(set(var_support_rooms) - set(var_target_names))
        if var_invalid_support:
            raise ValueError(f"support rooms {var_invalid_support} are not in "
                             f"--test_dataset {var_test_dataset!r}")

    if var_support_rooms is None and var_test_dataset == "wimans":
        var_real_query_rooms = [var_room for var_room in var_test_rooms
                                if var_room in preset["data"]["environment"]]
        if var_real_query_rooms and len(var_real_query_rooms) != len(var_test_rooms):
            var_support_rooms = var_real_query_rooms
    # the teacher's data and the student's support/query pool must be disjoint
    if var_train_dataset == var_test_dataset == "ntu":
        pass
    elif set(var_train_rooms) & set(var_test_rooms):
        raise ValueError(f"train rooms {var_train_rooms} and test rooms {var_test_rooms} overlap")
    if (var_train_dataset == var_test_dataset and var_train_dataset != "ntu"
            and var_support_rooms and set(var_train_rooms) & set(var_support_rooms)):
        raise ValueError(f"train rooms {var_train_rooms} and support rooms {var_support_rooms} "
                         f"overlap")
    if var_args.window is not None:
        preset["hwild"]["window"] = var_args.window

    train_sets_by_room, test_sets_by_room, support_sets_by_room = {}, {}, {}
    var_class_names = None
    if var_task == "activity":
        var_class_names = activity_classes_for_domains(
            (var_train_dataset, var_test_dataset), preset["ntu_har"]["path"],
            preset["ntu_har"]["splits"], var_args.activities)
        if var_train_dataset == var_test_dataset == "ntu":
            var_features = 90 if var_args.features == "avg" else 270
            var_x, var_y, _ = load_ntu_activity_sets(
                var_class_names, var_root=preset["ntu_har"]["path"],
                var_splits=preset["ntu_har"]["splits"], var_features=var_features,
                var_max_files=var_args.max_files, var_standardize="none")
            var_perm = np.random.RandomState(39).permutation(len(var_x))
            var_num_train = max(1, int(round(0.7 * len(var_x))))
            var_train_idx, var_pool_idx = np.sort(var_perm[:var_num_train]), np.sort(var_perm[var_num_train:])
            if len(var_pool_idx) < 3:
                raise ValueError("NTU-Fi HAR has too few frames for separate train and few-shot pools")
            train_sets_by_room["ntu_har_train"] = (var_x[var_train_idx], var_y[var_train_idx])
            test_sets_by_room["ntu_har_test"] = (var_x[var_pool_idx], var_y[var_pool_idx])
            var_train_rooms = ["ntu_har_train"]
            var_test_rooms = ["ntu_har_test"]
            if var_support_rooms == ["ntu_har"]:
                var_support_rooms = ["ntu_har_test"]
        else:
            train_sets_by_room = _load_activity_rooms(
                var_train_dataset, var_train_rooms if var_train_dataset == "wimans" else None,
                var_args, "train] ", var_class_names)
            test_sets_by_room = _load_activity_rooms(
                var_test_dataset, var_test_rooms if var_test_dataset == "wimans" else None,
                var_args, "test]  ", var_class_names)
    else:
        if (var_model_family == "room_localizer"
                and any(var_room in hwild_room_names()
                        for var_room in var_train_rooms + var_test_rooms + (var_support_rooms or []))
                and var_args.features != "avg"):
            print("H-WILD uses 90 features; averaging WiMANS antennas for a compatible input.")
            var_args.features = "avg"
        for var_room in var_train_rooms:
            train_sets_by_room[var_room] = load_room_targets(
                var_room, var_args, "train] ", var_load_family, var_task)
        for var_room in var_test_rooms:
            test_sets_by_room[var_room] = load_room_targets(
                var_room, var_args, "test]  ", var_load_family, var_task)
    # the support rooms are loaded even when they are not scored on, so the student can be given
    # data from a room the query set never touches
    for var_room in (var_support_rooms or []):
        if var_room in test_sets_by_room:
            continue
        support_sets_by_room[var_room] = load_room_targets(
            var_room, var_args, "support]", var_load_family, var_task)
    if var_model_family in ("AMAR", "AMAR_WO_RVQ"):
        if var_task == "location":
            var_class_names = sorted(room_layout(var_train_rooms[0]))
            for var_room in var_train_rooms + var_test_rooms + (var_support_rooms or []):
                var_room_classes = sorted(room_layout(var_room))
                if var_room_classes != var_class_names:
                    raise ValueError(f"AMAR_WO_RVQ requires the same location classes in every room; "
                                     f"{var_room!r} has {var_room_classes}, expected {var_class_names}")

    #
    # -------------------------------- shared transmitter frame ---------------------------------
    # only the localizer predicts continuous coordinates; density maps and location-task AMAR use
    # the discrete room frame, while activity-task AMAR has no room-layout dependency
    var_rect = None
    if var_model_family == "room_localizer":
        var_rect = shared_tx_frame_bounds_m()
        print(f"\nTransmitter-anchored frame rectangle (m): x [{var_rect[0]:.2f}, {var_rect[1]:.2f}], "
              f"y [{var_rect[2]:.2f}, {var_rect[3]:.2f}]  "
              f"(span {var_rect[1] - var_rect[0]:.2f} x {var_rect[3] - var_rect[2]:.2f} m)")
    if var_args.standardize == "window":
        for var_sets in (train_sets_by_room, test_sets_by_room, support_sets_by_room):
            for var_room, (var_x, var_y) in var_sets.items():
                var_sets[var_room] = (standardize_windows(var_x), var_y)
        print("CSI: per-window z-score (gain/AGC removed)")
    else:
        print("CSI: raw amplitude")
    if var_model_family == "room_localizer":
        for var_sets in (train_sets_by_room, test_sets_by_room, support_sets_by_room):
            for var_room, (var_x, var_y) in var_sets.items():
                var_sets[var_room] = (var_x, normalize_xy_meters(var_y, var_rect))

    var_pool_sets_by_room = {**test_sets_by_room, **support_sets_by_room}
    var_position_bank = None
    if ((var_model_family in ("AMAR", "AMAR_WO_RVQ") and var_task == "location")
            or (var_model_family == "dummy_model" and var_task == "localization")):
        var_all_rooms = list(dict.fromkeys(var_train_rooms + var_test_rooms
                                          + (var_support_rooms or [])))
        var_position_bank = position_bank(var_all_rooms)
    var_output_dir = preset["path"].get("save_dir", "output")
    var_save_path = reserve_viz_dir(
        path=viz_path_for_output(
            var_output_dir, "few_shot_multi_rooms",
            f"few_shot_{var_train_dataset}_to_{var_test_dataset}",
            '_'.join(var_train_rooms)))
    match var_model_family:
        case "room_localizer":
            var_results = run_few_shot_localization(
                train_sets_by_room, var_pool_sets_by_room,
                var_few_shot_ratio=var_args.few_shot_ratio, var_kd_weight=var_args.kd_weight,
                var_repeat=var_repeat, var_teacher_epochs=var_args.teacher_epochs,
                var_student_epochs=var_args.student_epochs,
                var_init_from_teacher=not var_args.no_init_from_teacher,
                var_bounds=var_rect, save_path=var_save_path,
                var_support_rooms=var_support_rooms, var_query_rooms=var_test_rooms,
                var_model_factory=localizer_class(var_args.backbone))
        case "density_map":
            var_results = run_density_map_few_shot(
                train_sets_by_room, var_pool_sets_by_room,
                var_few_shot_ratio=var_args.few_shot_ratio,
                var_kd_weight=var_args.kd_weight,
                var_kd_temperature=var_args.kd_temperature,
                var_teacher_epochs=var_args.teacher_epochs,
                var_student_epochs=var_args.student_epochs,
                var_compile=not var_args.no_compile,
                var_repeat=var_repeat, var_task=var_task, save_path=var_save_path,
                var_support_rooms=var_support_rooms, var_query_rooms=var_test_rooms)
        case "density_map_dem":
            var_results = run_density_map_dem_few_shot(
                train_sets_by_room, var_pool_sets_by_room,
                var_few_shot_ratio=var_args.few_shot_ratio,
                var_kd_weight=var_args.kd_weight,
                var_kd_temperature=var_args.kd_temperature,
                var_teacher_epochs=var_args.teacher_epochs,
                var_student_epochs=var_args.student_epochs,
                var_compile=not var_args.no_compile,
                var_repeat=var_repeat, var_task=var_task, save_path=var_save_path,
                var_support_rooms=var_support_rooms, var_query_rooms=var_test_rooms)
        case "AMAR" | "AMAR_WO_RVQ":
            var_results = run_AMAR_WO_RVQ_few_shot(
                train_sets_by_room, var_pool_sets_by_room,
                var_few_shot_ratio=var_args.few_shot_ratio,
                var_kd_weight=var_args.kd_weight,
                var_kd_temperature=var_args.kd_temperature,
                var_teacher_epochs=var_args.teacher_epochs,
                var_student_epochs=var_args.student_epochs,
                var_init_from_teacher=not var_args.no_init_from_teacher,
                var_compile=not var_args.no_compile,
                var_repeat=var_repeat, var_task=var_task, var_env=var_train_rooms,
                save_path=var_save_path, var_class_names=var_class_names,
                var_support_rooms=var_support_rooms, var_query_rooms=var_test_rooms,
                var_location_positions=var_position_bank)
        case "dummy_model":
            var_results = run_dummy_few_shot(
                train_sets_by_room, var_pool_sets_by_room,
                var_few_shot_ratio=var_args.few_shot_ratio,
                var_kd_weight=var_args.kd_weight,
                var_kd_temperature=var_args.kd_temperature,
                var_teacher_epochs=var_args.teacher_epochs,
                var_student_epochs=var_args.student_epochs,
                var_compile=not var_args.no_compile,
                var_repeat=var_repeat, var_task=var_task, var_env=var_train_rooms,
                save_path=var_save_path, var_support_envs=var_support_rooms,
                var_query_envs=var_test_rooms,
                var_location_positions=var_position_bank)
    

    # run few-shot distillation

    var_init_from_teacher = (not var_args.no_init_from_teacher)
    var_default_teacher_epochs = preset["nn"]["epoch"]
    if var_model_family == "room_localizer":
        var_default_teacher_epochs = preset["hwild"].get("teacher_epochs")
        if var_default_teacher_epochs is None:
            var_default_teacher_epochs = preset["hwild"]["epoch"]
    var_default_student_epochs = (
        preset["hwild"]["epoch"]
        if var_model_family == "room_localizer" else preset["nn"]["epoch"])
    var_result = {
        "protocol": (f"train on {var_train_dataset} -> few-shot fine-tune and test on "
                     f"{var_test_dataset}"),
        "model": var_model,
        "model_family": var_model_family,
        "task": var_task,
        "train_dataset": var_train_dataset,
        "test_dataset": var_test_dataset,
        "activities": var_args.activities if var_task == "activity" else None,
        "activity_classes": var_class_names if var_task == "activity" else None,
        "train_rooms": var_train_rooms,
        "test_rooms": var_test_rooms,
        "support_rooms": (var_support_rooms if var_support_rooms else var_test_rooms),
        "support_rooms_explicit": bool(var_support_rooms),
        "few_shot_ratio": var_args.few_shot_ratio,
        "kd_weight": var_args.kd_weight,
        "kd_temperature": var_args.kd_temperature,
        "init_from_teacher": var_init_from_teacher,
        "repeat": var_repeat,
        "teacher_epochs": (var_args.teacher_epochs if var_args.teacher_epochs is not None
                           else var_default_teacher_epochs),
        "teacher_lr": (preset["hwild"].get("teacher_lr")
                       if var_model_family == "room_localizer" else preset["nn"]["lr"]),
        "teacher_batch_size": (preset["hwild"].get("teacher_batch_size")
                               if var_model_family == "room_localizer"
                               else preset["nn"]["batch_size"]),
        "student_epochs": (var_args.student_epochs if var_args.student_epochs is not None
                           else var_default_student_epochs),
        "window": preset["hwild"]["window"],
        "max_samples": var_args.max_samples,
        "features": var_args.features,
        "backbone": var_args.backbone,
        "users": var_users,
        "standardize": var_args.standardize,
        "hp_overrides": var_hp_applied,
        "tx_frame_rect_m": var_rect,
        "visualizations_dir": str(var_save_path),
        "per_env": var_results,
    }

    formatted = format_result(var_model, var_task, var_results, var_args.few_shot_ratio,
                              var_args.kd_weight, join_envs(var_train_rooms), var_model_family)
    formatted += f"\n\nVisualizations saved to: {var_save_path}"

    var_epochs_tag = (var_args.student_epochs if var_args.student_epochs is not None
                      else var_default_student_epochs)
    var_stem = build_run_stem(var_model, var_task, f"train-{join_envs(var_train_rooms)}",
                              f"test-{join_envs(var_test_rooms)}", f"k{var_args.few_shot_ratio}",
                              f"r{var_repeat}", f"e{var_epochs_tag}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        var_output_dir, "few_shot_multi_rooms", var_stem, var_result, formatted)

    print(formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")
    print(f"Visualizations saved to: {var_save_path}")

    # release the multi-GB per-room arrays before the process exits
    del train_sets_by_room, test_sets_by_room, support_sets_by_room
    gc.collect()


if __name__ == "__main__":
    var_start = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - var_start))