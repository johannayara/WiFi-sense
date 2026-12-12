"""
[file]          run_few_shot_multi_rooms.py
[description]   Few-shot knowledge distillation across WiMANS rooms, dispatched by --model:

                  room_localizer  (default) continuous position regression, single-occupant frames
                  density_map     group-count / occupancy map, BCE objective
                  density_map_dem group-count / occupancy map, DEM (smooth-L1) objective
                  AMAR_WO_RVQ     set prediction of the occupied locations

                The teacher is trained on the training rooms; the student is trained on a small
                fraction of the support rooms or test rooms while being distilled from the frozen
                teacher. The target loader follows the family: positions for the localizer,
                per-location occupancy for the density maps, and per-location one-hot sets for AMAR.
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
from src.data.activity_transfer import build_activity_set_labels
from src.data.load_data import wimans_room_source
from src.data.unified_rooms import (
    WIMANS_EXTENT_M,
    load_wimans_room,
    load_wimans_room_targets,
    normalize_xy_meters,
    wimans_room_names,
)
from src.models.AMAR_WO_RVQ import run_AMAR_WO_RVQ_few_shot
from src.models.density_map import run_density_map_few_shot
from src.models.density_map_dem import run_density_map_dem_few_shot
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
)

# the model families this runner can dispatch to; any other --model value is a plain run label
MODEL_FAMILIES = ("room_localizer", "density_map", "density_map_dem", "AMAR_WO_RVQ")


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
                                           "task": {"default": "localization",
                                                    "help": "task label recorded in the result record"}})
    var_args.add_argument("--backbone", default="resnet1d", choices=("that", "resnet1d"),
                          help="which localizer to build (room_localizer only). Each choice is a "
                               "complete model, backbone plus its own regression head: 'resnet1d' "
                               "(default) is ResNet1DLocalizer over the CSI window "
                               "(src/models/resnet1d.py); 'that' is RoomLocalizer with the WiMANS "
                               "THAT backbone")
    var_args.add_argument("--window", default=None, type=int, help="window length in packets")
    var_args.add_argument("--max_samples", default=None, type=int,
                          help="cap the WiMANS samples drawn per room (quick runs / smoke tests)")
    var_args.add_argument("--features", default="full", choices=("avg", "full"),
                          help="'full' (default) keeps the whole (time, 3 TX, 3 RX, 30) CSI grid as 270 "
                               "features; 'avg' averages one antenna axis to 90, matching the H-WILD "
                               "layout the cross-dataset (H-WILD -> WiMANS) runs need")
    var_args.add_argument("--no_compile", action="store_true", help="disable torch.compile of the feature extractors")
    var_args.add_argument("--train_rooms", default=None, type=str,
                          help="comma-separated teacher rooms (default: every WiMANS room, real and "
                               "synthetic)")
    var_args.add_argument("--test_rooms", default=None, type=str,
                          help="comma-separated rooms forming the query pool "
                               "(default: WiMANS)")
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
      room. The density and AMAR runners render per-location kernels from preset["layouts"], so a
      room without one (e.g. the "anywhere" source, which has no fixed location grid) is rejected
      here with a clear message instead of a KeyError deep inside the model.
    """
    var_base = wimans_room_source(var_room)[0]
    var_layout = preset["layouts"].get(var_base)
    if var_layout is None:
        raise ValueError(f"room {var_room!r} (base {var_base!r}) has no preset['layouts'] entry; "
                         f"the density and AMAR runners need a room with the five fixed locations. "
                         f"Pass real WiMANS rooms via --train_rooms/--test_rooms/--support_rooms")
    return var_layout


def room_slot_classes(var_pos, var_mask, var_layout):
    """
    [description]
    : map the per-user positions of load_wimans_room back onto the room's discrete locations.
    : var_pos: (N, MAX_USERS, 2) normalized to WIMANS_BOUNDS
    : var_mask: (N, MAX_USERS) 0/1 occupant mask
    : return: (slot_class (N, MAX_USERS) int, matched (N, MAX_USERS) bool, location_names).
      slot_class is the index into the sorted layout keys; a slot whose position matches no location
      is left as len(location_names), the no-object class.
    """
    var_names = sorted(var_layout)
    var_coords = np.asarray([var_layout[var_name] for var_name in var_names], dtype=np.float32)
    # WIMANS_BOUNDS normalized -> meters -> the layout's 10 m units
    var_units = var_pos * (np.asarray(WIMANS_EXTENT_M, dtype=np.float32) / 10.0)
    var_dist = np.linalg.norm(var_units[:, :, None, :] - var_coords[None, None, :, :], axis=-1)
    var_matched = var_dist.min(axis=-1) < 1e-4
    var_slot_class = np.where(var_matched, var_dist.argmin(axis=-1), len(var_names))
    var_slot_class = np.where(var_mask > 0, var_slot_class, len(var_names))
    return var_slot_class.astype(np.int64), var_matched, var_names


def load_room_wimans(var_room, var_args, var_tag, var_family="room_localizer"):
    """
    [description]
    : load one WiMANS room, real ("<room>") or synthetic ("<room><suffix>"), with the targets its
      model family consumes:
        room_localizer -- single-occupant (X, XY) samples in the transmitter-anchored metric frame
          (only one position can be regressed, so multi-occupant frames are dropped);
        density_map / density_map_dem -- every frame as (X, occupancy), one 0/1 column per location
          in the sorted layout order, i.e. the label encode_occupancy_y builds;
        AMAR_WO_RVQ -- every frame as (X, set labels), the per-location one-hot set
          build_activity_set_labels builds, so the model's set head predicts occupant locations.
      load_wimans_room routes a synthetic key to the simulated source through wimans_room_source
      (preset["data"]["synth_wimans"]) while keeping its real room's layout and physical frame.
      --features picks the CSI layout: 270 (full 3 x 3 grid, the default for this WiMANS-only run)
      or 90 (one antenna axis averaged).
    : return: (X, y)
    """
    if var_room not in wimans_room_names():
        raise ValueError(f"unknown room {var_room!r}; not in {wimans_room_names()}")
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
                                                var_antennas=var_args.features)
    var_layout = room_layout(var_room)
    var_slot_class, _, var_names = room_slot_classes(var_pos, var_mask, var_layout)
    if var_family in ("density_map", "density_map_dem"):
        var_y = np.zeros((len(var_x), len(var_names)), dtype=np.float32)
        for var_slot in range(var_slot_class.shape[1]):
            var_valid = var_mask[:, var_slot] > 0
            var_is_class = var_valid & (var_slot_class[:, var_slot] < len(var_names))
            var_y[np.arange(len(var_x))[var_is_class], var_slot_class[var_is_class, var_slot]] = 1.0
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} OCC {var_y.shape} "
              f"(counts {np.bincount(var_y.sum(axis=1).astype(int))})")
    else:
        var_class_lists = [var_slot_class[var_row][var_mask[var_row] > 0].tolist()
                           for var_row in range(len(var_x))]
        var_y = build_activity_set_labels(var_class_lists, preset["nn"]["num_obj_queries"],
                                          len(var_names) + 1)
        print(f"[{var_tag}]{var_room:12s} X {var_x.shape} SET {var_y.shape} "
              f"(locations {', '.join(var_names)})")
    return var_x, var_y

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
    var_hp_applied = apply_hp_overrides(var_args.hp)
    var_model_family = var_args.model if var_args.model in MODEL_FAMILIES else "room_localizer"
    var_model = var_args.model or f"room_localizer-{var_args.backbone}"
    if var_args.task == "localization":
        # the parser's default label; name the task each family actually scores
        var_task = {"room_localizer": "localization", "density_map": "count",
                    "density_map_dem": "count", "AMAR_WO_RVQ": "location"}[var_model_family]
    else:
        var_task = var_args.task
    var_repeat = var_args.repeat
    var_users = [u.strip() for u in var_args.users.split(',')]

    var_train_rooms = ([var_room.strip() for var_room in var_args.train_rooms.split(',')]
                       if var_args.train_rooms else wimans_room_names())
    var_test_rooms = ([var_room.strip() for var_room in var_args.test_rooms.split(',')]
                      if var_args.test_rooms else wimans_room_names())
    var_support_rooms = ([var_room.strip() for var_room in var_args.support_rooms.split(',')]
                         if var_args.support_rooms else None)

    if var_support_rooms is None:
        var_real_query_rooms = [var_room for var_room in var_test_rooms
                                if var_room in preset["data"]["environment"]]
        if len(var_real_query_rooms) != len(var_test_rooms):
            var_support_rooms = var_real_query_rooms
    # the teacher's data and the student's support/query pool must be disjoint
    if set(var_train_rooms) & set(var_test_rooms):
        raise ValueError(f"train rooms {var_train_rooms} and test rooms {var_test_rooms} overlap")
    if var_support_rooms and set(var_train_rooms) & set(var_support_rooms):
        raise ValueError(f"train rooms {var_train_rooms} and support rooms {var_support_rooms} "
                         f"overlap")
    if var_args.window is not None:
        preset["hwild"]["window"] = var_args.window

    train_sets_by_room, test_sets_by_room, support_sets_by_room = {}, {}, {}
    for var_room in var_train_rooms:
        train_sets_by_room[var_room] = load_room_wimans(var_room, var_args, "train] ",
                                                        var_model_family)
    for var_room in var_test_rooms:
        test_sets_by_room[var_room] = load_room_wimans(var_room, var_args, "test]  ",
                                                       var_model_family)
    # the support rooms are loaded even when they are not scored on, so the student can be given
    # data from a room the query set never touches
    for var_room in (var_support_rooms or []):
        if var_room in test_sets_by_room:
            continue
        support_sets_by_room[var_room] = load_room_wimans(var_room, var_args, "support]",
                                                          var_model_family)

    #
    # -------------------------------- shared transmitter frame ---------------------------------
    # only the localizer predicts continuous coordinates; the density map and AMAR read locations
    # off their per-room kernels, so their targets are already in the discrete room frame
    var_rect = None
    if var_model_family == "room_localizer":
        # every room's positions are meters from the transmitter (preset["layouts"]), so one
        # rectangle with a small margin covers them all and every model predicts in the same frame
        var_all_xy = np.concatenate([var_y for _, var_y in list(train_sets_by_room.values())
                                     + list(test_sets_by_room.values())
                                     + list(support_sets_by_room.values())])
        var_margin = 0.5
        var_rect = (float(var_all_xy[:, 0].min() - var_margin),
                    float(var_all_xy[:, 0].max() + var_margin),
                    float(var_all_xy[:, 1].min() - var_margin),
                    float(var_all_xy[:, 1].max() + var_margin))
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
    var_save_path = reserve_viz_dir(path=f"few_shot_wimans_to_wimans/{'_'.join(var_train_rooms)}")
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
        case "AMAR_WO_RVQ":
            var_results = run_AMAR_WO_RVQ_few_shot(
                train_sets_by_room, var_pool_sets_by_room,
                var_few_shot_ratio=var_args.few_shot_ratio,
                var_kd_weight=var_args.kd_weight,
                var_kd_temperature=var_args.kd_temperature,
                var_teacher_epochs=var_args.teacher_epochs,
                var_student_epochs=var_args.student_epochs,
                var_init_from_teacher=not var_args.no_init_from_teacher,
                var_compile=not var_args.no_compile,
                var_repeat=var_repeat, var_task="location", var_env=var_train_rooms,
                save_path=var_save_path, var_class_names=sorted(room_layout(var_train_rooms[0])),
                var_support_rooms=var_support_rooms, var_query_rooms=var_test_rooms)
    

    # run few-shot distillation

    var_init_from_teacher = (not var_args.no_init_from_teacher)
    var_result = {
        "protocol": ("train few-shot KD fine-tune on WiMANS (real or synthetic) -> test held-out "
                     "WiMANS"),
        "model": var_model,
        "model_family": var_model_family,
        "task": var_task,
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
                           else preset["nn"]["epochs"]),
        "teacher_lr": (preset["hwild"].get("teacher_lr")
                       if var_model_family == "room_localizer" else preset["nn"]["lr"]),
        "teacher_batch_size": (preset["hwild"].get("teacher_batch_size")
                               if var_model_family == "room_localizer"
                               else preset["nn"]["batch_size"]),
        "student_epochs": (var_args.student_epochs if var_args.student_epochs is not None
                           else preset["nn"]["epochs"]),
        "window": preset["hwild"]["window"],
        "max_samples": var_args.max_samples,
        "features": var_args.features,
        "backbone": var_args.backbone,
        "users": var_users,
        "standardize": var_args.standardize,
        "hp_overrides": var_hp_applied,
        "tx_frame_rect_m": var_rect,
        "per_env": var_results,
    }

    formatted = format_result(var_model, var_task, var_results, var_args.few_shot_ratio,
                              var_args.kd_weight, join_envs(var_train_rooms), var_model_family)

    var_epochs_tag = (var_args.student_epochs if var_args.student_epochs is not None
                      else preset["nn"]["epochs"])
    var_stem = build_run_stem(var_model, var_task, f"train-{join_envs(var_train_rooms)}",
                              f"test-{join_envs(var_test_rooms)}", f"k{var_args.few_shot_ratio}",
                              f"r{var_repeat}", f"e{var_epochs_tag}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        preset["path"].get("save_dir", "output"), "few_shot_multi_rooms", var_stem, var_result,
        formatted)

    print(formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")

    # release the multi-GB per-room arrays before the process exits
    del train_sets_by_room, test_sets_by_room, support_sets_by_room
    gc.collect()


if __name__ == "__main__":
    var_start = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - var_start))