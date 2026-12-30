"""
[file]          run.py
[description]   run WiFi-based models
"""

import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
from pathlib import Path

from configs.preset import preset
from src.data.activity_transfer import (
    ACTIVITY_VOCABULARIES,
    WIMANS_ACTIVITY_ALIASES,
    activity_classes_for_domains,
    build_task_set_labels,
    load_ntu_activity_sets,
    remap_activity_set_labels,
    wimans_activities,
)
from src.data.csi_preprocess import RoomStatsAccumulator, resolve_preprocess_config
from src.data.hwild import load_hwild_room
from src.data.hwild import room_names as hwild_room_names
from src.data.load_data import (
    accumulate_room_stats,
    encode_data_y,
    encode_occupancy_y,
    load_data_y,
    load_wimans_room_x,
    load_wimans_room_x_raw,
    wimans_room_names,
    wimans_room_source,
)
from src.data.localization_domains import (
    LOCALIZATION_PROFILES,
    configure_localization_profiles,
    localization_profile_rooms,
)
from src.data.localization_frame import (
    TX_FRAME_BOUNDS_M,
    TX_FRAME_SPAN_M,
    shared_tx_frame_bounds_m,
    tx_frame_metadata,
)
from src.data.unified_rooms import (
    WIMANS_BOUNDS,
    encode_room_positions,
    load_unified_room,
    load_wimans_room,
    load_wimans_room_targets,
    normalize_xy_meters,
)
from src.models import *
from src.models.density_map import run_density_map_coords
from src.models.room_density import (
    format_room_density_result,
    run_room_density_cross_domain,
)
from src.models.room_localization import (
    format_localization_result,
    localizer_class,
    run_localization_cross_domain,
)
from src.utils import *

#
# Models the cross-domain runner sends down the single-target (x, y) localizer path instead of the
# classification / density path. "localizer"/"room_localizer" take the --backbone value; "that"/
# "resnet1d" are shorthand that also select their own backbone, matching the few-shot runners' names.
LOCALIZER_MODELS = ("localizer", "room_localizer", "that", "resnet1d")


def _resolve_run_dir(var_run_dir, var_default):
    """
    [description]
    : the checkpoint/figure directory of one run. An explicit --run_dir is used exactly, so a later
      diagnostic can name the checkpoint instead of globbing for it; otherwise the historical
      auto-incrementing visualizations/<var_default>/<leaf> is claimed atomically.
    : return: Path
    """
    if var_run_dir:
        var_path = Path(var_run_dir)
        var_path.mkdir(parents=True, exist_ok=True)
        return var_path
    return reserve_viz_dir(path=var_default)


def _supports_anywhere(var_model):
    """
    [description]
    : whether var_model can consume the anywhere room's continuous multi-user positions. Single-target
      localizers always can; density_map/density_map_dem consume them through the coords head or the
      continuous density/DEM target path.
    """
    if var_model in LOCALIZER_MODELS:
        return True
    return var_model in ("density_map", "density_map_dem")


def _model_room_names(var_model):
    """
    [description]
    : the room keys a run should score on. "anywhere" is kept only for models that can load its
      continuous positions (see _supports_anywhere).
    """
    var_names = wimans_room_names()
    if _supports_anywhere(var_model):
        return var_names
    return [var_name for var_name in var_names if var_name != "anywhere"]


def _dataset_room_names(var_dataset, var_model="AMAR_WO_RVQ"):
    if var_dataset in LOCALIZATION_PROFILES:
        return localization_profile_rooms(var_dataset)
    if var_dataset == "ntu":
        return ["ntu_har"]
    raise ValueError(f"unknown dataset {var_dataset!r}; choose hwild, wimans, or ntu")


class LazyRoomArray:
    """
    [description]
    : lazy array-like view of one room's CSI. The room is read only when the array is actually
      consumed, so the cross-domain runner never holds every room's (N, 3000, 270) float32 array
      (~3.3 MB/frame) resident at once: a training room is materialized once, when its dataset is
      built, and a test room once per repeat, inside the evaluation loop. Exposes .shape, .ndim,
      .dtype, .reshape(...), len() and np.asarray(), so it drops into the code that expects the array
      load_wimans_room_x returns.
    """
    def __init__(self, var_loader, var_shape):
        self._loader = var_loader
        self._shape = tuple(var_shape)

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def dtype(self):
        return np.dtype(np.float32)

    def __len__(self):
        return self._shape[0]

    def __array__(self, dtype=None, copy=None):
        var_x = self._loader()
        return var_x if dtype is None else np.asarray(var_x, dtype=dtype)

    def reshape(self, *var_shape):
        return np.asarray(self).reshape(*var_shape)

    def __getitem__(self, var_index):
        return np.asarray(self)[var_index]


def _room_shape(var_data_x, var_label_list, var_length):
    """
    [description]
    : the shape LazyRoomArray will produce, without reading the whole room: the frame count and the
      window length are known from the annotation, and the trailing shape comes from reading one frame.
    """
    if not var_label_list:
        return (0, var_length)
    # raw: the probe only needs the trailing shape, and a preprocessing pass here would have to see
    # the fitted room statistics, which are not computed yet at this point
    var_probe, _ = load_wimans_room_x_raw(var_data_x, var_label_list[:1], var_length)
    return (len(var_label_list), var_length) + tuple(var_probe.shape[2:])


def _annotation_environment(var_base):
    """
    [description]
    : the environment value stored in the source annotation. The anywhere source keeps its simulated
      environment key "wimans-24" in annotation.csv even though the room key is "anywhere".
    """
    return "wimans-24" if var_base == "anywhere" else var_base


def _load_room(preset, var_task, var_model, var_users, var_env, var_room_stats=None):
    """
    [description]
    : build the lazy CSI source and the labels of one room for the given model. The room key is
      resolved through wimans_room_source, so a bare environment name reads the real WiMANS source and
      a "<name><suffix>" key reads the simulated source with the same base room and its own band; the
      CSI itself is read only when the returned source is consumed.
    : var_room_stats: (mean, std) of the per_room_zscore statistic, fitted by master_splitter on the
      training rooms only and applied here to every room. A test room's own frames never enter it.
    """
    var_base, var_data_x, var_data_y, var_band = wimans_room_source(var_env)
    data_pd_y = load_data_y(var_data_y, var_environment=[_annotation_environment(var_base)],
                            var_wifi_band=var_band, var_num_users=var_users)
    # AMAR --task count runs the original activity set predictor and reports only the count, so
    # its label is the activity set target rather than a scalar count. The dummy's localization
    # baseline is built from per-user location classes so its count averages people, not occupied
    # cells; the model task itself is still localization.
    var_label_task = ("activity" if var_model in ("AMAR_WO_RVQ", "AMAR")
                      and var_task == "count" else var_task)
    if var_model == "dummy_model" and var_task == "localization":
        var_label_task = "location"
    if var_label_task == "activity":
        data_pd_y = data_pd_y.copy()
        for var_col in (f"user_{var_i}_activity" for var_i in range(1, 7)):
            data_pd_y[var_col] = data_pd_y[var_col].replace(WIMANS_ACTIVITY_ALIASES)
    var_label_list = data_pd_y["label"].to_list()
    if not var_label_list:
        raise ValueError(
            f"no frames for room {var_env!r} (base {var_base!r}, band {var_band}, "
            f"occupants {var_users})")
    var_x = LazyRoomArray(lambda: load_wimans_room_x(var_data_x, var_label_list,
                                                     var_room_stats=var_room_stats),
                          _room_shape(var_data_x, var_label_list, preset["data"]["length"]))
    if var_model in ("density_map", "density_map_dem"):
        # Density-map localization/group counting uses per-room occupancy vectors for real WiMANS
        # rooms. Anywhere has no layout: both the coords head and the continuous density/DEM test
        # path use the multi-user (POS, MASK) position sets in the centered shared frame.
        if var_base == "anywhere":
            var_y = encode_room_positions(data_pd_y, var_base)
        else:
            var_y = encode_occupancy_y(data_pd_y, var_base)
    else:
        var_y = encode_data_y(data_pd_y, var_label_task)
        if var_model in ("AMAR_WO_RVQ", "AMAR") and var_label_task in ("activity", "location"):
            var_y = build_task_set_labels(var_y, var_label_task, preset["nn"]["num_obj_queries"])
    return var_x, var_y


def _load_activity_domain(var_dataset, var_rooms, var_activity_classes, var_users,
                          var_standardize, var_max_ntu_files=None):
    if var_dataset == "ntu":
        var_x, var_y, _ = load_ntu_activity_sets(
            var_activity_classes, var_root=preset["ntu_har"]["path"],
            var_splits=preset["ntu_har"]["splits"],
            var_features=preset["ntu_har"]["features"],
            var_max_files=var_max_ntu_files, var_standardize=var_standardize)
        return {"ntu_har": (var_x, var_y)}
    if var_dataset != "wimans":
        raise ValueError(f"activity transfer supports 'wimans' and 'ntu', got {var_dataset!r}")
    if not var_rooms:
        raise ValueError("WiMANS activity loading needs at least one room")
    var_sets = {}
    for var_room in var_rooms:
        var_x, var_y = _load_room(preset, "activity", "AMAR_WO_RVQ", var_users, var_room)
        var_y = remap_activity_set_labels(var_y, wimans_activities(), var_activity_classes)
        var_source_x = var_x
        if var_standardize == "window":
            var_x = LazyRoomArray(
                lambda source=var_source_x: _standardize_windows(
                    np.asarray(source, dtype=np.float32).reshape(
                        len(source), source.shape[1], -1)),
                (len(var_source_x), var_source_x.shape[1],
                 int(np.prod(var_source_x.shape[2:]))))
        var_sets[var_room] = (var_x, var_y)
    return var_sets


def _run_activity_cross_domain(var_args, var_train_dataset, var_test_dataset,
                               var_train_envs, var_test_envs, var_users, var_repeat,
                               var_hp_applied):
    if var_args.model not in ("AMAR_WO_RVQ", "AMAR"):
        raise ValueError("--task activity requires --model AMAR_WO_RVQ or AMAR")
    var_activity_classes = activity_classes_for_domains(
        (var_train_dataset, var_test_dataset), preset["ntu_har"]["path"],
        preset["ntu_har"]["splits"], var_args.activities)
    if var_train_dataset == var_test_dataset == "ntu":
        var_all = _load_activity_domain("ntu", None, var_activity_classes, var_users,
                                        var_args.standardize, var_args.max_ntu_files)
        var_x, var_y = var_all["ntu_har"]
        var_perm = np.random.RandomState(39).permutation(len(var_x))
        var_num_train = max(1, round(0.8 * len(var_x)))
        var_train_idx, var_test_idx = np.sort(var_perm[:var_num_train]), np.sort(var_perm[var_num_train:])
        if not len(var_test_idx):
            raise ValueError("NTU-Fi HAR has too few frames for a disjoint train/test split")
        train_sets_by_env = {"ntu_har_train": (var_x[var_train_idx], var_y[var_train_idx])}
        test_sets_by_env = {"ntu_har_test": (var_x[var_test_idx], var_y[var_test_idx])}
    else:
        if var_train_dataset == var_test_dataset == "wimans":
            var_overlap = set(var_train_envs) & set(var_test_envs)
            if var_overlap:
                raise ValueError(f"training and test rooms overlap: {sorted(var_overlap)}")
        train_sets_by_env = _load_activity_domain(
            var_train_dataset, var_train_envs if var_train_dataset == "wimans" else None,
            var_activity_classes, var_users, var_args.standardize, var_args.max_ntu_files)
        test_sets_by_env = _load_activity_domain(
            var_test_dataset, var_test_envs if var_test_dataset == "wimans" else None,
            var_activity_classes, var_users, var_args.standardize, var_args.max_ntu_files)
    if not train_sets_by_env or not test_sets_by_env:
        raise ValueError("activity transfer requires non-empty training and test datasets")
    var_num_classes = len(var_activity_classes) + 1
    preset["nn"]["num_classes"] = var_num_classes
    var_output_dir = preset["path"].get("save_dir", "output")
    var_save_path = _resolve_run_dir(
        var_args.run_dir,
        f"{viz_path_for_output(var_output_dir, 'cross_domain')}/{var_train_dataset}_to_{var_test_dataset}")
    var_results = run_AMAR_WO_RVQ_cross_domain(
        train_sets_by_env, test_sets_by_env, var_repeat, "activity",
        list(train_sets_by_env), var_save_path, var_class_names=var_activity_classes)
    var_result = {
        "protocol": f"train {var_train_dataset} -> test {var_test_dataset} activity transfer",
        "model": var_args.model,
        "task": "activity",
        "train_dataset": var_train_dataset,
        "test_dataset": var_test_dataset,
        "activities": var_args.activities,
        "activity_classes": var_activity_classes,
        "train_envs": list(train_sets_by_env),
        "test_envs": list(test_sets_by_env),
        "repeat": var_repeat,
        "epochs": preset["nn"]["epoch"],
        "standardize": var_args.standardize,
        "nn": preset["nn"],
        "hp_overrides": var_hp_applied,
        "visualizations_dir": str(var_save_path),
        "per_env": var_results,
    }
    var_formatted = format_result(var_args.model, "activity", var_result)
    var_formatted += f"\n\nVisualizations saved to: {var_save_path}"
    var_stem = build_run_stem(
        var_args.model, "activity", f"train-{var_train_dataset}-{join_envs(list(train_sets_by_env))}",
        f"test-{var_test_dataset}-{join_envs(list(test_sets_by_env))}",
        f"r{var_repeat}", f"e{preset['nn']['epoch']}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        var_output_dir, "cross_domain", var_stem,
        var_result, var_formatted)
    print(var_formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")
    print(f"Visualizations saved to: {var_save_path}")


def location_position_bank():
    """
    [description]
    : {room: {class index: (x, y)}} in meters for the location task, built from
      preset["encoding"]["location"] (which class index each location letter is) and preset["layouts"]
      (where each letter sits in that room). Layout values are in units of 1000 cm, i.e. 10 m, with the
      origin at the transmitter, so multiplying by 10 puts every room in one metres-from-transmitter
      frame: that is the frame the per-room position scatter draws, and it makes the rooms comparable.
    : return: (bank, bounds), bounds = (x_min, x_max, y_min, y_max) in meters of the WiMANS rectangle
    """
    var_letters = {}
    for var_name, var_vector in preset["encoding"]["location"].items():
        var_vector = np.asarray(var_vector)
        if var_vector.sum():
            # "nan" is the all-zero no-location encoding, so every other key has its own index
            var_letters[int(var_vector.argmax())] = var_name
    var_rooms = [var_room for var_room in wimans_room_names() if var_room in preset["layouts"]]
    var_bank = {var_room: {var_index: tuple(float(var_coord) * 10.0
                                            for var_coord in preset["layouts"][var_room][var_letter])
                           for var_index, var_letter in var_letters.items()}
                for var_room in var_rooms}
    return var_bank, WIMANS_BOUNDS


def master_splitter(preset, var_task, var_model, var_users, var_train_envs,
                    var_test_envs=None):
    """
    [description]
    : build explicit per-room training and test sets; unspecified test rooms default to all rooms
      outside the training set.
    : The room list is wimans_room_names(), so with --hp data.synth_wimans.enabled=true the simulated
      rooms ("<name><suffix>") are test rooms unless they are named in var_train_envs. Each room's X is
      a LazyRoomArray, read only when the model consumes it.
    : return: train_sets_by_env, test_sets_by_env (dict {env_name: (X, y)})
    """
    var_all_envs = _model_room_names(var_model)
    for var_env in var_train_envs:
        if var_env not in var_all_envs:
            raise ValueError(f"training room {var_env!r} is not one of {var_all_envs}")
    var_test_envs = (list(var_test_envs) if var_test_envs is not None
                     else [var_env for var_env in var_all_envs if var_env not in var_train_envs])
    for var_env in var_test_envs:
        if var_env not in var_all_envs:
            raise ValueError(f"test room {var_env!r} is not one of {var_all_envs}")
    var_overlap = set(var_train_envs) & set(var_test_envs)
    if var_overlap:
        raise ValueError(f"training and test rooms overlap: {sorted(var_overlap)}")
    if not var_train_envs or not var_test_envs:
        raise ValueError("cross-domain location runs require non-empty train and test room sets")
    # per_room_zscore is fitted on the TRAINING rooms only, pooled, then applied to every room.
    # Pooling the training rooms is what keeps a held-out room's own frames out of the statistic: the
    # op then removes the training domain's gain/offset, and the test room's own offset stays in the
    # input. That is the honest cross-room setting -- a new room's gain is not known in advance -- and
    # fitting it per test room would put that room's frames into its own input preprocessing.
    var_room_stats = None
    if resolve_preprocess_config()["per_room_zscore"]:
        var_stats_acc = RoomStatsAccumulator()
        for var_env in var_train_envs:
            var_base, var_data_x, var_data_y, var_band = wimans_room_source(var_env)
            var_pd = load_data_y(var_data_y, var_environment=[_annotation_environment(var_base)],
                                 var_wifi_band=var_band, var_num_users=var_users)
            var_stats_acc.merge(accumulate_room_stats(var_data_x, var_pd["label"].to_list(),
                                                      preset["data"]["length"]))
            print(f"per_room_zscore: {len(var_pd)} training frames accumulated from {var_env!r}")
        var_room_stats = var_stats_acc.finish()
        print(f"per_room_zscore: fitted on {', '.join(var_train_envs)} only, applied to every room "
              f"(the held-out rooms' own frames never enter the statistic)")
    train_sets_by_env = {var_env: _load_room(preset, var_task, var_model, var_users, var_env,
                                             var_room_stats=var_room_stats)
                         for var_env in var_train_envs}
    test_sets_by_env = {var_env: _load_room(preset, var_task, var_model, var_users, var_env,
                                            var_room_stats=var_room_stats)
                        for var_env in var_test_envs}
    return train_sets_by_env, test_sets_by_env


def _standardize_windows(var_x):
    """
    [description]
    : z-score every CSI window over its time x subcarrier entries, removing the per-device gain/AGC
      level so only the window's frequency-selective shape is left. Identical to the transform the
      few-shot runner applies, so the two protocols see the same input.
    """
    var_mu = var_x.mean(axis=(1, 2), keepdims=True)
    var_sd = var_x.std(axis=(1, 2), keepdims=True) + 1e-6
    return ((var_x - var_mu) / var_sd).astype(np.float32)


def _load_localizer_room(var_env, var_features, var_room_stats=None, var_users=None,
                         var_hwild_users=None):
    """
    [description]
    : one H-WILD or WiMANS room as single-target (X, XY) samples for the localizer, in meters from the
      transmitter. WiMANS keeps only single-occupant frames; H-WILD windows are already single-person.
    : var_room_stats: (mean, std) of the per_room_zscore statistic, fitted by load_localizer_rooms on
      the TRAINING rooms only. A held-out room's own frames never enter it.
    """
    if var_env in hwild_room_names():
        var_x, var_y, _ = load_hwild_room(
            var_env, var_window=preset["hwild"]["window"], var_users=var_hwild_users,
            var_frame="tx")
    else:
        var_x, var_y = load_wimans_room_targets(var_env, var_length=preset["hwild"]["window"],
                                                var_users=var_users,
                                                var_antennas=var_features,
                                                var_room_stats=var_room_stats)
    if len(var_x) == 0:
        raise ValueError(f"no localizer frames for room {var_env!r}")
    print(f"  {var_env:12s} X {var_x.shape} XY {var_y.shape} "
          f"({len(np.unique(var_y.round(3), axis=0))} distinct positions)")
    return var_x, var_y


def load_localizer_rooms(var_train_envs, var_test_envs, var_features, var_standardize,
                         var_users=None, var_hwild_users=None):
    """
    [description]
    : load the train/test rooms for the localizer and normalise them into one shared,
      transmitter-anchored frame. This mirrors scripts/run_few_shot_multi_rooms.py (load ->
      per-window z-score -> one rectangle over every loaded position), so a normal cross-domain run on
      the same rooms and backbone is directly comparable to that runner's few-shot teacher/student.
    : return: (train_sets, test_sets, var_rect, var_spans, var_bounds)
    """
    var_all_envs = wimans_room_names() + hwild_room_names()
    for var_env in list(var_train_envs) + list(var_test_envs):
        if var_env not in var_all_envs:
            raise ValueError(f"room {var_env!r} is not one of {var_all_envs}")
    # per_room_zscore is a WiMANS-only transform; applying it to one side of a mixed-dataset run
    # would put the two domains on incompatible input scales.
    var_room_stats = None
    if resolve_preprocess_config()["per_room_zscore"] and any(
            var_env in hwild_room_names()
            for var_env in list(var_train_envs) + list(var_test_envs)):
        raise ValueError("per_room_zscore only supports WiMANS localization and cannot be used with "
                         "H-WILD rooms; disable it for this run")
    if resolve_preprocess_config()["per_room_zscore"]:
        var_stats_acc = RoomStatsAccumulator()
        for var_env in var_train_envs:
            var_base, var_data_x, var_data_y, var_band = wimans_room_source(var_env)
            var_pd = load_data_y(var_data_y, var_environment=[_annotation_environment(var_base)],
                                 var_wifi_band=var_band,
                                 var_num_users=(var_users if var_users is not None
                                                else preset["data"]["num_users"]))
            var_stats_acc.merge(accumulate_room_stats(var_data_x, var_pd["label"].to_list(),
                                                      preset["data"]["length"]))
            print(f"per_room_zscore: {len(var_pd)} training frames accumulated from {var_env!r}")
        var_room_stats = var_stats_acc.finish()
        print(f"per_room_zscore: fitted on {', '.join(var_train_envs)} only, applied to every room")
    train_sets = {var_env: _load_localizer_room(var_env, var_features, var_room_stats,
                                                var_users, var_hwild_users)
                  for var_env in var_train_envs}
    test_sets = {var_env: _load_localizer_room(var_env, var_features, var_room_stats,
                                               var_users, var_hwild_users)
                 for var_env in var_test_envs}
    # Fixed dataset geometry prevents held-out target labels from setting the model's output scale.
    var_rect = shared_tx_frame_bounds_m()
    if var_standardize == "window":
        for var_sets in (train_sets, test_sets):
            for var_room, (var_x, var_y) in var_sets.items():
                var_sets[var_room] = (_standardize_windows(var_x), var_y)
        print("CSI: per-window z-score (gain/AGC removed)")
    else:
        print("CSI: raw amplitude")
    for var_sets in (train_sets, test_sets):
        for var_room, (var_x, var_y) in var_sets.items():
            var_sets[var_room] = (var_x, normalize_xy_meters(var_y, var_rect))
    # every room is normalised by the one rectangle, so its span (what the harness converts an error
    # back to meters with) is the rectangle's span
    var_span = (var_rect[1] - var_rect[0], var_rect[3] - var_rect[2])
    var_all_rooms = list(train_sets) + list(test_sets)
    var_spans = {var_room: var_span for var_room in var_all_rooms}
    var_bounds = {var_room: var_rect for var_room in var_all_rooms}
    return train_sets, test_sets, var_rect, var_spans, var_bounds


def run_localizer(var_task, var_model, var_backbone, var_repeat, var_train_envs, var_features,
                  var_standardize, var_epochs, var_test_envs=None, var_users=None,
                  var_hwild_users=None, var_train_profile=None, var_test_profile=None,
                  var_run_dir=None):
    """
    [description]
    : the localizer cross-domain protocol: train the single-target (x, y) regressor on the selected
      source rooms and score it on the target rooms. This is the non-few-shot counterpart of
      scripts/run_few_shot_multi_rooms.py:
      same rooms, same --backbone, same loading and shared frame, but trained on the full training
      rooms instead of a few-shot support fraction, so the two runs can be compared directly.
    """
    if var_epochs is not None:
        preset["hwild"]["epoch"] = var_epochs
    var_all_envs = wimans_room_names() + hwild_room_names()
    var_test_envs = (list(var_test_envs) if var_test_envs is not None
                     else [var_env for var_env in var_all_envs if var_env not in var_train_envs])
    if not var_train_envs or not var_test_envs:
        raise ValueError("localization requires non-empty, disjoint training and test room sets")
    if set(var_train_envs) & set(var_test_envs):
        raise ValueError(f"training and test rooms overlap: "
                         f"{sorted(set(var_train_envs) & set(var_test_envs))}")
    if any(var_env in hwild_room_names() for var_env in var_train_envs + var_test_envs) and (var_features != "avg"):
            print("H-WILD uses 90 features; averaging WiMANS antennas for a compatible input.")
            var_features = "avg"
    train_sets, test_sets, var_rect, var_spans, var_bounds = load_localizer_rooms(
        var_train_envs, var_test_envs, var_features, var_standardize,
        var_users, var_hwild_users)
    print(f"\nShared transmitter-anchored frame rectangle (m): "
          f"x [{var_rect[0]:.2f}, {var_rect[1]:.2f}], y [{var_rect[2]:.2f}, {var_rect[3]:.2f}]  "
          f"(span {var_rect[1] - var_rect[0]:.2f} x {var_rect[3] - var_rect[2]:.2f} m)")
    var_output_dir = preset["path"].get("save_dir", "output")
    var_save_path = _resolve_run_dir(
        var_run_dir,
        f"{viz_path_for_output(var_output_dir, 'cross_domain')}/{join_envs(var_train_envs)}")
    var_results = run_localization_cross_domain(
        train_sets, test_sets, var_repeat=var_repeat, save_path=str(var_save_path),
        var_spans=var_spans, var_bounds=var_bounds, var_model_factory=localizer_class(var_backbone))
    var_result = {
        "protocol": ("train the localizer on the selected source rooms -> test the target rooms "
                     "in a shared transmitter-anchored frame"),
        "model": var_model,
        "backbone": var_backbone,
        "task": var_task,
        "train_dataset": ("hwild" if all(var_env in hwild_room_names() for var_env in var_train_envs)
                          else "wimans"),
        "test_dataset": ("hwild" if all(var_env in hwild_room_names() for var_env in var_test_envs)
                         else "wimans"),
        "train_profile": var_train_profile,
        "test_profile": var_test_profile,
        "train_envs": var_train_envs,
        "test_envs": var_test_envs,
        "repeat": var_repeat,
        "epochs": preset["hwild"]["epoch"],
        "window": preset["hwild"]["window"],
        "features": var_features,
        "standardize": var_standardize,
        "tx_frame_rect_m": var_rect,
        "coordinate_frame": tx_frame_metadata(),
        "visualizations_dir": str(var_save_path),
        "per_env": var_results,
    }
    var_formatted = format_localization_result(var_train_envs, var_test_envs, var_results)
    var_formatted += f"\n\nVisualizations saved to: {var_save_path}"
    var_stem = build_run_stem(f"room_localizer-{var_backbone}", "localization",
                              f"train-{join_envs(var_train_envs)}",
                              f"test-{join_envs(var_test_envs)}",
                              f"r{var_repeat}", f"e{preset['hwild']['epoch']}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        var_output_dir, "cross_domain", var_stem, var_result, var_formatted)
    print(var_formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")
    print(f"Visualizations saved to: {var_save_path}")





def parse_args():
    """
    [description]
    : command line arguments for cross-domain localization and activity runs
    """
    var_args = build_parser()
    var_args.add_argument("--env", default="empty_room", type=str, help="training room name")
    var_args.add_argument("--train_envs", default=None, type=str,
                          help="Comma-separated training rooms. Overrides --env. Pass two rooms for "
                               "leave-one-room-out: train on those two and test on the remaining one. "
                               "Every room not listed becomes a test room.")
    var_args.add_argument("--test_envs", default=None, type=str,
                          help="comma-separated target rooms; defaults to all target-dataset rooms "
                               "not used for training")
    var_args.add_argument("--run_dir", default=None, type=str,
                          help="explicit directory for this run's checkpoints and figures. Default: "
                               "visualizations/<path.save_dir relative to output>/cross_domain/"
                               "<train_envs>/<next index>, mirroring the output folder. Use this when "
                               "a later step needs a fixed checkpoint path, e.g. "
                               "--run_dir visualizations/density_checkpoints/meeting_room_classroom")
    var_args.add_argument("--train_dataset", default="wimans",
                          choices=("hwild", "wimans", "wimans_synth", "anywhere", "mix", "ntu"),
                          help="source domain profile for localization; activity accepts wimans or ntu")
    var_args.add_argument("--test_dataset", default=None,
                          choices=("hwild", "wimans", "wimans_synth", "anywhere", "mix", "ntu"),
                          help="target domain profile for localization; defaults to source")
    var_args.add_argument("--max_ntu_files", default=None, type=int,
                          help="cap NTU-Fi HAR files per class for smoke tests")
    var_args.add_argument("--activities", default="shared", choices=ACTIVITY_VOCABULARIES,
                          help="activity class space: 'shared' (default) uses common classes for "
                               "mixed datasets; 'walk_nothing' adds WiMANS idle; 'union' includes "
                               "all classes, including classes present in only one domain (target-only "
                               "classes have no source examples)")
    var_args.add_argument("--hwild_users", default=None, type=str,
                          help="comma-separated H-WILD volunteer ids for localization")
    var_args.add_argument("--backbone", default="that", choices=("that", "resnet1d"),
                          help="localizer backbone when --model is 'localizer'/'room_localizer' (it "
                               "is ignored by the classification / density models). 'that' is "
                               "RoomLocalizer over the WiMANS THAT backbone, 'resnet1d' is "
                               "ResNet1DLocalizer over the CSI window (src/models/resnet1d.py). "
                               "--model that / --model resnet1d are shorthand that also set this.")
    var_args.add_argument("--features", default="full", choices=("avg", "full"),
                          help="localizer CSI layout: 'full' (default) keeps the 3 x 3 x 30 = 270 grid "
                               "the few-shot runs use; 'avg' averages one antenna axis to 90")
    var_args.add_argument("--standardize", default="window", choices=("none", "window"),
                          help="localizer input scaling: 'window' (default) z-scores each CSI window, "
                               "removing the per-capture gain/AGC scale the simulated source shares "
                               "with the few-shot runs; 'none' feeds raw amplitude")
    return var_args.parse_args()


def format_result(var_model, var_task, result):
    """
    Build a formatted string of the results.
    """
    # (avg_key, se_key, label) in display order
    metric_specs = [
        ("avg_accuracy",    "se_accuracy",    "Avg Accuracy"),
        ("avg_precision",   "se_precision",   "Avg Precision"),
        ("avg_recall",      "se_recall",      "Avg Recall"),
        ("avg_f1_score",    "se_f1_score",    "Avg F1 Score"),
        ("avg_PPP",         "se_PPP",         "Avg Perfect Prediction %"),
        ("avg_total_error", "se_total_error", "Avg Total Error"),
        ("avg_position_error_m", "se_position_error_m", "Position Error (m)"),
        ("avg_ospa_m", "se_ospa_m", "OSPA (m)"),
    ]

    lines = ["=" * 80]

    def _const_baseline_line(var_env_results):
        # shared by the density head (inside the mass block) and the coords head (which reports a
        # position error without the mass metrics), so both print one identical line
        return (f"  Constant-position Baseline (m): "
                f"{var_env_results['avg_const_position_error_m']:.4f} "
                f"± {var_env_results.get('se_const_position_error_m', 0.0):.4f} (SE) "
                f"[mean training-room position; beat it to show a transferable mapping]")
    lines.append(f"EXPERIMENT RESULTS - Model: {var_model}, Task: {var_task}")
    lines.append("=" * 80)

    per_env = result.get("per_env") if isinstance(result, dict) else None

    if isinstance(per_env, dict) and per_env:
        lines.append("PER_ENV_RESULTS:")
        for env_key, env_results in per_env.items():
            lines.append(f"\n{env_key}:")
            if 'avg_mae' in env_results:
                # density-map group-count metrics
                lines.append("  GROUP-COUNT METRICS:")
                lines.append(f"  Exact-count Accuracy: {env_results['avg_accuracy']:.4f} ± {env_results['se_accuracy']:.4f} (SE)")
                if 'avg_balanced_accuracy' in env_results:
                    lines.append(f"  Balanced-count Accuracy: {env_results['avg_balanced_accuracy']:.4f} "
                                 f"± {env_results['se_balanced_accuracy']:.4f} (SE)")
                lines.append(f"  Count MAE: {env_results['avg_mae']:.4f} ± {env_results['se_mae']:.4f} (SE)")
                if 'avg_occupancy_accuracy' in env_results:
                    lines.append(f"  Occupancy Accuracy: {env_results['avg_occupancy_accuracy']:.4f} ± {env_results['se_occupancy_accuracy']:.4f} (SE)")
                if 'avg_occupancy_f1' in env_results:
                    lines.append(f"  Occupancy F1: {env_results['avg_occupancy_f1']:.4f} ± {env_results['se_occupancy_f1']:.4f} (SE)")
                if 'avg_mass_accuracy' in env_results:
                    lines.append(f"  Layout-free Mass Accuracy: {env_results['avg_mass_accuracy']:.4f} "
                                 f"± {env_results['se_mass_accuracy']:.4f} (SE)")
                    lines.append(f"  Layout-free Mass MAE: {env_results['avg_mass_mae']:.4f} "
                                 f"± {env_results['se_mass_mae']:.4f} (SE)")
                    if 'avg_position_ospa_m' in env_results:
                        lines.append(f"  Position OSPA (m): {env_results['avg_position_ospa_m']:.4f} "
                                     f"± {env_results.get('se_position_ospa_m', 0.0):.4f} (SE)")
                    lines.append(f"  Position Error (m): {env_results['avg_position_error_m']:.4f} "
                                 f"± {env_results['se_position_error_m']:.4f} (SE)")
                    if 'avg_const_position_error_m' in env_results:
                        lines.append(_const_baseline_line(env_results))
                    lines.append(f"  Position Miss Rate: {env_results['avg_position_miss_rate']:.4f} "
                                 f"± {env_results['se_position_miss_rate']:.4f} (SE)")
                    if 'avg_position_false_positive_rate' in env_results:
                        lines.append(f"  Position False Positive Rate: "
                                     f"{env_results['avg_position_false_positive_rate']:.4f} "
                                     f"± {env_results['se_position_false_positive_rate']:.4f} (SE)")
                elif 'avg_position_error_m' in env_results:
                    # coords head: a position error with no density mass metrics
                    if 'avg_position_ospa_m' in env_results:
                        lines.append(f"  Position OSPA (m): {env_results['avg_position_ospa_m']:.4f} "
                                     f"± {env_results.get('se_position_ospa_m', 0.0):.4f} (SE)")
                    lines.append(f"  Position Error (m): {env_results['avg_position_error_m']:.4f} "
                                 f"± {env_results['se_position_error_m']:.4f} (SE)")
                    if 'avg_const_position_error_m' in env_results:
                        lines.append(_const_baseline_line(env_results))
                per_class = env_results.get('per_class_accuracy', {})
                if per_class:
                    lines.append("  Per-count Accuracy: "
                                 + ", ".join(f"{k}:{v:.3f}" for k, v in per_class.items()))
                var_decision = format_decision(env_results)
                if var_decision:
                    lines.append(f"  Decision: {var_decision}")
            else:
                for avg_key, se_key, label in metric_specs:
                    if avg_key in env_results:
                        se = env_results.get(se_key, float("nan"))
                        lines.append(f"  {label}: {env_results[avg_key]:.4f} ± {se:.4f} (SE)")
                if 'avg_position_error_m' in env_results:
                    if 'avg_const_position_error_m' in env_results:
                        lines.append(_const_baseline_line(env_results))
                    if 'avg_position_miss_rate' in env_results:
                        lines.append(f"  Position Miss Rate: {env_results['avg_position_miss_rate']:.4f} "
                                     f"± {env_results.get('se_position_miss_rate', 0.0):.4f} (SE)")
                    if 'avg_position_false_positive_rate' in env_results:
                        lines.append(f"  Position False Positive Rate: "
                                     f"{env_results['avg_position_false_positive_rate']:.4f} "
                                     f"± {env_results.get('se_position_false_positive_rate', 0.0):.4f} (SE)")
                if 'const_position_error_m' in env_results:
                    lines.append("  CONSTANT-POSITION BASELINE:")
                    lines.append(f"  Count: {env_results.get('const_count', 'n/a')} | "
                                 f"Position Error (m): {env_results['const_position_error_m']:.4f}")
                    if 'const_position_miss_rate' in env_results:
                        lines.append(f"  Miss Rate: {env_results['const_position_miss_rate']:.4f} | "
                                     f"False Positive Rate: "
                                     f"{env_results['const_position_false_positive_rate']:.4f}")
                    if 'constant_position_m' in env_results:
                        lines.append(f"  Mean Position (m): {env_results['constant_position_m']}")
    elif isinstance(result, dict):
        lines.append("SINGLE MODEL RESULTS:")
        has_aggregated = any(avg_key in result for avg_key, _, _ in metric_specs)
        if has_aggregated:
            for avg_key, se_key, label in metric_specs:
                if avg_key in result:
                    se = result.get(se_key, float("nan"))
                    lines.append(f"  {label}: {result[avg_key]:.4f} ± {se:.4f} (SE)")
        elif "precision" in result:
            # Raw single-run results (no averaging across repeats)
            single_specs = [
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("perfect_prediction_percentage", "Perfect Prediction %"),
                ("f1_score", "F1 Score"),
                ("accuracy", "Accuracy"),
                ("total_error", "Total Error"),
            ]
            for key, label in single_specs:
                if key in result:
                    lines.append(f"  {label}: {result[key]:.4f}")

    return "\n".join(lines)

def run():
    """
    [description]
    : run WiFi-based models
    """
    SEED = 103 # Ensuring the results are reproducible
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    #
    # parse arguments from input
    var_args = parse_args()
    var_task = var_args.task
    var_model = var_args.model
    var_train_dataset = var_args.train_dataset
    var_test_dataset = var_args.test_dataset or var_train_dataset
    var_repeat = var_args.repeat
    var_users = ([u.strip() for u in var_args.users.split(',')]
                 if var_args.users else preset["data"]["num_users"])
    var_hwild_users = ([u.strip() for u in var_args.hwild_users.split(',')]
                       if var_args.hwild_users else None)
    var_env = var_args.env
    var_train_envs = ([e.strip() for e in var_args.train_envs.split(',')]
                      if var_args.train_envs else [var_env])
    if var_args.epochs is not None:
        preset["nn"]["epoch"] = var_args.epochs
    var_hp_applied = apply_hp_overrides(var_args.hp)
    if var_model not in LOCALIZER_MODELS:
        if var_model in ("density_map", "density_map_dem"):
            if var_task not in ("localization", "count"):
                raise ValueError(f"--model {var_model!r} supports --task localization or count; "
                                 f"got {var_task!r} (location is the discrete a-e class task)")
        elif var_model == "resnet_count":
            if var_task != "count":
                raise ValueError(f"--model resnet_count supports --task count only; got {var_task!r}")
        elif var_model in ("AMAR", "AMAR_WO_RVQ"):
            if var_task not in ("activity", "location", "count"):
                raise ValueError(f"--model {var_model!r} supports --task activity, location (a-e "
                                 f"classes), or count; got {var_task!r}")
        elif var_model == "dummy_model" and var_task not in ("localization", "count"):
                raise ValueError(f"--model dummy_model supports --task localization or count; "
                                 f"got {var_task!r}")
    # The localizer is a single-target (x, y) regressor with its own loading and metric pipeline, so
    # it takes a separate branch here; --model that / --model resnet1d select the backbone inline,
    # otherwise --backbone does.
    if var_model in LOCALIZER_MODELS:
        if var_task != "localization":
            raise ValueError(f"--model {var_model!r} supports --task localization only")
        var_localization_domains = LOCALIZATION_PROFILES
        if (var_train_dataset not in var_localization_domains
                or var_test_dataset not in var_localization_domains):
            raise ValueError("localization supports hwild, wimans, wimans_synth, anywhere, or mix "
                             "for --train_dataset/--test_dataset")
        configure_localization_profiles((var_train_dataset, var_test_dataset))
        var_train_room_names = _dataset_room_names(var_train_dataset, var_model)
        var_test_room_names = _dataset_room_names(var_test_dataset, var_model)
        if var_args.train_envs:
            var_train_envs = [e.strip() for e in var_args.train_envs.split(',')]
        elif var_train_dataset == "hwild" and var_env == "empty_room":
            var_train_envs = var_train_room_names[:-1]
        else:
            var_train_envs = [var_env]
        var_invalid_train = sorted(set(var_train_envs) - set(var_train_room_names))
        if var_invalid_train:
            raise ValueError(f"training rooms {var_invalid_train} are not in "
                             f"--train_dataset {var_train_dataset!r}")
        var_test_envs = ([e.strip() for e in var_args.test_envs.split(',')]
                         if var_args.test_envs else
                         [e for e in var_test_room_names
                          if var_train_dataset != var_test_dataset or e not in var_train_envs])
        var_invalid_test = sorted(set(var_test_envs) - set(var_test_room_names))
        if var_invalid_test:
            raise ValueError(f"test rooms {var_invalid_test} are not in "
                             f"--test_dataset {var_test_dataset!r}")
        var_backbone = var_model if var_model in ("that", "resnet1d") else var_args.backbone
        run_localizer(var_task, var_model, var_backbone, var_repeat, var_train_envs,
                      var_args.features, var_args.standardize, var_args.epochs, var_test_envs,
                      var_users, var_hwild_users, var_train_dataset, var_test_dataset,
                      var_args.run_dir)
        return
    if var_task == "activity":
        if var_train_dataset not in ("wimans", "ntu") or var_test_dataset not in ("wimans", "ntu"):
            raise ValueError("activity supports --train_dataset/--test_dataset wimans or ntu")
        var_train_envs = ([e.strip() for e in var_args.train_envs.split(',')]
                          if var_args.train_envs else
                          (["ntu_har"] if var_train_dataset == "ntu" else [var_env]))
        var_wimans_names = _dataset_room_names("wimans", var_model)
        var_test_envs = ([e.strip() for e in var_args.test_envs.split(',')]
                         if var_args.test_envs else
                         (["ntu_har"] if var_test_dataset == "ntu" else
                          [e for e in var_wimans_names
                           if var_train_dataset != "wimans" or e not in var_train_envs]))
        if var_train_dataset == var_test_dataset == "wimans":
            var_invalid_train = sorted(set(var_train_envs) - set(var_wimans_names))
            var_invalid_test = sorted(set(var_test_envs) - set(var_wimans_names))
            if var_invalid_train or var_invalid_test:
                raise ValueError(f"unknown WiMANS rooms: train={var_invalid_train}, "
                                 f"test={var_invalid_test}")
        _run_activity_cross_domain(var_args, var_train_dataset, var_test_dataset,
                                   var_train_envs, var_test_envs, var_users, var_repeat,
                                   var_hp_applied)
        return
    var_explicit_test_envs = (
        [e.strip() for e in var_args.test_envs.split(',')] if var_args.test_envs else None)
    var_density_hwild_request = (
        var_model in ("density_map", "density_map_dem")
        and (var_train_dataset in ("hwild", "mix") or var_test_dataset in ("hwild", "mix")
             or any(var_room in hwild_room_names()
                    for var_room in var_train_envs + (var_explicit_test_envs or []))))
    if var_density_hwild_request:
        # H-WILD has continuous UWB positions, not a per-room a-e layout, so its density/coords runs
        # use the unified position-set loader and the centered shared TX frame: continuous density /
        # DEM via room_density, coords via the coordinate-head runner (both accept position sets).
        if var_task != "localization":
            raise ValueError("H-WILD density transfer supports --task localization only")
        var_density_head = preset["density"].get("head", "density")
        if var_model not in ("density_map", "density_map_dem"):
            raise ValueError("H-WILD density transfer supports density_map and density_map_dem only")
        if var_density_head not in ("density", "coords"):
            raise ValueError(f"H-WILD density transfer supports density.head=density or coords; "
                             f"got {var_density_head!r}")
        if var_train_dataset in LOCALIZATION_PROFILES or var_test_dataset in LOCALIZATION_PROFILES:
            configure_localization_profiles((var_train_dataset, var_test_dataset))
        if var_args.train_envs:
            var_train_envs = [e.strip() for e in var_args.train_envs.split(',')]
        elif var_train_dataset == "hwild":
            var_train_envs = hwild_room_names()
        elif var_train_dataset in LOCALIZATION_PROFILES and var_train_dataset != "wimans":
            var_train_envs = localization_profile_rooms(var_train_dataset)
        else:
            var_train_envs = [var_env]
        if var_args.test_envs:
            var_test_envs = var_explicit_test_envs
        elif var_test_dataset in LOCALIZATION_PROFILES:
            var_test_envs = [e for e in localization_profile_rooms(var_test_dataset)
                            if e not in var_train_envs]
        else:
            var_test_envs = [var_env]
        var_density_rooms = list(dict.fromkeys(
            hwild_room_names() + wimans_room_names()
            + localization_profile_rooms(var_train_dataset)
            + localization_profile_rooms(var_test_dataset)))
        for var_room in var_train_envs + var_test_envs:
            if var_room not in var_density_rooms:
                raise ValueError(f"density room {var_room!r} is not one of {var_density_rooms}")
        if set(var_train_envs) & set(var_test_envs):
            raise ValueError(f"training and test rooms overlap: "
                             f"{sorted(set(var_train_envs) & set(var_test_envs))}")
        if not var_train_envs or not var_test_envs:
            raise ValueError("density transfer requires non-empty train and test room sets")
        var_train_sets, var_test_sets = {}, {}
        for var_tag, var_rooms, var_sets in (("[train]", var_train_envs, var_train_sets),
                                             ("[test] ", var_test_envs, var_test_sets)):
            for var_room in var_rooms:
                if var_room in hwild_room_names():
                    var_x, var_pos, var_mask = load_unified_room(
                        var_room, var_length=preset["hwild"]["window"],
                        var_users=var_hwild_users)
                else:
                    var_x, var_pos, var_mask = load_wimans_room(
                        var_room, var_length=preset["hwild"]["window"],
                        var_users=var_users, var_antennas="avg")
                if var_args.standardize == "window":
                    var_x = _standardize_windows(var_x)
                var_sets[var_room] = (var_x, var_pos, var_mask)
                var_counts = var_mask.sum(axis=1)
                print(f"{var_tag} {var_room:14s} X {var_x.shape} "
                      f"users/sample min {int(var_counts.min())} max {int(var_counts.max())} "
                      f"mean {var_counts.mean():.2f}")
        var_all_rooms = var_train_envs + var_test_envs
        var_spans = {var_room: TX_FRAME_SPAN_M for var_room in var_all_rooms}
        var_bounds = {var_room: TX_FRAME_BOUNDS_M for var_room in var_all_rooms}
        var_output_dir = preset["path"].get("save_dir", "output")
        var_save_path = _resolve_run_dir(
            var_args.run_dir,
            f"{viz_path_for_output(var_output_dir, 'cross_domain')}/{join_envs(var_train_envs)}")
        if var_density_head == "coords":
            var_coord_train_sets = {
                var_room: (var_x, (var_pos, var_mask))
                for var_room, (var_x, var_pos, var_mask) in var_train_sets.items()}
            var_coord_test_sets = {
                var_room: (var_x, (var_pos, var_mask))
                for var_room, (var_x, var_pos, var_mask) in var_test_sets.items()}
            var_results = run_density_map_coords(
                var_coord_train_sets, var_coord_test_sets, var_repeat=var_repeat,
                save_path=str(var_save_path), var_task=var_task)
            var_loss_mode = "coord"
        else:
            var_loss_mode = "dem" if var_model == "density_map_dem" else "bce"
            var_results = run_room_density_cross_domain(
                var_train_sets, var_test_sets, var_repeat=var_repeat,
                save_path=str(var_save_path), var_spans=var_spans, var_bounds=var_bounds,
                var_loss_mode=var_loss_mode)
        var_result = {
            "protocol": ("multi-user density transfer in the centered shared TX frame "
                         "(H-WILD/unified position sets)"),
            "model": var_model,
            "task": var_task,
            "head": var_density_head,
            "loss_mode": var_loss_mode,
            "coordinate_frame": tx_frame_metadata(),
            "train_dataset": var_train_dataset,
            "test_dataset": var_test_dataset,
            "train_envs": var_train_envs,
            "test_envs": var_test_envs,
            "repeat": var_repeat,
            "epochs": preset["nn"]["epoch"],
            "window": preset["hwild"]["window"],
            "standardize": var_args.standardize,
            "hp_overrides": var_hp_applied,
            "spans": {var_room: list(var_spans[var_room]) for var_room in var_all_rooms},
            "tx_frame_rect_m": list(TX_FRAME_BOUNDS_M),
            "visualizations_dir": str(var_save_path),
            "per_env": var_results,
        }
        var_formatted = (format_result(var_model, var_task, var_result)
                         if var_density_head == "coords"
                         else format_room_density_result(var_train_envs, var_test_envs, var_results))
        var_formatted += f"\n\nVisualizations saved to: {var_save_path}"
        var_stem = build_run_stem(var_model, var_task,
                                  f"train-{join_envs(var_train_envs)}",
                                  f"test-{join_envs(var_test_envs)}",
                                  f"r{var_repeat}", f"e{preset['nn']['epoch']}", run_timestamp())
        var_json_path, var_txt_path = save_run_outputs(
            var_output_dir, "cross_domain", var_stem, var_result, var_formatted)
        print(var_formatted)
        print(f"\nResults saved to: {var_json_path}")
        print(f"Report saved to:  {var_txt_path}")
        print(f"Visualizations saved to: {var_save_path}")
        return
    # The simulated rooms reuse their base room's layout (same physical room), so alias each
    # "<name><suffix>" key to it once the --hp overrides have enabled the source. 
    for var_room in _model_room_names(var_model):
        if var_room not in preset["layouts"]:
            var_base = wimans_room_source(var_room)[0]
            if var_base in preset["layouts"]:
                preset["layouts"][var_room] = preset["layouts"][var_base]

    # Ensuring there is no data leakage while doing splits.
    var_test_envs = ([var_env.strip() for var_env in var_args.test_envs.split(',')]
                     if var_args.test_envs else None)
    train_sets_by_env, test_sets_by_env = master_splitter(
        preset, var_task, var_model, var_users, var_train_envs, var_test_envs)

    # Without --run_dir the leaf is claimed with mkdir() rather than an is_dir() check followed by a
    # create: concurrent runs (the LoR matrix starts several combos per fold at once) would otherwise
    # both see the same leaf free, both pick it, and both write their checkpoints and figures into it.
    # mkdir() is atomic at the OS level, so exactly one run wins a leaf.
    var_output_dir = preset["path"].get("save_dir", "output")
    save_path = _resolve_run_dir(
        var_args.run_dir,
        f'{viz_path_for_output(var_output_dir, "cross_domain")}/{ "_".join(var_train_envs) }')
    #
    # run WiFi-based model
    # The location runs also get the position scatter, which needs the metres-from-transmitter
    # coordinates each location class index stands for (the density heads draw their own spatial
    # figures: a density map and a coordinate heatmap).
    var_location_positions, var_location_bounds = (
        location_position_bank()
        if ((var_model in ("AMAR", "AMAR_WO_RVQ") and var_task == "location")
            or (var_model == "dummy_model" and var_task == "localization"))
        else (None, None))
    if var_model == "density_map":
        all_envs_results = run_density_map_cross_domain(train_sets_by_env, test_sets_by_env,
                                                        var_repeat, var_task, save_path)
    elif var_model == "density_map_dem":
        all_envs_results = run_density_map_dem_cross_domain(train_sets_by_env, test_sets_by_env,
                                                            var_repeat, var_task, save_path)
    elif var_model == "resnet_count":
        all_envs_results = run_resnet_count_cross_domain(train_sets_by_env, test_sets_by_env,
                                                         var_repeat, var_task, save_path)
    elif var_model == "dummy_model":
        all_envs_results = run_dummy_cross_domain(train_sets_by_env, test_sets_by_env,
                                                  var_repeat, var_task, var_train_envs, save_path,
                                                  var_location_positions=var_location_positions,
                                                  var_location_bounds=var_location_bounds)
    else:
        all_envs_results = run_AMAR_WO_RVQ_cross_domain(train_sets_by_env, test_sets_by_env,
                                            var_repeat, var_task, var_train_envs, save_path,
                                            var_location_positions=var_location_positions,
                                            var_location_bounds=var_location_bounds)
    result = {
    "per_env": all_envs_results,
    "model": var_model,
    "task": var_task,
    "coordinate_frame": tx_frame_metadata(),
    "repeat": var_repeat,
    "train_envs": var_train_envs,
    "test_envs": list(test_sets_by_env),
    "epochs": preset["nn"]["epoch"],
    "data": preset["data"],
    "nn": preset["nn"],
    "hp_overrides": var_hp_applied,
    "visualizations_dir": str(save_path),
    # the metres-from-transmitter position of each location class index, per room: the input of the
    # per-room predictions_<room>.png scatter, kept so the figure can be read without guessing where a
    # predicted location index actually is
    "location_positions_m": ({var_room: {str(var_index): list(var_xy)
                                         for var_index, var_xy in var_bank.items()}
                              for var_room, var_bank in var_location_positions.items()}
                             if var_location_positions is not None else None),
    }

    formatted = format_result(var_model, var_task, result)
    formatted += f"\n\nVisualizations saved to: {save_path}"
    var_test_envs = list(test_sets_by_env)
    var_stem = build_run_stem(var_model, var_task,
                              f"train-{join_envs(var_train_envs)}", f"test-{join_envs(var_test_envs)}",
                              f"r{var_repeat}", f"e{preset['nn']['epoch']}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        var_output_dir, "cross_domain", var_stem, result, formatted)

    print(formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")
    print(f"Visualizations saved to: {save_path}")

if __name__ == "__main__":
    start_time = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - start_time))