"""
[file]          run_few_shot.py
[description]   Few-shot knowledge distillation runner for AMAR_WO_RVQ and density_map.

                Trains on a single environment (--env) and tests on every other environment listed
                in preset["data"]["environment"]. The teacher is trained on the full training
                environment; the student is trained on a small fraction (--few_shot_ratio) of that
                same environment while being distilled from the frozen teacher.
"""
#
##

import random
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models import *
from src.data.load_data import (load_data_x, load_data_x_raw, load_data_y, encode_data_y,
                                encode_occupancy_y)
from src.data.csi_preprocess import fit_room_stats, preprocess_csi, resolve_preprocess_config
from src.utils import *
from configs.preset import preset

import time
import json
import gc
from datetime import datetime
from pathlib import Path

#
##
def master_splitter(preset, var_task, var_model, var_users, var_env="empty_room"):
    """
    [description]
    : build the training split (var_env only) and the test splits (every other environment in
      preset["data"]["environment"]).
    [return]
    : data_train_x, data_train_y, test_sets_by_env (dict {env_name: (X, y)})
    """
    data_pd_y = load_data_y(preset["path"]["data_y"],
                            var_environment=[var_env],
                            var_wifi_band=preset["data"]["wifi_band"],
                            var_num_users=var_users)
    var_label_list = data_pd_y["label"].to_list()
    ## load raw and fit the per-room statistic on the TRAINING room only. A test room's own frames
    ## never enter the statistic: that would leak the held-out room into the input scale, and it is
    ## also not available at training time. The training room's statistic is applied to every split.
    data_train_x, var_train_lengths = load_data_x_raw(preset["path"]["data_x"], var_label_list)
    var_room_stats = None
    if resolve_preprocess_config()["per_room_zscore"]:
        var_room_stats = fit_room_stats(data_train_x, var_train_lengths)
        print(f"per_room_zscore: fitted on the training room {var_env!r} "
              f"({len(data_train_x)} frames), applied to every split")
    data_train_x = preprocess_csi(data_train_x, var_train_lengths, var_room_stats=var_room_stats)
    if var_model in ("density_map", "density_map_dem"):
        ## Density-map group counting predicts per-location occupancy, so the label is the room's
        ## occupancy vector rather than a task encoding.
        data_train_y = encode_occupancy_y(data_pd_y, var_env)
    else:
        data_train_y = encode_data_y(data_pd_y, var_task)
        if var_model in ("AMAR_WO_RVQ", "AMAR"):
            data_train_y = reduce_dataset(data_train_y, var_task, preset["nn"]["num_obj_queries"])

    test_sets_by_env = {}
    other_envs = [e for e in preset["data"]["environment"] if e != var_env]
    for e in other_envs:
        data_pd_y = load_data_y(preset["path"]["data_y"],
                                var_environment=[e],
                                var_wifi_band=preset["data"]["wifi_band"],
                                var_num_users=var_users)
        var_label_list = data_pd_y["label"].to_list()
        X_test = load_data_x(preset["path"]["data_x"], var_label_list, var_room_stats=var_room_stats)
        if var_model in ("density_map", "density_map_dem"):
            y_test = encode_occupancy_y(data_pd_y, e)
        else:
            y_test = encode_data_y(data_pd_y, var_task)
            if var_model in ("AMAR_WO_RVQ", "AMAR"):
                y_test = reduce_dataset(y_test, var_task, preset["nn"]["num_obj_queries"])
        test_sets_by_env[e] = (X_test, y_test)
        del X_test, y_test
        gc.collect()

    return data_train_x, data_train_y, test_sets_by_env


def parse_args():
    """
    [description]
    : parse arguments from input
    """
    var_args = build_parser(var_flags=("model", "task", "repeat", "users", "epochs"),
                            var_overrides={"epochs": {"default": 200}})
    var_args.add_argument("--env", default="empty_room", type=str, help="the single training room")
    var_args.add_argument("--few_shot_ratio", default=0.05, type=float,
                          help="fraction of the training environment used to train the student")
    var_args.add_argument("--teacher_epochs", default=None, type=int,
                          help="teacher training epochs (defaults to --epochs)")
    var_args.add_argument("--kd_weight", default=1.0, type=float, help="weight of the distillation loss")
    var_args.add_argument("--kd_temperature", default=1.0, type=float, help="temperature of the soft targets")
    var_args.add_argument("--no_compile", action="store_true", help="disable torch.compile of the feature extractors")
    var_args.add_argument("--train_rooms", default=None, type=str,
                          help="comma-separated teacher rooms (default: H-WILD)")
    var_args.add_argument("--test_rooms", default=None, type=str,
                          help="comma-separated rooms forming the query pool "
                               "(default: WiMANS)")
    var_args.add_argument("--support_rooms", default=None, type=str,
                          help="comma-separated rooms the few-shot support set is drawn from. "
                               "Default: the query pool itself, so the support is spread across "
                               "every --test_rooms room.")
    return var_args.parse_args()


def format_result(var_model, var_task, result, var_few_shot_ratio, var_kd_weight, var_env):
    """
    [description]
    : build a formatted string of the per-environment results
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"EXPERIMENT RESULTS - Model: {var_model}, Task: {var_task}")
    lines.append(f"Train env: {var_env} | Few-shot ratio: {var_few_shot_ratio} | KD weight: {var_kd_weight}")
    lines.append("=" * 80)
    lines.append("PER_ENV_RESULTS:")
    for env_name in sorted(k for k in result.keys()
                           if isinstance(result[k], dict) and "avg_accuracy" in result[k]):
        stats = result[env_name]
        lines.append(f"\n{env_name.upper()}:")
        if "avg_mae" in stats:
            ## density-map group-count metrics
            lines.append(f"  Avg Exact-count Accuracy: {stats['avg_accuracy']:.4f} "
                         f"± {stats['se_accuracy']:.4f} (SE)")
            if "avg_balanced_accuracy" in stats:
                lines.append(f"  Avg Balanced-count Accuracy: {stats['avg_balanced_accuracy']:.4f} "
                             f"± {stats['se_balanced_accuracy']:.4f} (SE)")
            lines.append(f"  Avg Count MAE: {stats['avg_mae']:.4f} ± {stats['se_mae']:.4f} (SE)")
            lines.append(f"  Avg Occupancy Accuracy: {stats['avg_occupancy_accuracy']:.4f} "
                         f"± {stats['se_occupancy_accuracy']:.4f} (SE)")
            lines.append(f"  Avg Occupancy F1: {stats['avg_occupancy_f1']:.4f} "
                         f"± {stats['se_occupancy_f1']:.4f} (SE)")
            if "avg_mass_accuracy" in stats:
                lines.append(f"  Avg Layout-free Mass Accuracy: {stats['avg_mass_accuracy']:.4f} "
                             f"± {stats['se_mass_accuracy']:.4f} (SE)")
                lines.append(f"  Avg Layout-free Mass MAE: {stats['avg_mass_mae']:.4f} "
                             f"± {stats['se_mass_mae']:.4f} (SE)")
                lines.append(f"  Avg Position Error (m): {stats['avg_position_error_m']:.4f} "
                             f"± {stats['se_position_error_m']:.4f} (SE)")
                lines.append(f"  Avg Position Miss Rate: {stats['avg_position_miss_rate']:.4f} "
                             f"± {stats['se_position_miss_rate']:.4f} (SE)")
        else:
            for metric, label in (("precision", "Precision"), ("recall", "Recall"),
                                  ("PPP", "Perfect Prediction %"), ("f1_score", "F1 Score"),
                                  ("accuracy", "Accuracy"), ("total_error", "Total Error")):
                if f"avg_{metric}" in stats:
                    lines.append(f"  Avg {label}: {stats[f'avg_{metric}']:.4f} "
                                 f"± {stats[f'se_{metric}']:.4f} (SE)")
    return "\n".join(lines)


#
##
def run():
    """
    [description]
    : run few-shot knowledge distillation (train on one env, test on the others). Dispatches to
      run_density_map_few_shot for the density_map model and run_AMAR_WO_RVQ_few_shot otherwise.
    """
    SEED = 103  # Ensuring the results are reproducible
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    #
    ## parse arguments from input
    var_args = parse_args()
    #
    var_task = var_args.task
    var_model = var_args.model
    var_repeat = var_args.repeat
    var_users = [u.strip() for u in var_args.users.split(',')]
    var_env = var_args.env
    var_teacher_epochs = var_args.teacher_epochs
    if var_teacher_epochs is None:
        var_teacher_epochs = var_args.epochs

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
    ## the teacher's data and the student's support/query pool must be disjoint
    if set(var_train_rooms) & set(var_test_rooms):
        raise ValueError(f"train rooms {var_train_rooms} and test rooms {var_test_rooms} overlap")
    if var_support_rooms and set(var_train_rooms) & set(var_support_rooms):
        raise ValueError(f"train rooms {var_train_rooms} and support rooms {var_support_rooms} "
                         f"overlap")

    
    
    # Ensuring there is no data leakage while doing splits.
    data_train_x, data_train_y, test_sets_by_env = master_splitter(
        preset, var_task, var_model, var_users, var_env)

    save_path = Path(f'./visualizations/few_shot/{var_env}/{var_task}/1')
    while save_path.is_dir():
        new_name = str((int(save_path.name) + 1))
        save_path = save_path.parent / new_name

    #
    ## run few-shot distillation
    if var_model == "density_map":
        result = run_density_map_few_shot(
            data_train_x, data_train_y,
            test_sets_by_env,
            var_few_shot_ratio=var_args.few_shot_ratio,
            var_kd_weight=var_args.kd_weight,
            var_kd_temperature=var_args.kd_temperature,
            var_teacher_epochs=var_teacher_epochs,
            var_student_epochs=var_args.epochs,
            var_compile=not var_args.no_compile,
            var_repeat=var_repeat, var_task=var_task, var_env=var_env, save_path=save_path)
    elif var_model == "density_map_dem":
        result = run_density_map_dem_few_shot(
            data_train_x, data_train_y,
            test_sets_by_env,
            var_few_shot_ratio=var_args.few_shot_ratio,
            var_kd_weight=var_args.kd_weight,
            var_kd_temperature=var_args.kd_temperature,
            var_teacher_epochs=var_teacher_epochs,
            var_student_epochs=var_args.epochs,
            var_compile=not var_args.no_compile,
            var_repeat=var_repeat, var_task=var_task, var_env=var_env, save_path=save_path)
    else:
        result = run_AMAR_WO_RVQ_few_shot(
            data_train_x, data_train_y,
            test_sets_by_env,
            var_few_shot_ratio=var_args.few_shot_ratio,
            var_kd_weight=var_args.kd_weight,
            var_kd_temperature=var_args.kd_temperature,
            var_teacher_epochs=var_teacher_epochs,
            var_student_epochs=var_args.epochs,
            var_compile=not var_args.no_compile,
            var_repeat=var_repeat, var_task=var_task, var_env=var_env, save_path=save_path)

    #
    ##
    result["model"] = var_model
    result["task"] = var_task
    result["repeat"] = var_repeat
    result["data"] = preset["data"]
    result["nn"] = preset["nn"]
    result["few_shot_ratio"] = var_args.few_shot_ratio
    result["kd_weight"] = var_args.kd_weight
    result["kd_temperature"] = var_args.kd_temperature
    result["train_env"] = var_env
    result["student_epochs"] = var_args.epochs
    result["teacher_epochs"] = var_teacher_epochs

    formatted = format_result(var_model, var_task, result, var_args.few_shot_ratio, var_args.kd_weight, var_env)
    ## write the JSON and the human-readable report to auto-named files, so the per-teacher-room and
    ## repeated runs never collide and never need renaming
    var_stem = build_run_stem(var_model, var_task, f"train-{var_env}",
                              f"test-{join_envs(list(test_sets_by_env))}", f"k{var_args.few_shot_ratio}",
                              f"r{var_repeat}", f"e{var_args.epochs}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        preset["path"].get("save_dir", "output"), "few_shot", var_stem, result, formatted)

    print(formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")

    # Release the multi-GB per-task arrays before the next task
    del data_train_x, data_train_y, test_sets_by_env
    gc.collect()


if __name__ == "__main__":

    start_time = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - start_time))
