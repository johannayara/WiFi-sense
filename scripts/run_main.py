"""
[file]          run.py
[description]   run WiFi-based models
"""

import os
import random
import sys
import time

from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.preset import preset
from src.models import *
from src.data.activity_transfer import build_task_set_labels
from src.data.csi_preprocess import preprocess_index_split
from src.data.load_data import (
    encode_data_y,
    encode_occupancy_y,
    load_data_x_raw,
    load_data_y,
)
from src.utils import *


def master_splitter(preset, var_task, var_model, var_users, var_env = "empty_room", var_train_samples = 0):

    data_pd_y = load_data_y(preset["path"]["data_y"],
                            var_environment=[var_env],
                            var_wifi_band=preset["data"]["wifi_band"],
                            var_num_users=var_users)
    if len(data_pd_y) == 0:
        raise ValueError(
            f"no annotation rows for environment={var_env!r}, "
            f"wifi_band={preset['data']['wifi_band']}, users={var_users}. "
            f"Check the room name against dataset/annotation.csv and the preset['data'] filters.")
    var_label_list = data_pd_y["label"].to_list()
    #
    # load CSI amplitude raw: the split is an index split, so it is computed before any input
    # preprocessing. per_room_zscore is fitted on the training rows only and then applied to both
    # splits; fitting it on the whole room would put the test rows into the input scale.
    X, var_lengths = load_data_x_raw(preset["path"]["data_x"], var_label_list)


    if var_model in ("density_map", "density_map_dem"):
        y = encode_occupancy_y(data_pd_y, var_env)

    else:
        # AMAR has no scalar count head: --task count trains the original activity set predictor
        # and reports only its count readout, so the label is the activity set target.
        var_label_task = ("activity" if var_model in ("AMAR_WO_RVQ", "AMAR")
                          and var_task == "count" else var_task)
        y = encode_data_y(data_pd_y, var_label_task)

        if var_model in ("AMAR_WO_RVQ", "AMAR") and var_label_task in ("activity", "location"):
            y = build_task_set_labels(y, var_label_task, preset["nn"]["num_obj_queries"])

        elif var_model == "multi_senseX":
            # MultiSenseX location-only: binary presence of a person at each of the 5 locations.
            y = (encode_data_y(data_pd_y, "location").sum(axis=1) > 0).astype(np.float32)

    var_indices = np.arange(len(X))
    var_num_users = data_pd_y["number_of_users"].to_numpy()
    var_idx_train, var_idx_test = train_test_split(var_indices,
                                                   test_size=0.2,
                                                   shuffle=True,
                                                   random_state=103)
    if 0 < var_train_samples < len(var_idx_train):
        # ensure that the frequency of counts stays the same by using the stratify option on number of people.
        var_idx_train, _ = train_test_split(var_idx_train,
                                            train_size=var_train_samples,
                                            shuffle=True,
                                            random_state=103,
                                            stratify=var_num_users[var_idx_train])

    X_train, X_test = X[var_idx_train], X[var_idx_test]
    y_train, y_test = y[var_idx_train], y[var_idx_test]
    # the per-room statistic is fitted on the training rows and applied unchanged to the test rows, so
    # no test row enters the input scale
    X_train, X_test = preprocess_index_split(X, var_lengths, var_idx_train, var_idx_test)

    return X_train, X_test, y_train, y_test

def parse_args():
    """
    [description]
    : parse arguments from input
    """
    var_args = build_parser()
    var_args.add_argument("--env", default="empty_room", type=str, help="room name")
    var_args.add_argument("--train_samples", default=0, type=int,
                          help="Number of training samples to use (0 = all). The test split is "
                               "kept fixed, so different values are directly comparable.")
    return var_args.parse_args()


def format_result(var_model, var_task, result):
    """
    [description]
    : build a formatted string of the results
    """
    lines = []
    lines.append("=" * 80)
    lines.append(f"EXPERIMENT RESULTS - Model: {var_model}, Task: {var_task}")
    lines.append("=" * 80)

    if isinstance(result, dict) and any(
        isinstance(key, str) and key.startswith("layer_") for key in result
    ):
        lines.append("LAYERED MODEL RESULTS:")
        for layer_key in sorted(
            [k for k in result.keys() if isinstance(k, str) and k.startswith("layer_")]
        ):
            layer_results = result[layer_key]
            lines.append(f"\n{layer_key.upper()}:")
            if 'avg_precision' in layer_results:
                lines.append(f"  Avg Precision: {layer_results['avg_precision']:.4f} ± {layer_results['se_precision']:.4f} (SE)")
            if 'avg_recall' in layer_results:
                lines.append(f"  Avg Recall: {layer_results['avg_recall']:.4f} ± {layer_results['se_recall']:.4f} (SE)")
            if 'avg_PPP' in layer_results:
                lines.append(f"  Avg Perfect Prediction %: {layer_results['avg_PPP']:.4f} ± {layer_results['se_PPP']:.4f} (SE)")
            if 'avg_f1_score' in layer_results:
                lines.append(f"  Avg F1 Score: {layer_results['avg_f1_score']:.4f} ± {layer_results['se_f1_score']:.4f} (SE)")
            if 'avg_accuracy' in layer_results:
                lines.append(f"  Avg Accuracy: {layer_results['avg_accuracy']:.4f} ± {layer_results['se_accuracy']:.4f} (SE)")
            if 'avg_total_error' in layer_results:
                lines.append(f"  Avg Total Error: {layer_results['avg_total_error']:.4f} ± {layer_results['se_total_error']:.4f} (SE)")
    else:
        lines.append("SINGLE MODEL RESULTS:")
        if isinstance(result, dict):
            if 'avg_precision' in result:
                lines.append(f"  Avg Precision: {result['avg_precision']:.4f} ± {result['se_precision']:.4f} (SE)")
            if 'avg_recall' in result:
                lines.append(f"  Avg Recall: {result['avg_recall']:.4f} ± {result['se_recall']:.4f} (SE)")
            if 'avg_PPP' in result:
                lines.append(f"  Avg Perfect Prediction %: {result['avg_PPP']:.4f} ± {result['se_PPP']:.4f} (SE)")
            if 'avg_f1_score' in result:
                lines.append(f"  Avg F1 Score: {result['avg_f1_score']:.4f} ± {result['se_f1_score']:.4f} (SE)")
            if 'avg_accuracy' in result and 'avg_mae' not in result:
                lines.append(f"  Avg Accuracy: {result['avg_accuracy']:.4f} ± {result['se_accuracy']:.4f} (SE)")
            if 'avg_total_error' in result:
                lines.append(f"  Avg Total Error: {result['avg_total_error']:.4f} ± {result['se_total_error']:.4f} (SE)")
            elif 'precision' in result:
                lines.append(f"  Precision: {result['precision']:.4f}")
                if 'recall' in result:
                    lines.append(f"  Recall: {result['recall']:.4f}")
                if 'perfect_prediction_percentage' in result:
                    lines.append(f"  Perfect Prediction %: {result['perfect_prediction_percentage']:.4f}")
                if 'f1_score' in result:
                    lines.append(f"  F1 Score: {result['f1_score']:.4f}")
                if 'accuracy' in result:
                    lines.append(f"  Accuracy: {result['accuracy']:.4f}")
                if 'total_error' in result:
                    lines.append(f"  Total Error: {result['total_error']:.4f}")
            if 'avg_mae' in result:
                lines.append("  GROUP-COUNT METRICS:")
                lines.append(f"  Exact-count Accuracy: {result['avg_accuracy']:.4f} ± {result['se_accuracy']:.4f} (SE)")
                if 'avg_balanced_accuracy' in result:
                    lines.append(f"  Balanced-count Accuracy: {result['avg_balanced_accuracy']:.4f} "
                                 f"± {result['se_balanced_accuracy']:.4f} (SE)")
                lines.append(f"  Count MAE: {result['avg_mae']:.4f} ± {result['se_mae']:.4f} (SE)")
                var_occ_acc = result.get('avg_occupancy_accuracy')
                if var_occ_acc is not None and var_occ_acc == var_occ_acc:
                    lines.append(f"  Occupancy Accuracy: {var_occ_acc:.4f} "
                                 f"± {result['se_occupancy_accuracy']:.4f} (SE)")
                    lines.append(f"  Occupancy F1: {result['avg_occupancy_f1']:.4f} "
                                 f"± {result['se_occupancy_f1']:.4f} (SE)")
                if 'avg_mass_accuracy' in result:
                    lines.append(f"  Layout-free Mass Accuracy: {result['avg_mass_accuracy']:.4f} "
                                 f"± {result['se_mass_accuracy']:.4f} (SE)")
                    lines.append(f"  Layout-free Mass MAE: {result['avg_mass_mae']:.4f} "
                                 f"± {result['se_mass_mae']:.4f} (SE)")
                    lines.append(f"  Position Error (m): {result['avg_position_error_m']:.4f} "
                                 f"± {result['se_position_error_m']:.4f} (SE)")
                    lines.append(f"  Position Miss Rate: {result['avg_position_miss_rate']:.4f} "
                                 f"± {result['se_position_miss_rate']:.4f} (SE)")
                    if 'avg_position_false_positive_rate' in result:
                        lines.append(f"  Position False Positive Rate: "
                                     f"{result['avg_position_false_positive_rate']:.4f} "
                                     f"± {result['se_position_false_positive_rate']:.4f} (SE)")
                per_class = result.get('per_class_accuracy', {})
                if per_class:
                    formatted = ", ".join(f"{k}:{v:.3f}" for k, v in per_class.items())
                    lines.append(f"  Per-count Accuracy: {formatted}")
                var_decision = format_decision(result)
                if var_decision:
                    lines.append(f"  Decision: {var_decision}")
            if 'avg_const_position_error_m' in result:
                var_const_count = result.get('avg_const_count')
                var_const_count_text = (f"{var_const_count:.4f}"
                                        if isinstance(var_const_count, (int, float)) else "n/a")
                lines.append("  CONSTANT-POSITION BASELINE:")
                lines.append(f"  Count: {var_const_count_text} | "
                             f"Position Error (m): "
                             f"{result['avg_const_position_error_m']:.4f} "
                             f"± {result.get('se_const_position_error_m', 0.0):.4f} (SE)")
            elif 'const_position_error_m' in result:
                lines.append("  CONSTANT-POSITION BASELINE:")
                lines.append(f"  Count: {result.get('const_count', 'n/a')} | "
                             f"Position Error (m): {result['const_position_error_m']:.4f}")
                if 'const_position_miss_rate' in result:
                    lines.append(f"  Miss Rate: {result['const_position_miss_rate']:.4f} | "
                                 f"False Positive Rate: "
                                 f"{result['const_position_false_positive_rate']:.4f}")
                if 'constant_position_m' in result:
                    lines.append(f"  Mean Position (m): {result['constant_position_m']}")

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
    var_repeat = var_args.repeat
    var_users = [u.strip() for u in var_args.users.split(',')]
    var_env = var_args.env
    if var_args.epochs is not None:
        preset["nn"]["epoch"] = var_args.epochs
    var_hp_applied = apply_hp_overrides(var_args.hp)

    # Ensuring there is no data leakage while doing splits.
    data_train_x, data_test_x, data_train_y, data_test_y = master_splitter(preset, var_task, var_model, var_users, var_env, var_args.train_samples)

    if var_model == "BCE_THAT":
        run_model = run_bce_that
    elif var_model == "DEM_THAT":
        run_model = run_DEM_THAT
    elif var_model in ("AMAR", "AMAR_WO_RVQ"):
        # AMAR_WO_RVQ is the implemented AMAR variant; both names dispatch to it so the activity
        # branch (`--task activity`) keeps working under either model label.
        run_model = run_AMAR_WO_RVQ
    elif var_model in ("resnet1d", "resnet_count"):
        run_model = run_resnet1d
    elif var_model == "density_map":
        run_model = run_density_map
    elif var_model == "density_map_dem":
        run_model = run_density_map_dem
    elif var_model == "dummy_model":
        run_model = run_DUMMY
    else:
        raise Exception("Not valid name for model")

    var_backbone = str(preset["nn"].get("backbone", "default"))
    save_path = reserve_viz_dir(path = f"{var_model}/{var_backbone}/{var_env}")

    #
    # run WiFi-based model
    if var_model == "dummy_model":
        # the constant position needs the class-index -> metres map; pass the shared bank so the
        # single-room baseline and the cross-domain/few-shot dummies report the same quantity
        var_location_positions = (location_position_bank()[0]
                                  if var_task == "location" else None)
        result = run_model(data_train_x, data_train_y,
                           data_test_x, data_test_y, var_repeat, var_task, var_env, save_path,
                           var_location_positions=var_location_positions)
    else:
        result = run_model(data_train_x, data_train_y,
                           data_test_x, data_test_y, var_repeat, var_task, var_env, save_path)

    result["model"] = var_model
    result["task"] = var_task
    result["env"] = var_env
    result["repeat"] = var_repeat
    result["train_samples"] = var_args.train_samples
    result["epochs"] = preset["nn"]["epoch"]
    result["data"] = preset["data"]
    result["nn"] = preset["nn"]
    result["density"] = preset["density"]
    result["hp_overrides"] = var_hp_applied

    # write the JSON and the human-readable report to auto-named files
    formatted = format_result(var_model, var_task, result)
    save_dir = preset["path"].get("save_dir", "output")
    sample_tag = "all" if not var_args.train_samples else str(var_args.train_samples)
    var_stem = build_run_stem(var_model, var_task, f"env-{var_env}", f"n{sample_tag}",
                              f"r{var_repeat}", f"e{preset['nn']['epoch']}", run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(save_dir, "single", var_stem, result, formatted)

    print(f"Results saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")
    print(formatted)


if __name__ == "__main__":

    start_time = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - start_time))
