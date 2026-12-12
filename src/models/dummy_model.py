"""
[file]          dummy_model.py
[description]   The "most average output" baseline, as an explicit constant emitter.

                The DUMMY module holds one per-location count vector and returns it for every frame;
                it is never trained. The constant is the mean of the summed training targets (the
                training rooms' prior) and, in a few-shot protocol, the mean of the support slice
                drawn from the caller's support rooms. That is exactly the number the other runners
                print as the constant baseline, so the dummy cannot drift from it -- unlike a trained
                linear map, whose least-squares solution is the mean only when the CSI carries no
                linear signal.

                Three runners, matching the density-map dispatch:
                    run_DUMMY                -- single-room (scripts/run_main.py)
                    run_dummy_cross_domain   -- training rooms -> held-out rooms
                    run_dummy_few_shot       -- support rooms -> held-out query frames, plus the
                                                training-rooms constant
"""
import os
import time

import numpy as np
import torch
from torch import nn

import wandb
from src.data.activity_transfer import split_target_pool
from src.models.checkpoints import save_dummy_checkpoint
from src.utils import *


class DUMMY(nn.Module):
    """
    [description]
    : a constant predictor: it holds the mean of the labels it was built from and returns it for
      every frame, whatever the label width is (a per-location count vector, a position, ...). Its
      only state is that vector, and forward ignores the input. Kept as an nn.Module so checkpoints,
      live inference and the diagnostics treat it like every other model.
    """

    def __init__(self, var_x_shape, var_y_shape, var_constant=None):
        super().__init__()

        # metadata only: nothing is learned over these features any more
        self.num_features = int(np.prod(var_x_shape))
        self.num_classes = int(np.prod(var_y_shape))

        if var_constant is None:
            var_constant = np.zeros(self.num_classes, dtype=np.float32)
        var_constant = np.asarray(var_constant, dtype=np.float32).reshape(-1)
        if var_constant.shape[0] != self.num_classes:
            raise ValueError(f"constant has {var_constant.shape[0]} entries, expected "
                             f"{self.num_classes}")
        self.register_buffer("constant", torch.from_numpy(var_constant.copy()))

    @classmethod
    def from_labels(cls, *var_labels):
        """
        [description]
        : the dummy of a label set: one row per sample, any feature width (the count runner passes
          the summed user axis, the localizer its (x, y) targets). It emits the mean row everywhere.
        """
        var_rows = np.concatenate(
            [np.asarray(var_label, dtype=np.float32).reshape(len(var_label), -1)
             for var_label in var_labels], axis=0)
        if var_rows.size == 0:
            raise ValueError("cannot build a dummy from no label")
        var_constant = var_rows.mean(axis=0)
        return cls((1,), var_constant.shape, var_constant=var_constant)

    def constant_np(self):
        """
        [description]
        : the constant as a numpy array, for figures and logging.
        """
        return self.constant.detach().cpu().numpy()

    def forward(self, var_input):
        """
        [parameter]
        : var_input: a batch tensor, a batch size, or anything with len().
        [return]
        : (batch, num_classes) the same constant vector for every row.
        """
        if torch.is_tensor(var_input):
            var_batch = var_input.size(0)
        elif isinstance(var_input, (int, np.integer)):
            var_batch = int(var_input)
        else:
            var_batch = len(var_input)
        return self.constant.unsqueeze(0).expand(var_batch, -1)
#
# ---------------------------------------------------------------------------------------------- #
# ---------------------------------------- target helpers -------------------------------------- #
#
def _summed_target(var_y):
    """
    [description]
    : the per-location count vector the count metric scores. The location labels are (N, users,
      classes) one-hot, so summing the user axis gives counts; 1-D count labels get a column so the
      metric's per-sample path works. Mirrors the target every dummy runner used before the rewrite.
    """
    var_y = np.asarray(var_y, dtype=np.float32)
    if var_y.ndim == 3:
        return var_y.sum(axis=1)
    if var_y.ndim == 1:
        return var_y[:, None]
    return var_y


_COUNT_METRICS = ("total_error", "perfect_prediction_percentage", "accuracy",
                  "mean_count_error", "precision", "recall", "f1_score")


def _evaluate_constant(var_true, var_constant):
    """
    [description]
    : score the constant against one room's summed targets.
    : return: (metrics dict, the tiled prediction).
    """
    var_constant = np.asarray(var_constant, dtype=np.float32).reshape(1, -1)
    var_pred = np.tile(var_constant, (len(var_true), 1))
    return performance_metrics(var_true, var_pred, var_mode="count_classification"), var_pred


def _aggregate_count_metrics(var_metric_list):
    """
    [description]
    : avg/std/se of every count metric; deterministic constants give zero std/se, which the SE-1
      aggregation below also yields for a single repeat.
    """
    var_result = {}
    for var_key in _COUNT_METRICS:
        var_values = np.array([var_metric[var_key] for var_metric in var_metric_list], dtype=float)
        var_std = float(var_values.std(ddof=1)) if len(var_values) > 1 else 0.0
        var_result[f"avg_{var_key}"] = float(var_values.mean())
        var_result[f"std_{var_key}"] = var_std
        var_result[f"se_{var_key}"] = (var_std / np.sqrt(len(var_values))
                                       if len(var_values) > 1 else 0.0)
    # the reports read the PPP under this name (kept from the trained dummy's result dict)
    var_result["avg_PPP"] = var_result["avg_perfect_prediction_percentage"]
    var_result["std_PPP"] = var_result["std_perfect_prediction_percentage"]
    var_result["se_PPP"] = var_result["se_perfect_prediction_percentage"]
    return var_result


def _constant_model(var_x_shape, var_constant):
    """
    [description]
    : the inspectable module that emits this constant, built only when a checkpoint is saved.
    """
    return DUMMY(var_x_shape, [len(var_constant)], var_constant=var_constant)
#
# ---------------------------------------------------------------------------------------------- #
# -------------------------------------- single-room runner ------------------------------------ #
#
def run_DUMMY(data_train_x,
              data_train_y,
              data_test_x,
              data_test_y,
              var_repeat=10, var_task="location", var_env="empty_room", save_path="./visualizations/temp"):
    """
    [description]
    : single-room constant baseline. The output is the training labels' mean count vector, printed
      and returned; the CSI is not read and nothing is trained.
    : var_repeat: kept for interface compatibility. The output is deterministic, so the repeats are
      identical and their SE is zero.
    : return: dict, count metrics plus the constant and the training mean target.
    """
    var_train_target = _summed_target(data_train_y)
    var_test_target = _summed_target(data_test_y)
    var_constant = DUMMY.from_labels(var_train_target).constant_np()

    var_time_0 = time.time()
    var_metrics, var_pred = _evaluate_constant(var_test_target, var_constant)
    var_time_1 = time.time()

    print(f"  training constant (dummy output): {np.round(var_constant, 4).tolist()}")

    var_result = _aggregate_count_metrics([var_metrics])
    var_result.update({
        "avg_train_time": 0.0,
        "avg_test_time": float(var_time_1 - var_time_0),
        "train_constant": np.asarray(var_constant, dtype=float).tolist(),
        "constant": np.asarray(var_constant, dtype=float).tolist(),
        "train_mean_target": np.asarray(var_train_target.mean(axis=0), dtype=float).tolist(),
        "dummy_mean_output": np.round(var_pred.mean(axis=0), 6).tolist(),
    })

    if wandb.run is not None:
        wandb.log({
            "TOTAL_TESTSET_ERROR": var_metrics["total_error"],
            "TOTAL_TESTSET_perfect_prediction_percentage":
                var_metrics["perfect_prediction_percentage"],
            "TOTAL_ACCURACY": var_metrics["accuracy"],
            "mean_count_error": var_metrics["mean_count_error"],
            "precision": var_metrics["precision"],
            "recall": var_metrics["recall"],
            "f1_score": var_metrics["f1_score"],
        })

    return var_result
#
# ---------------------------------------------------------------------------------------------- #
# -------------------------------------- cross-domain runner ----------------------------------- #
#
def run_dummy_cross_domain(train_sets_by_env,
                           test_sets_by_env,
                           var_repeat=10, var_task="location", var_env="empty_room",
                           save_path="./visualizations/temp",
                           var_location_positions=None, var_location_bounds=None):
    """
    [description]
    : leave-one-room-out constant baseline. The dummy emits the mean of the training rooms' summed
      targets and is scored on every held-out room; its mean output and the training mean are
      returned, so "is the model just reproducing the training rooms' prior?" is answerable without a
      re-run. The held-out rooms' labels are used only to score, never to form the constant.
    : train_sets_by_env / test_sets_by_env: dict env -> (X, y). y is the raw label; it is summed over
      its user axis to the per-location occupancy the metric scores. The CSI is never materialized.
    : var_location_positions / var_location_bounds: {room: {class index: (x, y) meters}} of the
      location task and the room frame in meters; when given, every test room also gets the
      true-against-predicted position scatter with the constant (mean training location) marker, and
      that marker's coordinates are returned as constant_position_m.
    : var_repeat: kept for interface compatibility; the output is deterministic (SE zero).
    : return: dict, env -> averaged metrics with SE, the constants and the mean targets.
    """
    var_train_targets = [_summed_target(var_y) for _, var_y in train_sets_by_env.values()]
    var_train_constant = DUMMY.from_labels(*var_train_targets).constant_np()
    var_num_classes = len(var_train_constant)
    var_x_ref = next(iter(train_sets_by_env.values()))[0]
    var_x_shape = (var_x_ref.shape[1], int(np.prod(var_x_ref.shape[2:])))
    print(f"Training rooms: {list(train_sets_by_env)} | Test rooms: {list(test_sets_by_env)}")
    print(f"Mean training output (dummy output): "
          f"{np.round(var_train_constant, 4).tolist()}")

    # how many training frames mark each location class: the weight of the constant's position
    var_location_counts = ((np.concatenate(var_train_targets, axis=0) > 0).sum(axis=0)
                           if var_location_positions is not None else None)

    results = {}
    for var_env_name, (var_x_env, var_y_env) in test_sets_by_env.items():
        var_true = _summed_target(var_y_env)
        var_metrics, var_pred = _evaluate_constant(var_true, var_train_constant)
        var_env_result = _aggregate_count_metrics([var_metrics])
        var_env_result.update({
            "avg_train_time": 0.0,
            "avg_test_time": 0.0,
            "dummy_mean_output": np.round(var_pred.mean(axis=0), 6).tolist(),
            "train_constant": np.asarray(var_train_constant, dtype=float).tolist(),
            "train_mean_output": np.asarray(var_train_constant, dtype=float).tolist(),
        })
        if var_location_positions is not None and var_env_name in var_location_positions:
            var_room_positions = var_location_positions[var_env_name]
            var_const_position = location_mean_position(var_train_constant, var_room_positions)
            var_env_result["constant_position_m"] = np.asarray(
                var_const_position, dtype=float).reshape(-1).tolist()
            # the constant's cloud is the training prior; the marker is the mean training location
            visualize_location_position_scatter(
                location_label_positions(var_true, var_room_positions, var_mode="counts"),
                location_label_positions(var_pred, var_room_positions, var_mode="counts"),
                var_env_name, os.path.join(str(save_path), var_env_name), var_location_bounds,
                var_const_pos=var_const_position,
                var_const_label="constant (mean training location)",
                var_prior_pos=location_prior_positions(var_location_counts, var_room_positions),
                var_prior_label="training prior (training locations)")
        visualize_model_performance(y_pred=var_pred, y_true=var_true,
                                    var_mode="count_classification",
                                    save_dir=os.path.join(str(save_path), var_env_name))
        results[var_env_name] = var_env_result
        print(f"  [{var_env_name}] Total Error {var_metrics['total_error']:.4f} - "
              f"PPP {var_metrics['perfect_prediction_percentage']:.2f}% - "
              f"Acc {var_metrics['accuracy']:.4f} - F1 {var_metrics['f1_score']:.4f}")

    save_dummy_checkpoint(_constant_model(var_x_shape, var_train_constant), var_x_shape,
                          var_num_classes, list(train_sets_by_env), save_path)
    if wandb.run is not None:
        wandb.log({f"dummy/{var_env}/{var_key}": var_value
                   for var_env, var_res in results.items()
                   for var_key, var_value in var_res.items() if isinstance(var_value, float)})
    return results
#
# ---------------------------------------------------------------------------------------------- #
# ---------------------------------------- few-shot runner ------------------------------------- #
#
def run_dummy_few_shot(train_sets_by_env,
                       pool_sets_by_env,
                       var_few_shot_ratio=0.05,
                       var_kd_weight=1.0,
                       var_kd_temperature=1.0,
                       var_teacher_epochs=None,
                       var_student_epochs=None,
                       var_compile=True,
                       var_repeat=10, var_task="location", var_env="empty_room",
                       save_path="./visualizations/temp",
                       var_support_envs=None, var_query_envs=None, var_seed=39):
    """
    [description]
    : multi-room few-shot constant baseline, following run_few_shot_localization /
      run_AMAR_WO_RVQ_few_shot. The support set is drawn from var_support_envs (the caller's
      --support_rooms) with src.data.activity_transfer.split_target_pool, the same split and seed the
      student uses, and the dummy emits that support slice's mean. The training rooms' mean is also
      evaluated as the teacher-side constant. Neither the query frames nor their labels enter the
      emitted constant, so the dummy is scored on the same held-out frames as every other model.
      The KD / epoch / compile arguments exist only to keep the call convention; nothing is trained.
    : train_sets_by_env: dict, teacher room -> (X, y); its mean is the training constant
    : pool_sets_by_env: dict, target room -> (X, y); the support + query pool
    : var_few_shot_ratio: fraction of the support rooms' frames forming the support slice
    : var_support_envs: pool rooms the support and student-validation frames are drawn from
      (default: the query rooms)
    : var_query_envs: pool rooms scored on (default: every pool room). A support room that is also a
      query room has its support/validation frames removed from the query set.
    : var_seed: seed of the support / validation / query split
    : var_repeat: kept for interface compatibility; the output is deterministic (SE zero).
    : return: dict, per-query-room count metrics, the support and training constants.
    """
    var_train_constant = DUMMY.from_labels(
        *[_summed_target(var_y) for _, var_y in train_sets_by_env.values()]).constant_np()

    var_pool_names = list(pool_sets_by_env)
    var_pool_counts = [_summed_target(pool_sets_by_env[var_name][1]) for var_name in var_pool_names]
    var_pool_sizes = [len(var_counts) for var_counts in var_pool_counts]
    var_query_envs = list(var_pool_names) if var_query_envs is None else list(var_query_envs)
    var_support_envs = (list(var_query_envs) if var_support_envs is None
                        else list(var_support_envs))
    var_unknown = sorted(set(var_query_envs + var_support_envs) - set(var_pool_names))
    if var_unknown:
        raise ValueError(f"support/query rooms {var_unknown} are not in pool_sets_by_env "
                         f"({var_pool_names})")
    if not var_support_envs:
        raise ValueError("var_support_envs selects no pool room")

    # the same split the student sees: support and validation come from the support rooms, and the
    # query set is every pool frame neither of them was drawn from
    var_support_set = set(var_support_envs)
    var_support_sizes = [var_size if var_name in var_support_set else 0
                         for var_name, var_size in zip(var_pool_names, var_pool_sizes)]
    var_support_idx, _, var_query_idx = split_target_pool(
        var_pool_sizes, var_few_shot_ratio, var_seed=var_seed,
        var_support_sizes=var_support_sizes)
    if len(var_support_idx) == 0:
        raise ValueError(f"support rooms {var_support_envs} supplied no support frame")
    var_pool_counts = np.concatenate(var_pool_counts, axis=0)
    var_support_constant = DUMMY.from_labels(var_pool_counts[var_support_idx]).constant_np()
    var_num_classes = len(var_support_constant)
    var_pool_room = np.concatenate([np.full(var_size, var_room_idx, dtype=np.int64)
                                    for var_room_idx, var_size in enumerate(var_pool_sizes)])
    var_x_ref = pool_sets_by_env[var_pool_names[0]][0]
    var_x_shape = (var_x_ref.shape[1], int(np.prod(var_x_ref.shape[2:])))
    env_name = var_env if isinstance(var_env, str) else "_".join(var_env)

    print(f"Training environment [{env_name}] | Support rooms: {var_support_envs} "
          f"({len(var_support_idx)} frames, {var_few_shot_ratio:.2%}) | "
          f"Query rooms: {var_query_envs} ({len(var_query_idx)} frames)")
    print(f"Training constant (mean teacher output): {np.round(var_train_constant, 4).tolist()}")
    print(f"Support constant (dummy output)        : {np.round(var_support_constant, 4).tolist()}")

    results = {}
    for var_room_idx, var_env_name in enumerate(var_pool_names):
        if var_env_name not in var_query_envs:
            continue
        var_sel = var_query_idx[var_pool_room[var_query_idx] == var_room_idx]
        if len(var_sel) == 0:
            continue
        var_true = var_pool_counts[var_sel]
        var_support_metrics, var_support_pred = _evaluate_constant(var_true, var_support_constant)
        var_train_metrics, _ = _evaluate_constant(var_true, var_train_constant)
        var_env_result = _aggregate_count_metrics([var_support_metrics])
        var_env_result.update({
            "avg_train_time": 0.0,
            "avg_test_time": 0.0,
            "support_constant": np.asarray(var_support_constant, dtype=float).tolist(),
            "train_constant": np.asarray(var_train_constant, dtype=float).tolist(),
            "dummy_mean_output": np.round(var_support_pred.mean(axis=0), 6).tolist(),
        })
        # the teacher-side constant scored on the same query frames, so the few-shot gain over it is
        # visible; it is a training-only quantity, like the one the other few-shot runners report
        for var_key in _COUNT_METRICS:
            var_env_result[f"const_train_{var_key}"] = float(var_train_metrics[var_key])
        visualize_model_performance(y_pred=var_support_pred, y_true=var_true,
                                    var_mode="count_classification",
                                    save_dir=os.path.join(str(save_path), var_env_name))
        results[var_env_name] = var_env_result
        print(f"  [{var_env_name}] support Total Error {var_support_metrics['total_error']:.4f} - "
              f"PPP {var_support_metrics['perfect_prediction_percentage']:.2f}% - "
              f"Acc {var_support_metrics['accuracy']:.4f} - F1 {var_support_metrics['f1_score']:.4f} "
              f"| train constant Total Error {var_train_metrics['total_error']:.4f}")

    # the support constant is the inspectable model, as in the density few-shot runner
    save_dummy_checkpoint(_constant_model(var_x_shape, var_support_constant), var_x_shape,
                          var_num_classes, list(train_sets_by_env), save_path,
                          var_tag="student_model")
    if wandb.run is not None:
        wandb.log({f"dummy/{var_env}/{var_key}": var_value
                   for var_env, var_res in results.items()
                   for var_key, var_value in var_res.items() if isinstance(var_value, float)})
    return results
