"""
[file]          resnet_count.py
[description]   Count head for the ResNet1D backbone, plus the single-room runner that can train
                either that head (task "count") or the multi-label head (tasks "activity" and
                "location").

                The regression localizer in resnet1d.py is untouched.
"""

import copy
import time

import numpy as np
import torch
import wandb
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset

from configs.preset import preset
from src.models.resnet1d import ResNet1D
from src.utils import calculate_scores, save_model_components, select_device
from src.utils_density import count_metrics


class ResNet1DCountRegressor(nn.Module):
    """
    [description]
    : ResNet1D backbone plus a scalar count-regression head. The head returns one continuous value,
      the predicted number of people; there is no count-class vocabulary and no argmax. This is the
      count alternative to ResNet1DLocalizer's continuous (x, y) regression head.
    : var_x_shape: (time, features) of one CSI window
    """
    def __init__(self, var_x_shape, var_num_blocks=(1, 1, 1, 1),
                 var_channels=128, var_embedding_dim=128, var_dropout=0.2):
        super().__init__()
        self.backbone = ResNet1D(var_num_features=var_x_shape[-1], var_num_blocks=var_num_blocks,
                                 var_channels=var_channels, var_embedding_dim=var_embedding_dim)
        self.head = nn.Sequential(
            nn.Dropout(var_dropout),
            nn.Linear(var_embedding_dim, 1))

    def forward(self, var_input):
        return self.head(self.backbone(var_input)).squeeze(-1)


class ResNet1DMultiLabelClassifier(nn.Module):
    """
    [description]
    : ResNet1D backbone plus a multi-label head for the activity / location targets. Kept separate
      from the count head so the two label shapes never share a loss.
    """
    def __init__(self, var_x_shape, var_num_classes, var_num_blocks=(1, 1, 1, 1),
                 var_channels=128, var_embedding_dim=128, var_dropout=0.2):
        super().__init__()
        self.backbone = ResNet1D(var_num_features=var_x_shape[-1], var_num_blocks=var_num_blocks,
                                 var_channels=var_channels, var_embedding_dim=var_embedding_dim)
        self.head = nn.Sequential(
            nn.Dropout(var_dropout),
            nn.Linear(var_embedding_dim, var_num_classes))

    def forward(self, var_input):
        return self.head(self.backbone(var_input))


def _scores_from_logits(var_true, var_logits, var_threshold):
    """Threshold the sigmoid output and score it with the repo's shared metric function."""
    var_prob = 1.0 / (1.0 + np.exp(-np.asarray(var_logits, dtype=np.float64)))
    var_pred = (var_prob >= var_threshold).astype(np.float64)
    return calculate_scores(np.asarray(var_true, dtype=np.float64), var_pred)


def _count_scores(var_true, var_pred):
    """
    [description]
    : score a scalar count regressor. Exact-count accuracy uses rounded predictions; MAE is kept on
      the continuous output so it measures the scalar error rather than the rounding error.
    """
    var_true = np.asarray(var_true, dtype=np.float64).reshape(-1)
    var_pred = np.asarray(var_pred, dtype=np.float64).reshape(-1)
    var_scores = count_metrics(np.rint(var_true).astype(int), np.rint(var_pred).astype(int),
                               var_num_classes=max(6, int(np.rint(var_true).max()) + 1))
    var_scores["mae"] = float(np.abs(var_pred - var_true).mean())
    return var_scores


def _split_and_reshape(data_train_x, data_train_y, data_test_x, data_test_y, var_count):
    data_valid_x, data_test_x, data_valid_y, data_test_y = train_test_split(
        data_test_x, data_test_y, test_size=0.5, shuffle=True, random_state=39)
    data_train_x = data_train_x.reshape(data_train_x.shape[0], data_train_x.shape[1], -1)
    data_valid_x = data_valid_x.reshape(data_valid_x.shape[0], data_valid_x.shape[1], -1)
    data_test_x = data_test_x.reshape(data_test_x.shape[0], data_test_x.shape[1], -1)
    if var_count:
        data_train_y = np.asarray(data_train_y).reshape(-1).astype(np.float32)
        data_valid_y = np.asarray(data_valid_y).reshape(-1).astype(np.float32)
        data_test_y = np.asarray(data_test_y).reshape(-1).astype(np.float32)
    else:
        data_train_y = np.asarray(data_train_y, dtype=np.float32).reshape(len(data_train_y), -1)
        data_valid_y = np.asarray(data_valid_y, dtype=np.float32).reshape(len(data_valid_y), -1)
        data_test_y = np.asarray(data_test_y, dtype=np.float32).reshape(len(data_test_y), -1)
    return data_train_x, data_train_y, data_valid_x, data_valid_y, data_test_x, data_test_y


def _run_count(data_train_x, data_train_y, data_test_x, data_test_y, var_repeat, var_env):
    var_device = select_device()
    print(f"Using device: {var_device}")
    data_train_x, data_train_y, data_valid_x, data_valid_y, data_test_x, data_test_y = \
        _split_and_reshape(data_train_x, data_train_y, data_test_x, data_test_y, var_count=True)
    var_x_shape = data_train_x[0].shape
    var_batch_size = preset["nn"]["batch_size"]
    var_epochs = preset["nn"]["epoch"]
    var_metric_keys = ("accuracy", "balanced_accuracy", "mae", "occupancy_accuracy",
                       "occupancy_f1")
    var_history = {var_key: [] for var_key in var_metric_keys}
    var_per_class_history = []

    data_train_set = TensorDataset(torch.from_numpy(data_train_x),
                                   torch.from_numpy(data_train_y))
    data_valid_set = TensorDataset(torch.from_numpy(data_valid_x),
                                   torch.from_numpy(data_valid_y))
    data_test_set = TensorDataset(torch.from_numpy(data_test_x),
                                  torch.from_numpy(data_test_y))
    print(f"ResNet1D scalar count head: input {var_x_shape}, "
          f"{var_epochs} epochs, batch {var_batch_size}")

    for var_r in range(var_repeat):
        print(f"Repeat {var_r}")
        wandb.init(project="RESNET1D_COUNT", name=f"RESNET1D_COUNT_{var_r}_{var_env}",
                   config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        var_generator = torch.Generator().manual_seed(var_r + 39)
        model = ResNet1DCountRegressor(var_x_shape).to(var_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=preset["nn"]["lr"],
                                     weight_decay=preset["nn"]["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, var_epochs))
        loss_fn = torch.nn.SmoothL1Loss()
        train_loader = DataLoader(data_train_set, var_batch_size, shuffle=True, pin_memory=True,
                                  generator=var_generator)
        valid_loader = DataLoader(data_valid_set, len(data_valid_set))
        var_best_score = float("inf")
        var_best_weight = copy.deepcopy(model.state_dict())
        var_time_0 = time.time()
        for var_epoch in range(var_epochs):
            model.train()
            var_loss_sum = 0.0
            for var_x, var_y in train_loader:
                var_x, var_y = var_x.to(var_device), var_y.to(var_device)
                var_loss = loss_fn(model(var_x), var_y)
                optimizer.zero_grad()
                var_loss.backward()
                optimizer.step()
                var_loss_sum += float(var_loss.detach()) * len(var_x)
            scheduler.step()

            model.eval()
            with torch.no_grad():
                var_valid_x, var_valid_y = next(iter(valid_loader))
                var_valid_pred = model(var_valid_x.to(var_device)).cpu().numpy()
            var_valid_scores = _count_scores(var_valid_y.numpy(), var_valid_pred)
            if var_valid_scores["mae"] < var_best_score:
                var_best_score = var_valid_scores["mae"]
                var_best_weight = copy.deepcopy(model.state_dict())
            if var_epoch % 10 == 0:
                print(f"--- Epoch {var_epoch}/{var_epochs} --- "
                      f"loss {var_loss_sum / len(data_train_y):.6f} | "
                      f"valid count Acc {var_valid_scores['accuracy']:.4f} | "
                      f"MAE {var_valid_scores['mae']:.4f}")
        var_time_1 = time.time()

        model.load_state_dict(var_best_weight)
        if preset.get("save_model"):
            save_model_components(preset, model)
        model.eval()
        var_predictions = []
        with torch.no_grad():
            for var_x, _ in DataLoader(data_test_set, var_batch_size, shuffle=False):
                var_predictions.append(model(var_x.to(var_device)).cpu().numpy())
        var_test_scores = _count_scores(data_test_y, np.concatenate(var_predictions, axis=0))
        var_time_2 = time.time()

        for var_key in var_metric_keys:
            var_history[var_key].append(float(var_test_scores[var_key]))
        var_per_class_history.append(var_test_scores["per_class_accuracy"])
        wandb.log({
            "repeat": var_r,
            "train_time": var_time_1 - var_time_0,
            "test_time": var_time_2 - var_time_1,
            "accuracy": var_test_scores["accuracy"],
            "balanced_accuracy": var_test_scores["balanced_accuracy"],
            "mae": var_test_scores["mae"],
        })
        print(f"  Acc {var_test_scores['accuracy']:.4f} | "
              f"balanced Acc {var_test_scores['balanced_accuracy']:.4f} | "
              f"MAE {var_test_scores['mae']:.4f}")
        wandb.finish()

    var_result = {}
    for var_key in var_metric_keys:
        var_values = np.array(var_history[var_key])
        var_std = float(var_values.std(ddof=1)) if len(var_values) > 1 else 0.0
        var_result[f"avg_{var_key}"] = float(var_values.mean())
        var_result[f"std_{var_key}"] = var_std
        var_result[f"se_{var_key}"] = (float(var_std / np.sqrt(len(var_values)))
                                       if len(var_values) > 1 else 0.0)
    var_result["per_class_accuracy"] = {
        var_class: float(np.mean([var_scores[var_class] for var_scores in var_per_class_history]))
        for var_class in range(6)}
    return var_result


def _run_multilabel(data_train_x, data_train_y, data_test_x, data_test_y, var_repeat, var_env):
    var_device = select_device()
    print(f"Using device: {var_device}")
    data_train_x, data_train_y, data_valid_x, data_valid_y, data_test_x, data_test_y = \
        _split_and_reshape(data_train_x, data_train_y, data_test_x, data_test_y, var_count=False)
    var_x_shape = data_train_x[0].shape
    var_num_classes = data_train_y.shape[-1]
    var_batch_size = preset["nn"]["batch_size"]
    var_epochs = preset["nn"]["epoch"]
    var_threshold = float(preset["nn"].get("threshold", 0.5))
    var_select_metric = preset["nn"].get("select_metric", "ppp")
    var_metric_keys = ("accuracy", "precision", "recall", "f1_score", "micro_f1", "present_f1",
                       "perfect_prediction_percentage", "total_error", "mean_count_error")
    var_history = {var_key: [] for var_key in var_metric_keys}

    data_train_set = TensorDataset(torch.from_numpy(data_train_x),
                                   torch.from_numpy(data_train_y))
    data_valid_set = TensorDataset(torch.from_numpy(data_valid_x),
                                   torch.from_numpy(data_valid_y))
    data_test_set = TensorDataset(torch.from_numpy(data_test_x),
                                  torch.from_numpy(data_test_y))
    print(f"ResNet1D multi-label head: input {var_x_shape}, {var_num_classes} classes, "
          f"{var_epochs} epochs, batch {var_batch_size}")

    for var_r in range(var_repeat):
        print(f"Repeat {var_r}")
        wandb.init(project="RESNET1D", name=f"RESNET1D_{var_r}_{var_env}",
                   config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        var_generator = torch.Generator().manual_seed(var_r + 39)
        model = ResNet1DMultiLabelClassifier(var_x_shape, var_num_classes).to(var_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=preset["nn"]["lr"],
                                     weight_decay=preset["nn"]["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, var_epochs))
        loss_fn = torch.nn.BCEWithLogitsLoss()
        train_loader = DataLoader(data_train_set, var_batch_size, shuffle=True, pin_memory=True,
                                  generator=var_generator)
        valid_loader = DataLoader(data_valid_set, len(data_valid_set))
        var_best_score = -1.0
        var_best_weight = copy.deepcopy(model.state_dict())
        var_time_0 = time.time()
        for var_epoch in range(var_epochs):
            model.train()
            var_loss_sum = 0.0
            for var_x, var_y in train_loader:
                var_x, var_y = var_x.to(var_device), var_y.to(var_device)
                var_loss = loss_fn(model(var_x), var_y)
                optimizer.zero_grad()
                var_loss.backward()
                optimizer.step()
                var_loss_sum += float(var_loss.detach()) * len(var_x)
            scheduler.step()

            model.eval()
            with torch.no_grad():
                var_valid_x, var_valid_y = next(iter(valid_loader))
                var_valid_logits = model(var_valid_x.to(var_device)).cpu().numpy()
            var_valid_scores = _scores_from_logits(var_valid_y.numpy(), var_valid_logits,
                                                   var_threshold)
            var_select_score = (var_valid_scores["micro_f1"] if var_select_metric == "micro_f1"
                                else var_valid_scores["perfect_prediction_percentage"])
            if var_select_score > var_best_score:
                var_best_score = var_select_score
                var_best_weight = copy.deepcopy(model.state_dict())
            if var_epoch % 10 == 0:
                print(f"--- Epoch {var_epoch}/{var_epochs} --- loss {var_loss_sum / len(data_train_y):.6f} "
                      f"| valid PPP {var_valid_scores['perfect_prediction_percentage']:.4f} "
                      f"| valid micro-F1 {var_valid_scores['micro_f1']:.4f}")
        var_time_1 = time.time()

        model.load_state_dict(var_best_weight)
        if preset.get("save_model"):
            save_model_components(preset, model)
        model.eval()
        var_predictions = []
        with torch.no_grad():
            for var_x, _ in DataLoader(data_test_set, var_batch_size, shuffle=False):
                var_predictions.append(model(var_x.to(var_device)).cpu().numpy())
        var_test_scores = _scores_from_logits(data_test_y, np.concatenate(var_predictions, axis=0),
                                              var_threshold)
        var_time_2 = time.time()

        for var_key in var_metric_keys:
            var_history[var_key].append(float(var_test_scores[var_key]))
        wandb.log({
            "repeat": var_r,
            "train_time": var_time_1 - var_time_0,
            "test_time": var_time_2 - var_time_1,
            "total_error": var_test_scores["total_error"],
            "perfect_prediction_percentage": var_test_scores["perfect_prediction_percentage"],
            "accuracy": var_test_scores["accuracy"],
            "precision": var_test_scores["precision"],
            "recall": var_test_scores["recall"],
            "f1_score": var_test_scores["f1_score"],
            "micro_f1": var_test_scores["micro_f1"],
        })
        print(f"  Total Error {var_test_scores['total_error']:.6f} | "
              f"PPP {var_test_scores['perfect_prediction_percentage']:.6f} | "
              f"micro-F1 {var_test_scores['micro_f1']:.6f}")
        wandb.finish()

    var_result = {}
    for var_key in var_metric_keys:
        var_values = np.array(var_history[var_key])
        var_label = "PPP" if var_key == "perfect_prediction_percentage" else var_key
        var_std = float(var_values.std(ddof=1)) if len(var_values) > 1 else 0.0
        var_result[f"avg_{var_label}"] = float(var_values.mean())
        var_result[f"std_{var_label}"] = var_std
        var_result[f"se_{var_label}"] = (float(var_std / np.sqrt(len(var_values)))
                                         if len(var_values) > 1 else 0.0)
    return var_result


def run_resnet1d(data_train_x,
                 data_train_y,
                 data_test_x,
                 data_test_y,
                 var_repeat=10, var_task="location", var_env="empty_room",
                 save_path="./visualizations/temp"):
    """
    [description]
    : normal single-room runner for ResNet1D. It follows the run_main dispatch convention
          run_model(data_train_x, data_train_y, data_test_x, data_test_y,
                    var_repeat, var_task, var_env, save_path)
     and dispatches the count task to ResNet1DCountRegressor; activity/location keep the
     multi-label head.
    : var_task: "count", "activity", or "location"
    : return: dict, averaged metrics with SE
    """
    if var_task == "count":
        return _run_count(data_train_x, data_train_y, data_test_x, data_test_y, var_repeat,
                          var_env)
    if var_task in ("activity", "location"):
        return _run_multilabel(data_train_x, data_train_y, data_test_x, data_test_y, var_repeat,
                               var_env)
    raise ValueError(f"run_resnet1d supports 'count', 'activity', or 'location', got {var_task!r}")


def run_resnet_count_cross_domain(train_sets_by_env, test_sets_by_env, var_repeat=10,
                                  var_task="count", save_path="./visualizations/temp"):
    """
    [description]
    : leave-one-room-out count runner for the ResNet1D scalar count head. Trains one count regressor
      on the concatenated training rooms, selects the best epoch on pooled validation count MAE, and
      reports count metrics on every held-out room.
    : train_sets_by_env / test_sets_by_env: dict, env -> (CSI, integer count labels)
    : return: dict, env -> averaged count metrics with SE
    """
    if var_task != "count":
        raise ValueError(f"resnet_count is a counting model; got --task {var_task!r}")
    var_device = select_device()
    print(f"Using device: {var_device}")
    var_train_envs = list(train_sets_by_env)
    if not var_train_envs or not test_sets_by_env:
        raise ValueError("resnet_count requires non-empty train and test room sets")

    var_train_subsets, var_valid_x, var_valid_y = [], [], []
    var_x_shape = None
    for var_room_index, var_env_name in enumerate(var_train_envs):
        var_x_env, var_y_env = train_sets_by_env[var_env_name]
        var_x_env = np.asarray(var_x_env).reshape(var_x_env.shape[0], var_x_env.shape[1], -1)
        var_y_env = np.asarray(var_y_env).reshape(-1).astype(np.float32)
        if var_x_shape is None:
            var_x_shape = tuple(var_x_env.shape[1:])
        var_dataset = TensorDataset(
            torch.from_numpy(var_x_env), torch.from_numpy(var_y_env),
            torch.full((len(var_x_env),), var_room_index, dtype=torch.int64))
        var_perm = np.random.RandomState(39).permutation(len(var_dataset))
        var_num_valid = max(1, round(0.1 * len(var_dataset)))
        var_valid_idx = np.sort(var_perm[:var_num_valid])
        var_train_idx = np.sort(var_perm[var_num_valid:])
        var_train_subsets.append(Subset(var_dataset, var_train_idx.tolist()))
        var_valid_x.append(var_x_env[var_valid_idx])
        var_valid_y.append(var_y_env[var_valid_idx])

    var_data_train = ConcatDataset(var_train_subsets)
    var_valid_x = torch.from_numpy(np.concatenate(var_valid_x)).to(var_device)
    var_valid_y = np.concatenate(var_valid_y)
    var_batch_size = preset["nn"]["batch_size"]
    var_epochs = preset["nn"]["epoch"]
    print(f"Training rooms: {var_train_envs} ({len(var_data_train)} train / "
          f"{len(var_valid_x)} valid) | Test rooms: {list(test_sets_by_env)} | scalar count")

    var_env_metrics = {}
    for var_r in range(var_repeat):
        print(f"Repeat {var_r}")
        wandb.init(project="resnet_count_cross_domain",
                   name=f"ResNetCountCD{var_r}_{'_'.join(var_train_envs)}", config=preset,
                   reinit=True)
        torch.random.manual_seed(var_r + 39)
        var_generator = torch.Generator().manual_seed(var_r + 39)
        model = ResNet1DCountRegressor(var_x_shape).to(var_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=preset["nn"]["lr"],
                                     weight_decay=preset["nn"]["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, var_epochs))
        loss_fn = torch.nn.SmoothL1Loss()
        train_loader = DataLoader(var_data_train, var_batch_size, shuffle=True, pin_memory=True,
                                  generator=var_generator)
        var_best_score = float("inf")
        var_best_state = copy.deepcopy(model.state_dict())
        for var_epoch in range(var_epochs):
            model.train()
            var_loss_sum = 0.0
            for var_x, var_y, _ in train_loader:
                var_x, var_y = var_x.to(var_device), var_y.to(var_device)
                var_loss = loss_fn(model(var_x), var_y)
                optimizer.zero_grad()
                var_loss.backward()
                optimizer.step()
                var_loss_sum += float(var_loss.detach()) * len(var_x)
            scheduler.step()
            model.eval()
            with torch.no_grad():
                var_valid_pred = model(var_valid_x).cpu().numpy()
            var_valid_scores = _count_scores(var_valid_y, var_valid_pred)
            if var_valid_scores["mae"] < var_best_score:
                var_best_score = var_valid_scores["mae"]
                var_best_state = copy.deepcopy(model.state_dict())
            if var_epoch % 10 == 0:
                print(f"  epoch {var_epoch:3d}/{var_epochs} loss "
                      f"{var_loss_sum / len(var_data_train):.4f} | valid Acc "
                      f"{var_valid_scores['accuracy']:.4f} | MAE {var_valid_scores['mae']:.4f}")
        model.load_state_dict(var_best_state)
        model.eval()
        for var_env_name, (var_x_env, var_y_env) in test_sets_by_env.items():
            var_x_env = torch.from_numpy(
                np.asarray(var_x_env).reshape(var_x_env.shape[0], var_x_env.shape[1], -1)
            ).to(var_device)
            var_y_env = np.asarray(var_y_env).reshape(-1).astype(np.float32)
            with torch.no_grad():
                var_pred = model(var_x_env).cpu().numpy()
            var_scores = _count_scores(var_y_env, var_pred)
            var_env_metrics.setdefault(var_env_name, []).append(var_scores)
            wandb.log({
                f"test_results_per_env/{var_env_name}/accuracy": var_scores["accuracy"],
                f"test_results_per_env/{var_env_name}/balanced_accuracy":
                    var_scores["balanced_accuracy"],
                f"test_results_per_env/{var_env_name}/mae": var_scores["mae"],
            }, step=var_r)
            print(f"  [{var_env_name}] count Acc {var_scores['accuracy']:.4f} | "
                  f"balanced Acc {var_scores['balanced_accuracy']:.4f} | "
                  f"MAE {var_scores['mae']:.4f}")
        wandb.finish()

    var_results = {}
    for var_env_name, var_scores_list in var_env_metrics.items():
        var_env_result = {}
        for var_key in ("accuracy", "balanced_accuracy", "mae", "occupancy_accuracy",
                        "occupancy_f1"):
            var_values = np.asarray([var_scores[var_key] for var_scores in var_scores_list],
                                    dtype=np.float64)
            var_finite = var_values[~np.isnan(var_values)]
            var_std = float(var_finite.std(ddof=1)) if len(var_finite) > 1 else 0.0
            var_env_result[f"avg_{var_key}"] = (float(var_finite.mean()) if len(var_finite)
                                                else float("nan"))
            var_env_result[f"std_{var_key}"] = var_std
            var_env_result[f"se_{var_key}"] = (var_std / np.sqrt(len(var_finite))
                                               if len(var_finite) > 1 else 0.0)
        var_env_result["per_class_accuracy"] = {
            var_class: float(np.mean([var_scores["per_class_accuracy"][var_class]
                                      for var_scores in var_scores_list]))
            for var_class in range(6)}
        var_results[var_env_name] = var_env_result
    return var_results
