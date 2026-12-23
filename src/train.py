"""
[file]          train.py
[description]   function to train WiFi-based models
"""
import copy
import math
import time
from copy import deepcopy

import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F
from torch import device
from torch.nn import Module
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

import wandb
from configs.preset import preset
from src.utils import *

torch.set_float32_matmul_precision("high")
torch._dynamo.config.cache_size_limit = 65536
def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio=0.1):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)
def train(model: Module,
          optimizer: Optimizer,
          loss: Module,
          data_train_set: TensorDataset,
          data_valid_set: TensorDataset,
          var_threshold: float,
          var_batch_size: int,
          var_epochs: int,
          device: device,
          var_mode: str,
          patience: int = 150,
          teacher: Module = None,
          kd_loss: Module = None,
          kd_weight: float = 0.0,
          separation_loss: Module = None,
          separation_weight: float = 0.0,
          var_select_metric: str = None):
    """
    [description]
    : train a model. When `teacher` and `kd_loss` are provided, the frozen teacher is run on
      every batch (train and validation) and its outputs are distilled into the model with
      `kd_weight * kd_loss(student_outputs, teacher_outputs)` added to the supervised loss.
    [parameter]
    : model: the model; when `separation_loss` is active it is called as model(x, return_embedding=True)
      and must return (class_outputs, query_embeddings)
    : teacher: frozen model used as distillation target (evaluated under torch.no_grad)
    : kd_loss: distillation criterion taking (student_outputs, teacher_outputs)
    : kd_weight: weight of the distillation term
    : separation_loss: contrastive criterion taking (query_embeddings, targets, hungarian_indices),
      e.g. QuerySeparationLoss; its anchors are the same Hungarian-matched pairs the supervised loss
      uses, so it must be paired with a `loss` that exposes Hungarian_matching (HungarianMatchingLoss)
    : separation_weight: weight of the separation term (0 = off)
    : model selection: the checkpoint returned is the epoch with the highest validation score under
      preset["nn"]["select_metric"] -- "ppp" (perfect_prediction_percentage, the historical default) or
      "micro_f1" (not inflated by class absence; see calculate_scores)
    """
    use_distillation = teacher is not None and kd_loss is not None and kd_weight > 0
    use_separation = separation_loss is not None and separation_weight > 0
    if use_separation and not hasattr(loss, "Hungarian_matching"):
        raise TypeError("separation_loss needs a supervised `loss` exposing Hungarian_matching "
                        "(e.g. HungarianMatchingLoss) to reuse its matched pairs")

    def separation_term(var_outputs, var_embeddings, var_targets):
        """Contrast the Hungarian-matched query embeddings by activity (QuerySeparationLoss)."""
        var_logits = var_outputs[-1] if var_outputs.dim() == 4 else var_outputs
        return separation_loss(var_embeddings, var_targets,
                               loss.Hungarian_matching(var_logits, var_targets))
    #choose metric between ppp for usual runs and micro_f1 for few-shot runs where ppp is not a good metric
    var_select_metric = var_select_metric or preset["nn"].get("select_metric", "ppp")
    if var_select_metric not in ("ppp", "micro_f1", "count_balanced_accuracy"):
        raise ValueError("selection metric must be 'ppp', 'micro_f1' or "
                         f"'count_balanced_accuracy', got {var_select_metric!r}")
    var_epoch_saved = 0
    g = torch.Generator()
    data_train_loader = DataLoader(data_train_set, var_batch_size, shuffle=True, pin_memory=True, generator=g)
    data_valid_loader = DataLoader(data_valid_set, len(data_valid_set))


    var_best_select_score = -1.0 if var_select_metric == "micro_f1" else 0.0
    var_best_weight = deepcopy(model.state_dict())

    if var_mode == "multi_head":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=preset["nn"]["scheduler"]["num_warmup_epochs"] * len(data_train_loader),
            num_training_steps=var_epochs * len(data_train_loader),
            min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"]
        )

    def apply_augmentation(x_batch):
        noise = torch.randn_like(x_batch) * 0.1
        x_batch = x_batch + noise
        scale = torch.rand(x_batch.size(0), 1, device=x_batch.device) * 0.2 + 1
        x_batch = x_batch * scale.unsqueeze(-1)
        mask = torch.bernoulli(torch.ones_like(x_batch) * 0.96)
        x_batch = x_batch * mask

        return x_batch

    for var_epoch in range(var_epochs):
        var_time_e0 = time.time()
        model.train()

       
        if var_epoch == 50: #scheduler for better convergence
            for param_group in optimizer.param_groups:
                if param_group.get('name') == 'feature_extractor':
                    param_group['lr'] /= 5
                    print(f"Reduced LR for feature_extractor to {param_group['lr']} at epoch {var_epoch}")

        for batch_idx, data_batch in enumerate(data_train_loader):
            data_batch_x, data_batch_y = data_batch
            data_batch_x = data_batch_x.to(device)
            data_batch_y = data_batch_y.to(device)
            

            if model.training:
                data_batch_x = apply_augmentation(data_batch_x)

            if var_mode == "count_classification":
                data_batch_y = data_batch_y.sum(axis=1)
            elif var_mode == "baseline":
                data_batch_y = data_batch_y.reshape(data_batch_y.shape[0], -1)

            if use_separation:
                predict_train_y, var_embed_train = model(data_batch_x, return_embedding=True)
            else:
                predict_train_y = model(data_batch_x)
                var_embed_train = None
            var_loss_train = loss(predict_train_y, data_batch_y.float())
            var_loss_sep_train = None
            if use_separation:
                var_loss_sep_train = separation_term(predict_train_y, var_embed_train,
                                                     data_batch_y.float())
                var_loss_train = var_loss_train + separation_weight * var_loss_sep_train
            var_loss_kd_train = None
            if use_distillation:
                with torch.no_grad():
                    teacher_train_y = teacher(data_batch_x)
                var_loss_kd_train = kd_loss(predict_train_y, teacher_train_y)
                var_loss_train = var_loss_train + kd_weight * var_loss_kd_train
            optimizer.zero_grad()
            var_loss_train.backward()
            optimizer.step()
            if var_mode == "multi_head":
                scheduler.step()

        data_batch_y = data_batch_y.detach().cpu().numpy()
        predict_train_y = predict_train_y.detach().cpu().numpy()
        dict_error_train = performance_metrics(data_batch_y.astype(int), predict_train_y,
                                               var_mode=var_mode, var_threshold=var_threshold)

        model.eval()
        with torch.no_grad():
            data_valid_x, data_valid_y = next(iter(data_valid_loader))
            data_valid_x = data_valid_x.to(device)
            data_valid_y = data_valid_y.to(device)
            if var_mode == "count_classification":
                data_valid_y = data_valid_y.sum(axis=1)
            if var_mode == "baseline":
                data_valid_y = data_valid_y.reshape(data_valid_y.shape[0], -1)

            if use_separation:
                predict_valid_y, var_embed_valid = model(data_valid_x, return_embedding=True)
            else:
                predict_valid_y = model(data_valid_x)
                var_embed_valid = None
            var_loss_valid = loss(predict_valid_y, data_valid_y.float())
            var_loss_sep_valid = None
            if use_separation:
                var_loss_sep_valid = separation_term(predict_valid_y, var_embed_valid,
                                                     data_valid_y.float())
                var_loss_valid = var_loss_valid + separation_weight * var_loss_sep_valid
            var_loss_kd_valid = None
            if use_distillation:
                teacher_valid_y = teacher(data_valid_x)
                var_loss_kd_valid = kd_loss(predict_valid_y, teacher_valid_y)
                var_loss_valid = var_loss_valid + kd_weight * var_loss_kd_valid

            data_valid_y = data_valid_y.detach().cpu().numpy()
            predict_valid_y = predict_valid_y.detach().cpu().numpy()

            dict_error_valid = performance_metrics(data_valid_y, predict_valid_y, var_mode, var_threshold)

        var_extra_logs = {}
        if use_distillation:
            var_extra_logs["train_loss_kd"] = var_loss_kd_train.item()
            var_extra_logs["valid_loss_kd"] = var_loss_kd_valid.item()
        if use_separation:
            var_extra_logs["train_loss_separation"] = var_loss_sep_train.item()
            var_extra_logs["valid_loss_separation"] = var_loss_sep_valid.item()

        if preset["model"] == "AMAR":
            layers_idxs = ["layer_" +str(preset["nn"]["num_decoder_layers"] - 1)]
            for layer_idx in layers_idxs:
                layer_metrics = dict_error_valid[layer_idx]
                layer_train_metrics = dict_error_train[layer_idx]
                wandb.log({
                    f"{layer_idx}/epoch": var_epoch,
                    f"{layer_idx}/train_loss": var_loss_train.item(),
                    f"{layer_idx}/valid_loss": var_loss_valid.item(),
                    f"{layer_idx}/total_error_train": layer_train_metrics['total_error'],
                    f"{layer_idx}/total_error_valid": layer_metrics['total_error'],
                    f"{layer_idx}/perfect_prediction_percentage_valid": layer_metrics['perfect_prediction_percentage'],
                    f"{layer_idx}/perfect_prediction_percentage_train": layer_train_metrics[
                        'perfect_prediction_percentage'],
                    f"{layer_idx}/accuracy_valid": layer_metrics['accuracy'],
                    f"{layer_idx}/accuracy_train": layer_train_metrics['accuracy'],
                    f"{layer_idx}/precision": layer_metrics['precision'],
                    f"{layer_idx}/recall": layer_metrics['recall'],
                    f"{layer_idx}/f1_score": layer_metrics['f1_score'],
                    f"{layer_idx}/micro_f1_valid": layer_metrics['micro_f1'],
                    f"{layer_idx}/present_f1_valid": layer_metrics['present_f1'],
                    "learning_rate": optimizer.param_groups[0]['lr'],
                    **var_extra_logs
                }, 
                step=var_epoch)

                if var_epoch % 10 == 0:
                    print(f"--- Layer {layer_idx} - Epoch {var_epoch}/{var_epochs} ---")
                    print(f"  Time: {time.time() - var_time_e0:.6f}s")
                    print(f"  Loss Train: {var_loss_train.cpu():.6f} | Loss valid: {var_loss_valid.cpu():.6f}")
                    print(f"  Total Error Train: {layer_train_metrics['total_error']:.6f} | Total Error valid: {layer_metrics['total_error']:.6f}")
                    print(f"  Perfect Prediction % Train: {layer_train_metrics['perfect_prediction_percentage']:.6f} | Perfect Prediction % valid: {layer_metrics['perfect_prediction_percentage']:.6f}")
                    print(f"  Accuracy Train: {layer_train_metrics['accuracy']:.6f} | Accuracy valid: {layer_metrics['accuracy']:.6f}")
                    print(f"  Precision: {layer_metrics['precision']:.6f} | Recall: {layer_metrics['recall']:.6f} | F1 Score: {layer_metrics['f1_score']:.6f}")
                    print(f"  micro-F1 valid: {layer_metrics['micro_f1']:.6f} | present-F1 valid: {layer_metrics['present_f1']:.6f} | selection: {var_select_metric}")
                    print("-" * 30)
        else:
            # Original logging for non-multi_head modes
            wandb.log({
                "epoch": var_epoch,
                "train_loss": var_loss_train.item(),
                "valid_loss": var_loss_valid.item(),
                "total_error_train": dict_error_train['total_error'],
                "total_error_valid": dict_error_valid['total_error'],
                "perfect_prediction_percentage_valid": dict_error_valid['perfect_prediction_percentage'],
                "perfect_prediction_percentage_train": dict_error_train['perfect_prediction_percentage'],
                "accuracy_valid": dict_error_valid['accuracy'],
                "accuracy_train": dict_error_train['accuracy'],
                "learning_rate": optimizer.param_groups[0]['lr'],
                "precision": dict_error_valid['precision'],
                "recall": dict_error_valid['recall'],
                "f1_score": dict_error_valid['f1_score'],
                "micro_f1_valid": dict_error_valid['micro_f1'],
                "present_f1_valid": dict_error_valid['present_f1'],
                **var_extra_logs
            }, 
            step=var_epoch)
            if var_epoch % 10 == 0:
                print(f"--- Epoch {var_epoch}/{var_epochs} ---")
                print(f"  Time: {time.time() - var_time_e0:.6f}s")
                print(f"  Loss Train: {var_loss_train.cpu():.6f} | Loss valid: {var_loss_valid.cpu():.6f}")
                print(f"  Total Error Train: {dict_error_train['total_error']:.6f} | Total Error valid: {dict_error_valid['total_error']:.6f}")
                print(f"  Perfect Prediction % Train: {dict_error_train['perfect_prediction_percentage']:.6f} | Perfect Prediction % valid: {dict_error_valid['perfect_prediction_percentage']:.6f}")
                print(f"  Accuracy Train: {dict_error_train['accuracy']:.6f} | Accuracy valid: {dict_error_valid['accuracy']:.6f}")
                print(f"  Precision: {dict_error_valid['precision']:.6f} | Recall: {dict_error_valid['recall']:.6f} | F1 Score: {dict_error_valid['f1_score']:.6f}")
                print(f"  micro-F1 valid: {dict_error_valid['micro_f1']:.6f} | present-F1 valid: {dict_error_valid['present_f1']:.6f} | selection: {var_select_metric}")
                print("-" * 30)

        if var_select_metric == "micro_f1":
            var_select_score = dict_error_valid['micro_f1']
        elif var_select_metric == "count_balanced_accuracy":
            var_select_score = dict_error_valid['balanced_count_accuracy']
        else:
            var_select_score = dict_error_valid['perfect_prediction_percentage']
        if (var_epoch > 0 and var_select_score > var_best_select_score):
            var_best_select_score = var_select_score

            var_best_weight = deepcopy(model.state_dict())
            var_epoch_saved = var_epoch

    print(f"Epoch that the model was saved {var_epoch_saved} - "
          f"best {var_select_metric} {var_best_select_score:.4f}")
    return var_best_weight

def train_density(model,
                  optimizer,
                  data_train_set: TensorDataset,
                  data_valid_set: TensorDataset,
                  var_batch_size: int,
                  var_epochs: int,
                  device,
                  patience: int = 150,
                  teacher=None,
                  kd_loss=None,
                  kd_weight: float = 0.0,
                  var_kernel_bank=None,
                  var_save_dir=None,
                  var_tag="training",
                  var_loss_mode="bce",
                  var_task="count",
                  var_layout=None,
                  var_room_layouts=None,
                  var_span=None,
                  var_room_spans=None):
    """
    [description]
    : train the density-map model. The objective is the binary cross-entropy between the predicted
      density map and the Gaussian target rendered from the occupancy labels ("bce"), or, under
      var_loss_mode="dem", the smooth-L1 (Huber) direct error between the raw predicted map and the
      same target; the count and the per-location occupancy are read back off the map either way.
      The occupancy threshold is calibrated on the
      validation split each epoch, so model selection tracks the exact-count accuracy that is
      actually reported. The per-epoch validation metric is noisy on a small split, so it is smoothed
      (EMA) before selecting the checkpoint. When preset["density"]["balance_empty_class"] is set,
      the training batches are drawn with class-balanced weights so the under-represented empty-room
      frames are seen as often as every other count class. When a frozen teacher and a kd_loss are
      given, the teacher's density logits are distilled into the student with weight kd_weight
      (few-shot knowledge distillation).
    : data_train_set / data_valid_set: TensorDataset of (CSI, occupancy) with occupancy (num_locations,)
      holding 0/1 entries. The density target is rendered from the occupancy with the model's kernels.
      When the set mixes several rooms it yields a third element, the room index, and var_kernel_bank
      must be given so each sample is rendered and read out with its own room's kernels.
    : var_kernel_bank: optional tensor (num_rooms, num_locations, grid, grid) of unit-mass kernels,
      one entry per room index carried by the datasets.
    : var_span: (x_span, y_span) in meters for a single-room run's validation OSPA.
    : var_room_spans: optional per-room (x_span, y_span) list aligned with the dataset room indices;
      when the validation batch carries a room index, each sample's own room span is used.
    : teacher: optional frozen DensityMapNet whose density logits supervise the student.
    : kd_loss: optional distillation criterion taking (student_outputs, teacher_outputs).
    : kd_weight: weight of the distillation term.
    : var_save_dir: optional directory where the per-epoch curves (PNG + CSV) are rewritten after
      every epoch; skipped when None, so the history is still kept in memory for the return value.
    : var_tag: filename prefix of the curve files, e.g. "train_r0".
    : var_loss_mode: "bce" (default) applies BCEWithLogits to the raw head output; "dem" regresses the
      raw density map with smooth L1. Under "dem" the model must be built with var_output_mode="raw",
      and the KD term (if any) is a smooth-L1 match of the two density maps instead of the Bernoulli
      distillation of OccupancyDistillationLoss.
    """
    # local import: the density utilities import nothing from this module, but keeping them out of
    # the module header lets src.train stay importable without pulling in the density stack.
    from src.data.localization_frame import WIMANS_EXTENT_M
    from src.utils_density import (
        _ema_update,
        _finite_or_nan,
        count_class_sampling_weights,
        count_metrics,
        density_map_maxima,
        layout_free_calibration,
        layout_free_counts,
        occupancy_to_positions,
        ospa_position_metrics,
        plot_training_curves,
        predict_counts_staged,
        render_density_targets,
        resolve_count_decision,
        sample_location_occupancy,
    )
    var_is_localization = var_task == "localization"
    if preset["density"].get("balance_empty_class", False):
        var_sample_weights = count_class_sampling_weights(data_train_set)
        var_sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(var_sample_weights, dtype=torch.double),
            num_samples=len(data_train_set), replacement=True)
        var_train_loader = torch.utils.data.DataLoader(
            data_train_set, var_batch_size, sampler=var_sampler, pin_memory=True)
    else:
        var_train_loader = torch.utils.data.DataLoader(
            data_train_set, var_batch_size, shuffle=True, pin_memory=True)
    var_valid_loader = torch.utils.data.DataLoader(data_valid_set, len(data_valid_set))
    var_use_distillation = teacher is not None and kd_loss is not None and kd_weight > 0.0
    var_kd_value = 0.0
    # the count rule the checkpoint is selected under, kept in sync with the rule the runners report
    var_count_rule = preset["density"].get("count_rule", "layout_free")
    if var_is_localization and var_count_rule != "layout_free":
        raise ValueError("density_map localization selection needs density.count_rule="
                         "'layout_free' so validation positions exist")
    var_best_score = np.inf if var_is_localization else -np.inf
    var_best_mae = np.inf
    var_best_weight = None
    var_epoch_saved = 0
    var_counter = 0
    # EMA-smoothed series (0.3 => ~3-epoch memory): the raw per-epoch values are noisy on a small
    # validation split, so every logged curve also gets a smoothed counterpart
    var_ema_accuracy = None
    var_ema_mae = None
    var_ema_balanced = None
    var_ema_occ_acc = None
    var_ema_occ_f1 = None
    var_ema_threshold = None
    var_ema_empty_threshold = None
    var_ema_peak_threshold = None
    var_ema_ospa = None
    var_ema_decay = 0.3
    #
    # per-epoch history, rewritten to var_save_dir after every epoch so the run can be watched live
    var_history = {var_key: [] for var_key in (
        "epoch", "train_loss", "valid_loss", "train_kd", "valid_kd",
        "valid_accuracy", "valid_accuracy_smoothed",
        "valid_balanced_accuracy", "valid_balanced_accuracy_smoothed",
        "valid_mae", "valid_mae_smoothed",
        "valid_occupancy_accuracy", "valid_occupancy_accuracy_smoothed",
        "valid_occupancy_f1", "valid_occupancy_f1_smoothed",
        "valid_occupancy_threshold", "valid_occupancy_threshold_smoothed",
        "valid_empty_threshold", "valid_empty_threshold_smoothed",
        "valid_peak_threshold", "valid_peak_threshold_smoothed",
        "valid_ospa_m", "valid_ospa_m_smoothed", "learning_rate")}
    var_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=preset["nn"]["scheduler"]["num_warmup_epochs"] * len(var_train_loader),
        num_training_steps=var_epochs * len(var_train_loader),
        min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"],
    )

    for var_epoch in range(var_epochs):
        var_time_e0 = time.time()
        model.train()
        # accumulate the epoch-mean losses: the last batch alone is far too noisy to read
        var_train_loss_sum = 0.0
        var_train_kd_sum = 0.0
        var_train_batches = 0
        for var_batch in var_train_loader:
            var_x, var_occupancy = var_batch[0], var_batch[1]
            var_x = augment_csi(var_x.to(device))
            var_occupancy = var_occupancy.to(device)
            #
            # each sample is rendered with its own room's kernels when the batch mixes rooms
            if len(var_batch) > 2:
                var_kernels = var_kernel_bank[var_batch[2].to(var_kernel_bank.device)]
            else:
                var_kernels = model.kernels
            var_density, _, var_density_map = model(var_x)
            var_density_target = render_density_targets(var_occupancy, var_kernels)
            if var_loss_mode == "dem":
                # direct error minimization: regress the raw map with a robust (Huber) loss
                var_loss = F.smooth_l1_loss(var_density, var_density_target)
            else:
                var_loss = F.binary_cross_entropy_with_logits(var_density_map, var_density_target)
            #
            # few-shot distillation: the frozen teacher supervises the student's density map
            var_kd_value = 0.0
            if var_use_distillation:
                with torch.no_grad():
                    var_teacher_density, _, var_teacher_map = teacher(var_x)
                if var_loss_mode == "dem":
                    var_kd = F.smooth_l1_loss(var_density, var_teacher_density)
                else:
                    var_kd = kd_loss(var_density_map, var_teacher_map)
                var_kd_value = float(var_kd.detach())
                var_loss = var_loss + kd_weight * var_kd
            var_train_loss_sum += float(var_loss.detach())
            var_train_kd_sum += var_kd_value
            var_train_batches += 1
            optimizer.zero_grad()
            var_loss.backward()
            optimizer.step()
            var_scheduler.step()
        var_train_loss_mean = var_train_loss_sum / max(1, var_train_batches)
        var_train_kd_mean = var_train_kd_sum / max(1, var_train_batches)
        model.eval()
        with torch.no_grad():
            var_valid_batch = next(iter(var_valid_loader))
            var_valid_x, var_valid_y = var_valid_batch[0], var_valid_batch[1]
            var_valid_density, _, var_valid_map = model(var_valid_x.to(device))
            var_valid_kd_value = 0.0
            if var_use_distillation:
                var_valid_teacher_density, _, var_valid_teacher_map = teacher(var_valid_x.to(device))
                if var_loss_mode == "dem":
                    var_valid_kd_value = float(
                        F.smooth_l1_loss(var_valid_density, var_valid_teacher_density).detach())
                else:
                    var_valid_kd_value = float(kd_loss(var_valid_map, var_valid_teacher_map).detach())
            if len(var_valid_batch) > 2:
                var_valid_kernels = var_kernel_bank[var_valid_batch[2].to(var_kernel_bank.device)]
            else:
                var_valid_kernels = model.kernels
            var_valid_occupancy = sample_location_occupancy(
                var_valid_density, var_valid_kernels).cpu().numpy()
            var_valid_map_max = density_map_maxima(var_valid_density)
            # validation loss on the same fixed batch, so a clean decreasing curve exists
            var_valid_target = render_density_targets(var_valid_y.to(device), var_valid_kernels)
            if var_loss_mode == "dem":
                var_valid_loss = float(F.smooth_l1_loss(var_valid_density, var_valid_target).detach())
            else:
                var_valid_loss = float(
                    F.binary_cross_entropy_with_logits(var_valid_map, var_valid_target).detach())
            var_valid_y = var_valid_y.numpy()
        var_true_count = var_valid_y.sum(axis=1).round()
        var_empty_threshold, var_threshold = resolve_count_decision(
            var_valid_occupancy, var_true_count, var_valid_map_max)
        # Count rule. Under "layout_free" the count is the number of predicted locations: the map
        # peaks above a validation-calibrated absolute threshold, so the checkpoint is selected on
        # the same locate-then-count rule the report scores. Under "template" it stays the
        # per-location occupancy readout (the earlier protocol).
        if var_count_rule == "layout_free":
            var_valid_density_np = var_valid_density.cpu().numpy()
            var_peak_threshold, var_mass = layout_free_calibration(
                var_valid_density_np, var_true_count)
            var_pred_count, _, var_valid_positions = layout_free_counts(
                var_valid_density_np, var_peak_threshold, var_mass, var_empty_threshold)
        else:
            var_peak_threshold = None
            var_valid_positions = None
            var_pred_count = predict_counts_staged(
                var_valid_occupancy, var_valid_map_max, var_threshold, var_empty_threshold)
        var_metrics = count_metrics(
            var_true_count, var_pred_count, var_valid_y, var_valid_occupancy, var_threshold)
        if var_is_localization:
            if var_room_layouts is not None and len(var_valid_batch) > 2:
                var_valid_layouts = [var_room_layouts[int(var_room_idx)]
                                     for var_room_idx in var_valid_batch[2]]
            elif var_layout is not None:
                var_valid_layouts = [var_layout] * len(var_valid_y)
            else:
                raise ValueError("density_map localization selection needs var_layout or "
                                 "var_room_layouts")
            var_true_positions = [occupancy_to_positions(var_valid_y[var_i:var_i + 1],
                                                         var_valid_layouts[var_i])[0]
                                  for var_i in range(len(var_valid_y))]
            if var_room_spans is not None and len(var_valid_batch) > 2:
                var_valid_spans = [var_room_spans[int(var_room_idx)]
                                   for var_room_idx in var_valid_batch[2]]
            elif var_span is not None:
                var_valid_spans = var_span
            else:
                var_valid_spans = WIMANS_EXTENT_M
            var_metrics.update(ospa_position_metrics(
                var_valid_positions, var_true_positions, var_span=var_valid_spans))
        else:
            var_metrics["position_ospa_m"] = float("nan")
        var_metrics["position_ospa_cutoff_m"] = var_metrics.get(
            "position_ospa_cutoff_m", float("nan"))
        #
        # smooth every logged series before comparing epochs; the checkpoint is selected on the
        # smoothed balanced accuracy so the rare empty class counts as much as the crowded ones
        var_empty_threshold_log = _finite_or_nan(var_empty_threshold)
        var_ema_accuracy = _ema_update(var_ema_accuracy, var_metrics["accuracy"], var_ema_decay)
        var_ema_balanced = _ema_update(var_ema_balanced, var_metrics["balanced_accuracy"], var_ema_decay)
        var_ema_mae = _ema_update(var_ema_mae, var_metrics["mae"], var_ema_decay)
        var_ema_occ_acc = _ema_update(var_ema_occ_acc, var_metrics["occupancy_accuracy"], var_ema_decay)
        var_ema_occ_f1 = _ema_update(var_ema_occ_f1, var_metrics["occupancy_f1"], var_ema_decay)
        var_ema_threshold = _ema_update(var_ema_threshold, var_threshold, var_ema_decay)
        var_ema_empty_threshold = _ema_update(var_ema_empty_threshold, var_empty_threshold_log, var_ema_decay)
        var_peak_threshold_log = _finite_or_nan(var_peak_threshold)
        var_ema_peak_threshold = _ema_update(var_ema_peak_threshold, var_peak_threshold_log, var_ema_decay)
        var_ema_ospa = _ema_update(var_ema_ospa, var_metrics.get("position_ospa_m", float("nan")),
                                   var_ema_decay)
        wandb.log({
            "epoch": var_epoch,
            "train_loss": var_train_loss_mean,
            "valid_loss": var_valid_loss,
            "train_kd": var_train_kd_mean,
            "valid_kd": var_valid_kd_value,
            "valid_accuracy": var_metrics["accuracy"],
            "valid_balanced_accuracy": var_metrics["balanced_accuracy"],
            "valid_mae": var_metrics["mae"],
            "valid_occupancy_accuracy": var_metrics["occupancy_accuracy"],
            "valid_occupancy_f1": var_metrics["occupancy_f1"],
            "valid_occupancy_threshold": var_threshold,
            "valid_empty_threshold": var_empty_threshold_log,
            "valid_peak_threshold": var_peak_threshold_log,
            "valid_accuracy_smoothed": var_ema_accuracy,
            "valid_balanced_accuracy_smoothed": var_ema_balanced,
            "valid_mae_smoothed": var_ema_mae,
            "valid_occupancy_accuracy_smoothed": var_ema_occ_acc,
            "valid_occupancy_f1_smoothed": var_ema_occ_f1,
            "valid_occupancy_threshold_smoothed": var_ema_threshold,
            "valid_empty_threshold_smoothed": var_ema_empty_threshold,
            "valid_peak_threshold_smoothed": var_ema_peak_threshold,
            "valid_ospa_m": var_metrics.get("position_ospa_m", float("nan")),
            "valid_ospa_m_smoothed": var_ema_ospa,
            "learning_rate": optimizer.param_groups[0]["lr"],
        })
        print(f"Epoch {var_epoch}/{var_epochs} - %.3fs" % (time.time() - var_time_e0),
              f"- Loss {var_train_loss_mean:.6f}",
              f"- ValidLoss {var_valid_loss:.6f}",
              "- Valid Acc {:.4f}".format(var_metrics["accuracy"]),
              "- Valid Bal {:.4f}".format(var_metrics["balanced_accuracy"]),
              "- Valid MAE {:.4f}".format(var_metrics["mae"]),
              f"- Thr {var_threshold:.2f}",
              f"- EmptyThr {var_empty_threshold_log:.3f}",
              f"- PeakThr {var_peak_threshold_log:.4f}")
        
        # append the epoch to the history and rewrite the curves, so the run can be watched live
        var_history["epoch"].append(var_epoch)
        var_history["train_loss"].append(var_train_loss_mean)
        var_history["valid_loss"].append(var_valid_loss)
        var_history["train_kd"].append(var_train_kd_mean)
        var_history["valid_kd"].append(var_valid_kd_value)
        var_history["valid_accuracy"].append(var_metrics["accuracy"])
        var_history["valid_accuracy_smoothed"].append(var_ema_accuracy)
        var_history["valid_balanced_accuracy"].append(var_metrics["balanced_accuracy"])
        var_history["valid_balanced_accuracy_smoothed"].append(var_ema_balanced)
        var_history["valid_mae"].append(var_metrics["mae"])
        var_history["valid_mae_smoothed"].append(var_ema_mae)
        var_history["valid_occupancy_accuracy"].append(var_metrics["occupancy_accuracy"])
        var_history["valid_occupancy_accuracy_smoothed"].append(var_ema_occ_acc)
        var_history["valid_occupancy_f1"].append(var_metrics["occupancy_f1"])
        var_history["valid_occupancy_f1_smoothed"].append(var_ema_occ_f1)
        var_history["valid_occupancy_threshold"].append(var_threshold)
        var_history["valid_occupancy_threshold_smoothed"].append(var_ema_threshold)
        var_history["valid_empty_threshold"].append(var_empty_threshold_log)
        var_history["valid_empty_threshold_smoothed"].append(var_ema_empty_threshold)
        var_history["valid_peak_threshold"].append(var_peak_threshold_log)
        var_history["valid_peak_threshold_smoothed"].append(var_ema_peak_threshold)
        var_history["valid_ospa_m"].append(var_metrics.get("position_ospa_m", float("nan")))
        var_history["valid_ospa_m_smoothed"].append(var_ema_ospa)
        var_history["learning_rate"].append(optimizer.param_groups[0]["lr"])
        plot_training_curves(var_history, var_save_dir, var_tag)
        var_improved = False
        if var_is_localization:
            if var_ema_ospa is not None and var_ema_ospa < var_best_score:
                var_best_score = var_ema_ospa
                var_improved = True
        else:
            if (var_ema_balanced > var_best_score
                    or (var_ema_balanced == var_best_score and var_ema_mae < var_best_mae)):
                var_best_score = var_ema_balanced
                var_best_mae = var_ema_mae
                var_improved = True
        if var_improved:
            var_best_weight = copy.deepcopy(model.state_dict())
            var_epoch_saved = var_epoch
            var_counter = 0
        else:
            var_counter += 1
        if var_counter >= patience:
            print(f"Early stopping triggered at epoch {var_epoch}")
            break
    if var_best_weight is None:
        var_best_weight = copy.deepcopy(model.state_dict())
    print(f"Epoch that the model was saved {var_epoch_saved}")
    if var_is_localization:
        print(f"Best smoothed validation OSPA: {var_best_score:.6f} m")
    else:
        print(f"Best smoothed balanced count accuracy: {var_best_score:.6f}, smoothed count MAE: {var_best_mae:.6f}")
    return var_best_weight



def augment_csi(var_x):
    """
    [description]
    : on-the-fly CSI augmentation shared by the WiMANS density trainer and the H-WILD localization
      trainer. The encoder's LayerNorm removes a constant input scale, so the previous +0.1 noise was
      negligible against amplitudes around 60 and the gain was largely cancelled. Scale the noise to
      the signal and add a small temporal shift; keep the gain and channel dropout.
    : var_x: tensor (batch, time, features)
    : return: tensor, same shape
    """
    var_x = var_x + torch.randn_like(var_x) * (0.05 * var_x.detach().std())
    var_scale = torch.rand(var_x.size(0), 1, device=var_x.device) * 0.2 + 0.9
    var_x = var_x * var_scale.unsqueeze(-1)
    var_shift = int(torch.randint(-var_x.size(1) // 20, var_x.size(1) // 20 + 1, (1,)).item())
    if var_shift != 0:
        var_x = torch.roll(var_x, var_shift, dims=1)
        if var_shift > 0:
            var_x[:, :var_shift] = 0
        else:
            var_x[:, var_shift:] = 0
    var_x = var_x * torch.bernoulli(torch.ones_like(var_x) * 0.96)
    return var_x






def build_optimizer(var_parameters, var_preset):
    """
    [description]
    : build the training optimizer for the density-map model from preset["nn"]["optimizer"], so Adam
      and SGD can be compared from the config alone (e.g. --hp nn.optimizer=sgd). Both share the
      preset learning rate and weight decay; SGD additionally honours preset["nn"]["momentum"]
      (default 0.0, i.e. plain SGD).
    : var_parameters: iterable of parameters handed to the optimizer
    : var_preset: the preset dict
    : return: torch.optim.Optimizer
    """
    var_nn = var_preset["nn"]
    var_name = str(var_nn.get("optimizer", "adam")).lower()
    if var_name == "adam":
        return torch.optim.Adam(var_parameters,
                                lr=var_nn["lr"],
                                weight_decay=var_nn["weight_decay"])
    if var_name == "sgd":
        return torch.optim.SGD(var_parameters,
                               lr=var_nn["lr"],
                               weight_decay=var_nn["weight_decay"],
                               momentum=var_nn.get("momentum", 0.0))
    raise ValueError(f"unknown nn.optimizer {var_name!r}; expected 'adam' or 'sgd'")







def train_coord(model, optimizer, data_train_set, data_valid_set, var_batch_size, var_epochs, device,
                patience=150, var_save_dir=None, var_tag="coord", var_task="localization",
                var_span=None, var_room_spans=None):
    """
    [description]
    : train the coordinate head with the Hungarian set loss (shared with SetLocalizer). The count uses
      the same two-stage decision as the density head: an empty gate on the maximum objectness
      probability, then the number of queries whose objectness clears the stage-2 threshold. Both
      thresholds are resolved on the validation split each epoch (or pinned by
      preset["density"]["eval_threshold"] / ["empty_threshold"]), smoothed with an EMA, and the epoch's
      metric is computed with the smoothed values so a threshold re-fit on a small validation batch
      cannot make model selection track its jitter. The checkpoint is selected on the EMA-smoothed
      balanced count accuracy, so model selection tracks the reported locate-then-count rule.
    : data_train_set / data_valid_set: TensorDataset of (CSI, positions (K,2) normalized, mask (K,)
      [, room index]). With a room index and var_room_spans, each validation sample is scored with
      its own room's physical span.
    : return: best state dict
    """
    from src.models.set_localization import hungarian_set_loss
    from src.utils_density import (
        _ema_update,
        _finite_or_nan,
        _plot_coord_curves,
        coord_metrics,
        resolve_coord_count_decision,
        set_count_sampling_weights,
    )
    # Class balance, draw every count class equally often, without discarding data. To fix the empty-class imbalance.
    if preset["density"].get("balance_empty_class", False):
        var_sample_weights = set_count_sampling_weights(data_train_set)
        var_sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(var_sample_weights, dtype=torch.double),
            num_samples=len(data_train_set), replacement=True)
        var_train_loader = torch.utils.data.DataLoader(
            data_train_set, var_batch_size, sampler=var_sampler, pin_memory=True)
    else:
        var_train_loader = torch.utils.data.DataLoader(
            data_train_set, var_batch_size, shuffle=True, pin_memory=True)
    var_valid_loader = torch.utils.data.DataLoader(data_valid_set, len(data_valid_set))
    var_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=preset["nn"]["scheduler"]["num_warmup_epochs"] * len(var_train_loader),
        num_training_steps=var_epochs * len(var_train_loader),
        min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"])
    from src.data.localization_frame import WIMANS_EXTENT_M
    var_is_localization = var_task == "localization"
    var_best_score = np.inf if var_is_localization else -np.inf
    var_best_mae, var_best_weight, var_counter = np.inf, None, 0
    var_ema_bal, var_ema_mae, var_ema_decay = None, None, 0.3
    var_ema_ospa = None
    var_ema_threshold, var_ema_empty_threshold = None, None
    var_history = {var_key: [] for var_key in ("epoch", "train_loss", "valid_bal", "valid_bal_smoothed",
                                               "valid_mae", "valid_mae_smoothed", "valid_error_m",
                                               "valid_ospa_m", "valid_ospa_m_smoothed",
                                               "valid_threshold", "valid_threshold_smoothed",
                                               "valid_empty_threshold", "valid_empty_threshold_smoothed")}
    for var_epoch in range(var_epochs):
        model.train()
        var_loss_sum, var_batches = 0.0, 0
        for var_batch in var_train_loader:
            var_x, var_pos, var_mask = var_batch[0].to(device), var_batch[1].to(device), var_batch[2].to(device)
            var_xy, var_obj = model(augment_csi(var_x))
            var_loss = hungarian_set_loss(var_xy, var_obj, var_pos, var_mask)
            optimizer.zero_grad()
            var_loss.backward()
            optimizer.step()
            var_scheduler.step()
            var_loss_sum += float(var_loss.detach())
            var_batches += 1
        var_train_loss = var_loss_sum / max(1, var_batches)
        model.eval()
        with torch.no_grad():
            var_batch = next(iter(var_valid_loader))
            var_xy, var_obj = model(var_batch[0].to(device))
        var_true_count = var_batch[2].sum(axis=1).round().numpy()
        var_empty_threshold, var_threshold = resolve_coord_count_decision(
            var_obj.cpu().numpy(), var_true_count)
        # Smooth both thresholds: a threshold re-fit on a small validation batch every epoch jitters,
        # and the metric that selects the checkpoint must not chase that jitter. The epoch's metric is
        # computed with the smoothed values; the raw ones are still logged. _ema_update ignores the
        # degenerate +-inf empty-gate values (no empty or no occupied frame in the split).
        var_ema_threshold = _ema_update(var_ema_threshold, var_threshold, var_ema_decay)
        var_ema_empty_threshold = _ema_update(
            var_ema_empty_threshold, _finite_or_nan(var_empty_threshold), var_ema_decay)
        if var_room_spans is not None and len(var_batch) > 3:
            var_valid_spans = [var_room_spans[int(var_room_idx)] for var_room_idx in var_batch[3]]
        elif var_span is not None:
            var_valid_spans = var_span
        else:
            var_valid_spans = WIMANS_EXTENT_M
        var_metrics = coord_metrics(var_xy.cpu().numpy(), var_obj.cpu().numpy(),
                                    var_batch[1].numpy(), var_batch[2].numpy(),
                                    var_ema_threshold, var_ema_empty_threshold,
                                    var_span=var_valid_spans)
        var_ema_bal = _ema_update(var_ema_bal, var_metrics["balanced_accuracy"], var_ema_decay)
        var_ema_mae = _ema_update(var_ema_mae, var_metrics["mae"], var_ema_decay)
        var_ema_ospa = _ema_update(var_ema_ospa, var_metrics.get("position_ospa_m", float("nan")),
                                   var_ema_decay)
        var_empty_threshold_log = _finite_or_nan(var_empty_threshold)
        wandb.log({"epoch": var_epoch, "train_loss": var_train_loss,
                   "valid_position_ospa_m": var_metrics.get("position_ospa_m", float("nan")),
                   "valid_position_ospa_m_smoothed": var_ema_ospa,
                   "valid_balanced_accuracy": var_metrics["balanced_accuracy"],
                   "valid_balanced_accuracy_smoothed": var_ema_bal,
                   "valid_mae": var_metrics["mae"], "valid_mae_smoothed": var_ema_mae,
                   "valid_position_error_m": var_metrics["position_error_m"],
                   "valid_objectness_threshold": var_threshold,
                   "valid_objectness_threshold_smoothed": var_ema_threshold,
                   "valid_empty_threshold": var_empty_threshold_log,
                   "valid_empty_threshold_smoothed": var_ema_empty_threshold,
                   "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {var_epoch}/{var_epochs} - Loss %.4f - Valid Bal %.4f - Valid MAE %.4f - "
              "PosErr %.3f m - Thr %.2f (smooth %.2f) - EmptyThr %.3f (smooth %.3f)"
              % (var_train_loss, var_metrics["balanced_accuracy"], var_metrics["mae"],
                 var_metrics["position_error_m"], var_threshold, var_ema_threshold,
                 var_empty_threshold_log, var_ema_empty_threshold))
        var_history["epoch"].append(var_epoch)
        var_history["train_loss"].append(var_train_loss)
        var_history["valid_bal"].append(var_metrics["balanced_accuracy"])
        var_history["valid_bal_smoothed"].append(var_ema_bal)
        var_history["valid_mae"].append(var_metrics["mae"])
        var_history["valid_mae_smoothed"].append(var_ema_mae)
        var_history["valid_error_m"].append(var_metrics["position_error_m"])
        var_history["valid_ospa_m"].append(var_metrics.get("position_ospa_m", float("nan")))
        var_history["valid_ospa_m_smoothed"].append(var_ema_ospa)
        var_history["valid_threshold"].append(var_threshold)
        var_history["valid_threshold_smoothed"].append(var_ema_threshold)
        var_history["valid_empty_threshold"].append(var_empty_threshold_log)
        var_history["valid_empty_threshold_smoothed"].append(var_ema_empty_threshold)
        _plot_coord_curves(var_history, var_save_dir, var_tag)
        var_improved = False
        if var_is_localization:
            if var_ema_ospa is not None and var_ema_ospa < var_best_score:
                var_best_score = var_ema_ospa
                var_improved = True
        else:
            if (var_ema_bal > var_best_score
                    or (var_ema_bal == var_best_score and var_ema_mae < var_best_mae)):
                var_best_score, var_best_mae = var_ema_bal, var_ema_mae
                var_improved = True
        if var_improved:
            var_best_weight = copy.deepcopy(model.state_dict())
            var_counter = 0
        else:
            var_counter += 1
        if var_counter >= patience:
            print(f"Early stopping triggered at epoch {var_epoch}")
            break
    if var_best_weight is None:
        var_best_weight = copy.deepcopy(model.state_dict())
    if var_is_localization:
        print(f"Best smoothed validation OSPA: {var_best_score:.6f} m")
    else:
        print(f"Best smoothed balanced count accuracy: {var_best_score:.6f}, smoothed count MAE: {var_best_mae:.6f}")
    return var_best_weight

def train_set_localizer(model, optimizer, data_train_set, data_valid_set, var_batch_size, var_epochs,
                        device, var_span_bank, patience=60, var_save_dir=None, var_tag="training"):
    """
    [description]
    : train the set localizer. The objective is the Hungarian set loss; model selection tracks the
      EMA-smoothed validation set error in meters at a fixed objectness threshold of 0.5.
    : data_train_set / data_valid_set: TensorDataset of (CSI window, positions, mask, room index)
    : return: (best state dict, history dict)
    """
    var_train_loader = DataLoader(data_train_set, var_batch_size, shuffle=True, pin_memory=True)
    var_valid_loader = DataLoader(data_valid_set, len(data_valid_set))
    var_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=preset["nn"]["scheduler"]["num_warmup_epochs"] * len(var_train_loader),
        num_training_steps=var_epochs * len(var_train_loader),
        min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"])
    var_history = {var_key: [] for var_key in (
        "epoch", "train_loss", "valid_loss", "valid_error_m", "valid_error_m_smoothed",
        "valid_ospa_m", "valid_ospa_m_smoothed", "learning_rate")}
    var_best_score, var_best_weight, var_epoch_saved, var_counter = np.inf, None, 0, 0
    var_ema_error, var_ema_ospa, var_ema_decay = None, None, 0.3
    for var_epoch in range(var_epochs):
        var_time = time.time()
        model.train()
        var_loss_sum, var_batches = 0.0, 0
        for var_batch in var_train_loader:
            var_x = augment_csi(var_batch[0].to(device))
            var_pos, var_mask = var_batch[1].to(device), var_batch[2].to(device)
            var_xy, var_obj = model(var_x)
            var_loss = hungarian_set_loss(var_xy, var_obj, var_pos, var_mask)
            # Never apply a non-finite loss or gradient: one NaN step corrupts every weight and the
            # run cannot recover. Skip the batch instead.
            if torch.isfinite(var_loss):
                optimizer.zero_grad()
                var_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                var_grad_ok = all(torch.isfinite(var_param.grad).all()
                                  for var_param in model.parameters() if var_param.grad is not None)
                if var_grad_ok:
                    optimizer.step()
                    var_scheduler.step()
                    var_loss_sum += float(var_loss.detach())
                    var_batches += 1
                else:
                    optimizer.zero_grad(set_to_none=True)
        var_train_loss = var_loss_sum / max(1, var_batches)
        model.eval()
        with torch.no_grad():
            var_valid_batch = next(iter(var_valid_loader))
            var_valid_xy, var_valid_obj = model(var_valid_batch[0].to(device))
            var_valid_loss = float(hungarian_set_loss(
                var_valid_xy, var_valid_obj, var_valid_batch[1].to(device),
                var_valid_batch[2].to(device)).detach())
        var_span = var_span_bank[var_valid_batch[3]].numpy()
        var_metrics = set_localization_metrics(
            select_sets(var_valid_xy, var_valid_obj, 0.5),
            _true_sets(var_valid_batch[1], var_valid_batch[2]), var_span)
        var_ema_error = (var_metrics["mean_error_m"] if var_ema_error is None
                         else var_ema_decay * var_metrics["mean_error_m"] + (1 - var_ema_decay) * var_ema_error)
        var_ema_ospa = (var_metrics["ospa_m"] if var_ema_ospa is None
                        else var_ema_decay * var_metrics["ospa_m"] + (1 - var_ema_decay) * var_ema_ospa)
        wandb.log({"epoch": var_epoch, "train_loss": var_train_loss, "valid_loss": var_valid_loss,
                   "valid_error_m": var_metrics["mean_error_m"],
                   "valid_error_m_smoothed": var_ema_error,
                   "valid_ospa_m": var_metrics["ospa_m"],
                   "valid_ospa_m_smoothed": var_ema_ospa,
                   "valid_count_mae": var_metrics["count_mae"],
                   "valid_detection_f1": var_metrics["detection_f1"],
                   "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {var_epoch}/{var_epochs} - {time.time() - var_time:.2f}s",
              f"- Loss {var_train_loss:.6f}", 
              f"- ValidLoss {var_valid_loss:.6f}",
              "- ValidErr {:.4f} m".format(var_metrics["mean_error_m"]),
              "- CntMAE {:.3f}".format(var_metrics["count_mae"]),
              "- DetF1 {:.3f}".format(var_metrics["detection_f1"]), 
              f"- Smooth {var_ema_error:.4f} m")
        for var_key, var_value in (("epoch", var_epoch), ("train_loss", var_train_loss),
                                   ("valid_loss", var_valid_loss),
                                   ("valid_error_m", var_metrics["mean_error_m"]),
                                   ("valid_error_m_smoothed", var_ema_error),
                                   ("valid_ospa_m", var_metrics["ospa_m"]),
                                   ("valid_ospa_m_smoothed", var_ema_ospa),
                                   ("learning_rate", optimizer.param_groups[0]["lr"])):
            var_history[var_key].append(var_value)
        if var_save_dir is not None:
            _plot_curves(var_history, var_save_dir, var_tag)
        if var_ema_ospa < var_best_score:
            var_best_score, var_best_weight, var_epoch_saved, var_counter = \
                var_ema_ospa, copy.deepcopy(model.state_dict()), var_epoch, 0
        else:
            var_counter += 1
        if var_counter >= patience:
            print(f"Early stopping triggered at epoch {var_epoch}")
            break
    if var_best_weight is None:
        var_best_weight = copy.deepcopy(model.state_dict())
    print(f"Epoch that the model was saved {var_epoch_saved} - best smoothed OSPA {var_best_score:.4f} m")
    return var_best_weight, var_history
