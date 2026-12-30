"""
[file]          density_map.py
[description]   Group counting and localization from WiFi CSI via a continuous spatial density map.

                The model predicts a full H x W occupancy probability map over the shared,
                centered TX frame ([-16, 16] m on both axes; see src/data/localization_frame.py).
                Real WiMANS rooms render targets from their layout kernels; anywhere test rooms
                rasterize their continuous multi-user position sets with layout-free evaluation.

                The room's 5 WiMANS locations are still used, but only to render the Gaussian target
                during training and to read the per-location occupancy back off the predicted map at
                evaluation time. The reported count is that occupancy binarized at a calibrated
                threshold (or, in a room with no known locations, the number of map peaks), so count
                and "where" stay consistent by construction.

                The objective defaults to BCE on the map logits; pass var_loss_mode="dem" (or use
                density_map_dem.py) to regress the raw map with smooth L1 instead. Everything else is
                shared between the two objectives.

                This module holds the architecture and the three run_* entry points. The density
                helpers live in src/utils_density.py and the training loops in src/train.py.
"""

import gc
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from ptflops import get_model_complexity_info
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset

import wandb
from configs.preset import preset
from src.data.localization_frame import room_span_for
from src.models.bce_that import THAT
from src.models.checkpoints import save_coord_checkpoint
from src.models.losses.supervised_loss import OccupancyDistillationLoss
from src.models.modules.molecules import Backbone
from src.models.resnet1d import ResNet1D
from src.models.that_variance import build_thatv, parse_backbone
from src.train import build_optimizer, train_coord, train_density
from src.utils import select_device, visualize_model_performance
from src.utils_density import (
    _finite_or_nan,
    build_kernels,
    coord_metrics,
    coord_objectness_maxima,
    density_map_maxima,
    evaluate_count_rule,
    is_position_target,
    layout_free_calibration,
    normalized_to_meters,
    occupancy_to_position_batch,
    occupancy_to_positions,
    ospa_position_metrics,
    peak_normalized_kernels,
    position_error_metrics,
    render_position_targets,
    resolve_coord_count_decision,
    resolve_count_decision,
    sample_location_occupancy,
    save_density_checkpoint,
    visualize_coord_heatmap,
    visualize_density_map,
)

torch.set_float32_matmul_precision("high")


def _continuous_true_positions_m(var_y):
    """
    [description]
    : true positions in metres from a continuous (POS, MASK) label target, one (M, 2) array per
      sample, matching occupancy_to_positions' output for layout targets.
    """
    var_pos_norm = np.asarray(var_y[0], dtype=np.float32)
    var_mask = np.asarray(var_y[1], dtype=np.float32)
    return [normalized_to_meters(var_pos_norm[var_idx][var_mask[var_idx] > 0.5])
            for var_idx in range(len(var_pos_norm))]


def _constant_position_metrics(var_const_pred, var_true_positions, var_span):
    """
    [description]
    : score the constant-position baseline with both the legacy Hungarian metric and OSPA, so the
      constant has the same primary position metric as the model it is compared against.
    """
    var_pred_sets = [var_const_pred[var_i] for var_i in range(len(var_true_positions))]
    var_metrics = position_error_metrics(var_pred_sets, var_true_positions)
    var_metrics.update(ospa_position_metrics(var_pred_sets, var_true_positions, var_span=var_span))
    return var_metrics


class DensityMapNet(torch.nn.Module):
    """
    [description]
    : CSI backbone + a continuous density head. The head upsamples a seed feature into a full
      grid x grid occupancy probability map over the shared normalized frame, so it can place mass at
      any coordinate rather than only on a room's known locations. The fixed location kernels are kept
      only as a buffer, to render training targets and to read per-location occupancy back off the map.
      The decoder is deliberately small and regularised: a large decoder can satisfy the source-room
      loss by emitting that room's marginal map and ignoring the input, which does not transfer.
    : var_output_mode: "probability" applies a sigmoid to the head (the BCE objective operates on the
      logits); "raw" returns the head output untouched, which is what the DEM smooth-L1 objective
      regresses directly.
    """
    
    def __init__(self,
                 var_x_shape,
                 var_layout=None,
                 embedding_dim=100,
                 grid_size=32,
                 hidden_dim=None,
                 sigma=0.8,
                 dropout=None,
                 var_output_mode="probability"):

        super().__init__()
        if hidden_dim is None:
            hidden_dim = preset["density"].get("decoder_hidden", 64)
        if dropout is None:
            dropout = preset["density"].get("decoder_dropout", 0.1)
        var_backbone = preset["nn"].get("backbone", "default")
        var_is_thatv, _ = parse_backbone(var_backbone)
        # to use the cnn backbone, set the var_pool_backbone flag so that the forward pass sums over time to produce the right shape embedding. 
        if var_backbone == "cnn":
            self.backbone = Backbone(input_channels=var_x_shape[-1], output_channels=embedding_dim)
            self.var_pool_backbone = True
        elif var_backbone == "resnet1d":
            self.backbone = ResNet1D(var_num_features=var_x_shape[-1],
                                     var_embedding_dim=embedding_dim)
            self.var_pool_backbone = False
        else:
            self.backbone = (build_thatv(var_x_shape, [embedding_dim], var_backbone)
                             if var_is_thatv
                             else THAT(var_x_shape, [embedding_dim]))
            self.var_pool_backbone = False
        self.grid_size = grid_size
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.output_mode = var_output_mode
        #
        # The layout is optional: the WiMANS paths pass one to render and read their discrete
        # location kernels, while the H-WILD localization path predicts a free continuous map and
        # passes none, so no kernels are needed.
        if var_layout is not None:
            var_kernels, self.location_names = build_kernels(var_layout, grid_size, sigma)
            self.register_buffer("kernels", torch.from_numpy(var_kernels))
        else:
            self.location_names = []
            self.register_buffer("kernels", None)
        #
        # Seed the map at 4x4 and upsample by 2 until the requested grid resolution: 32 keeps the
        # original 4->8->16->32 decoder, while a larger search grid (64/128) adds real
        # ConvTranspose stages instead of merely bilinearly stretching a 32x32 head.
        self.decoder_fc = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim * 4 * 4),
            torch.nn.LeakyReLU(),
            torch.nn.Dropout(dropout),
        )
        var_decoder_layers = []
        var_current_size = 4
        var_stage = 0
        while var_current_size < max(int(grid_size), 32):
            var_in_channels = hidden_dim if var_stage == 0 else (32 if var_stage == 1 else 16)
            var_out_channels = 32 if var_stage == 0 else 16
            var_decoder_layers.append(
                torch.nn.ConvTranspose2d(var_in_channels, var_out_channels,
                                         kernel_size=4, stride=2, padding=1))
            var_decoder_layers.append(torch.nn.LeakyReLU())
            if var_stage == 0:
                var_decoder_layers.append(torch.nn.Dropout2d(dropout))
            var_current_size *= 2
            var_stage += 1
        var_decoder_layers.append(torch.nn.Conv2d(16, 1, kernel_size=3, padding=1))
        self.decoder_conv = torch.nn.Sequential(*var_decoder_layers)
       

    def forward(self, x):
        """
        [return]
        : density: (batch, grid, grid) predicted occupancy map. Under "probability" it is the sigmoid
          of the raw map; under "raw" it is the head output itself (the DEM regression target).
        : count: (batch,) integral of the density map (soft mass, not thresholded)
        : density_map: (batch, grid, grid) raw head output; the BCE objective is applied to this, and
          the DEM objective to `density`.
        """
        var_features = self.backbone(x)
        if self.var_pool_backbone:
            # CNN backbone: (B, N, D) token sequence -> (B, D) by summing over time
            var_features = var_features.sum(dim=1)
        var_seed = self.decoder_fc(var_features).view(-1, self.hidden_dim, 4, 4)
        var_density_map = self.decoder_conv(var_seed).squeeze(1)
        if var_density_map.shape[-1] != self.grid_size:
            var_density_map = F.interpolate(var_density_map.unsqueeze(1),
                                            size=(self.grid_size, self.grid_size),
                                            mode="bilinear", align_corners=False).squeeze(1)
        if self.output_mode == "raw":
            var_density = var_density_map
        else:
            var_density = torch.sigmoid(var_density_map)
        var_count = var_density.sum(dim=(1, 2))
        return var_density, var_count, var_density_map

def run_density_map(data_train_x,
                    data_train_y,
                    data_test_x,
                    data_test_y,
                    var_repeat=10, var_task="count", var_env="empty_room",
                    save_path="./visualizations/temp",
                    var_loss_mode="bce"):
    """
    [description]
    : run the density-map group-counting model. This is dispatched by scripts/run_main.py, so it
      follows the same call convention as run_AMAR_WO_RVQ:
          run_model(data_train_x, data_train_y, data_test_x, data_test_y,
                    var_repeat, var_task, var_env, save_path)
      Counting is read off the per-location occupancy with a validation-calibrated threshold.
    [parameter]
    : data_train_x: numpy array, CSI amplitude to train model
    : data_train_y: numpy array, occupancy targets of shape (N, num_locations) with 0/1 entries
    : data_test_x: numpy array, CSI amplitude to test model
    : data_test_y: numpy array, occupancy targets, same shape as data_train_y
    : var_repeat: int, number of repeated experiments
    : var_task: str, task name kept for interface compatibility (the model is always counting)
    : var_env: str, environment name used for the run name and to pick the location kernels
    : save_path: str, directory for the visualization
    : var_loss_mode: "bce" (default) or "dem" (smooth-L1 direct error minimization)
    : return: dict, averaged count and per-location occupancy metrics with SE
    """
    
    if (var_task == "localization" and preset["density"].get("head", "density") == "density"
            and preset["density"].get("count_rule", "layout_free") != "layout_free"):
        print("density_map localization: using density.count_rule='layout_free' for predicted positions")
        preset["density"]["count_rule"] = "layout_free"
    # coordinate-regression head: one head that directly predicts user locations and counts them
    if preset["density"].get("head", "density") == "coords":
        var_res = run_density_map_coords({var_env: (data_train_x, data_train_y)},
                                         {var_env: (data_test_x, data_test_y)},
                                         var_repeat=var_repeat, save_path=save_path,
                                         var_env=var_env, var_task=var_task)
        return var_res[var_env]
    var_output_mode = "raw" if var_loss_mode == "dem" else "probability"
    var_run_prefix = "DensityMapDEM" if var_loss_mode == "dem" else "DensityMap"
    data_train_y = np.asarray(data_train_y, dtype=np.float32)
    data_test_y = np.asarray(data_test_y, dtype=np.float32)
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    var_layout = preset["layouts"][var_env]
    var_count_rule = preset["density"].get("count_rule", "layout_free")

    # Constant-position baseline: the mean occupied training position, repeated the mean training
    # people count, is independent of the model and lets the same-room run be read against it.
    from src.models.dummy_model import DUMMYSet
    var_const_model = DUMMYSet.from_labels(
        occupancy_to_positions(data_train_y, var_layout),
        data_train_y.sum(axis=1).round().astype(int).tolist()).to(device)

    #
    # ============================================ Preprocess ============================================
    
    data_valid_x, data_test_x, data_valid_y, data_test_y = train_test_split(
        data_test_x, data_test_y, test_size=0.5, shuffle=True, random_state=39)
    data_valid_x = data_valid_x.reshape(data_valid_x.shape[0], data_valid_x.shape[1], -1)
    data_train_x = data_train_x.reshape(data_train_x.shape[0], data_train_x.shape[1], -1)
    data_test_x = data_test_x.reshape(data_test_x.shape[0], data_test_x.shape[1], -1)
    
    var_x_shape = data_train_x[0].shape
    var_grid_size = preset["density"]["grid_size"]
    
    data_train_set = TensorDataset(torch.from_numpy(data_train_x), torch.from_numpy(data_train_y))
    data_valid_set = TensorDataset(torch.from_numpy(data_valid_x), torch.from_numpy(data_valid_y))
    data_test_set = TensorDataset(torch.from_numpy(data_test_x), torch.from_numpy(data_test_y))


    # ========================================= Train & Evaluate =========================================

    result_per_class = []
    var_rep_metrics = []
    var_valid_rep_metrics = []
    
    var_macs, var_params = get_model_complexity_info(
        DensityMapNet(var_x_shape, var_layout, grid_size=var_grid_size,
                      var_output_mode=var_output_mode), var_x_shape, as_strings=False)
    print("Parameters:", var_params, "- FLOPs:", var_macs * 2)

    for var_r in range(var_repeat):

        print("Repeat", var_r)
        name_run = f"{var_run_prefix}{var_r}_" + "_".join(preset["data"]["environment"])
        wandb.init(project="density_map", name=name_run, config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        model_density = DensityMapNet(var_x_shape, var_layout,
                                      embedding_dim=100, grid_size=var_grid_size,
                                      var_output_mode=var_output_mode).to(device)
        optimizer = build_optimizer(model_density.parameters(), preset)
        
        var_time_0 = time.time()
        var_best_weight = train_density(model=model_density,
                                        optimizer=optimizer,
                                        data_train_set=data_train_set,
                                        data_valid_set=data_valid_set,
                                        var_batch_size=preset["nn"]["batch_size"],
                                        var_epochs=preset["nn"]["epoch"],
                                        device=device,
                                        var_save_dir=save_path, var_tag=f"train_r{var_r}",
                                        var_loss_mode=var_loss_mode,
                                        var_task=var_task, var_layout=var_layout,
                                        var_span=room_span_for(var_env))
        var_time_1 = time.time()


        # ---------------------------------------- Test ------------------------------------------
        
        model_density.load_state_dict(var_best_weight)
        model_density.eval()
        test_loader = torch.utils.data.DataLoader(data_test_set,
                                                  batch_size=preset["nn"]["batch_size"], shuffle=False)
        pred_density = []
        with torch.no_grad():
            for var_x, _ in test_loader:
                var_density, _, _ = model_density(var_x.to(device))
                pred_density.append(var_density.cpu())
        pred_density = torch.cat(pred_density, dim=0)
        pred_density = pred_density.numpy()
        var_time_2 = time.time()
        #
        # Calibrate the two-stage count decision on the validation split with the selected checkpoint,
        # so the test count uses the same rule that selected the epoch.
        with torch.no_grad():
            var_valid_density, _, _ = model_density(torch.from_numpy(data_valid_x).to(device))
            var_valid_occupancy = sample_location_occupancy(
                var_valid_density, model_density.kernels).cpu().numpy()
        var_empty_threshold, var_threshold = resolve_count_decision(
            var_valid_occupancy, data_valid_y.sum(axis=1).round(), density_map_maxima(var_valid_density))
        # layout-free count rule: calibrate the peak threshold and the per-person mass on the same
        # validation split, from the predicted maps alone
        if var_count_rule == "layout_free":
            var_peak_threshold, var_mass = layout_free_calibration(
                var_valid_density.cpu().numpy(), data_valid_y.sum(axis=1).round())
        else:
            var_peak_threshold, var_mass = None, None
        
        # render the ground-truth density from the occupancy targets with the same kernels
        with torch.no_grad():
            # the kernels are a registered buffer on `device`; the targets are numpy, so move the
            # kernels to CPU before the einsum
            var_kernels = peak_normalized_kernels(model_density.kernels.cpu())
            true_density = torch.einsum("bl,lhw->bhw", torch.from_numpy(data_test_y), var_kernels).numpy()
        #
        # -------------------------------------- Evaluate ----------------------------------------
        #
        var_count_metrics, var_extra = evaluate_count_rule(
            var_count_rule, pred_density, data_test_y, var_layout, model_density.kernels.cpu(),
            var_threshold, var_empty_threshold, var_peak_threshold, var_mass,
            var_span=room_span_for(var_env))
        var_occupancy = var_extra["occupancy"]
        var_const_pred = var_const_model(len(data_test_y)).cpu().numpy()
        var_const_metrics = _constant_position_metrics(
            var_const_pred, occupancy_to_positions(data_test_y, var_layout), room_span_for(var_env))
        
        # the identical decision scored on the validation split, so a pinned threshold can be chosen
        # on held-out data instead of on the split it is then reported on (scripts/sweep_density.sh).
        # Reported as valid_avg_* / se_valid_* alongside the test metrics.
        var_valid_metrics, _ = evaluate_count_rule(
            var_count_rule, var_valid_density.cpu().numpy(), data_valid_y, var_layout,
            model_density.kernels.cpu(), var_threshold, var_empty_threshold,
            var_peak_threshold, var_mass, var_span=room_span_for(var_env))
        
        var_empty_threshold_log = _finite_or_nan(var_empty_threshold)
        var_metric_logs = {}
        if "mass_accuracy" in var_count_metrics:
            var_metric_logs = {
                "mass_accuracy": var_count_metrics["mass_accuracy"],
                "mass_balanced_accuracy": var_count_metrics["mass_balanced_accuracy"],
                "mass_mae": var_count_metrics["mass_mae"],
                "position_error_m": var_count_metrics["position_error_m"],
                "position_miss_rate": var_count_metrics["position_miss_rate"],
                "position_false_positive_rate": var_count_metrics["position_false_positive_rate"],
                "peak_threshold": var_peak_threshold,
                "per_person_mass": var_mass,
            }
        wandb.log({
            "repeat": var_r,
            "train_time": var_time_1 - var_time_0,
            "test_time": var_time_2 - var_time_1,
            "accuracy": var_count_metrics["accuracy"],
            "balanced_accuracy": var_count_metrics["balanced_accuracy"],
            "mae": var_count_metrics["mae"],
            "occupancy_accuracy": var_count_metrics["occupancy_accuracy"],
            "occupancy_f1": var_count_metrics["occupancy_f1"],
            "occupancy_threshold": var_threshold,
            "empty_threshold": var_empty_threshold_log,
            **var_metric_logs,
        }, step=var_r + 100000)
        
        print("  COUNT: Acc {:.4f} - Bal {:.4f} - MAE {:.4f} - Occupancy Acc {:.4f} - Occupancy F1 {:.4f} - "
              "Thr {:.2f} - EmptyThr {:.3f}".format(var_count_metrics["accuracy"], var_count_metrics["balanced_accuracy"],
                 var_count_metrics["mae"], var_count_metrics["occupancy_accuracy"],
                 var_count_metrics["occupancy_f1"], var_threshold, var_empty_threshold_log))
        if "mass_accuracy" in var_count_metrics:
            print("  LAYOUT-FREE: peaks Acc {:.4f} | mass Acc {:.4f} - mass MAE {:.4f} | "
                  "position err {:.3f} m (miss {:.3f}, fp {:.3f}) | peakThr {:.4f} - mass/person {:.3f}".format(var_count_metrics["accuracy"], var_count_metrics["mass_accuracy"],
                     var_count_metrics["mass_mae"], var_count_metrics["position_error_m"],
                     var_count_metrics["position_miss_rate"],
                     var_count_metrics["position_false_positive_rate"],
                     var_peak_threshold, var_mass))
        
        if var_r == var_repeat - 1:
            var_peak_floor = var_peak_threshold if var_count_rule == "layout_free" else var_threshold
            var_fig_path = visualize_density_map(true_density, pred_density, save_path,
                                                 var_threshold_frac=preset["density"]["peak_threshold"],
                                                 var_tag=var_env,
                                                 var_layout=var_layout, var_true_occupancy=data_test_y,
                                                 var_peak_floor=var_peak_floor,
                                                 var_pred_peak_counts=var_extra.get("peak_counts"),
                                                 var_pred_mass_counts=var_extra.get("mass_counts"))
            # the standard per-location performance figures, on the binarized occupancy
            visualize_model_performance(var_occupancy, data_test_y, save_dir=save_path,
                                        var_mode="occupancy", var_threshold=var_threshold)
            # keep the last repeat's weights so a live capture can be run through the model
            save_density_checkpoint(model_density, var_x_shape, var_env, save_path)
            print(f"  Figure saved to {var_fig_path}")
        
        # carry the decision the metrics were produced under, so the report can print it: all four
        # values are derived (calibrated or pinned), so a metric is only reproducible with them
        var_rep_metrics.append({**var_count_metrics,
                                "threshold": float(var_threshold),
                                "empty_threshold": var_empty_threshold_log,
                                "peak_threshold": _finite_or_nan(var_peak_threshold),
                                "per_person_mass": _finite_or_nan(var_mass),
                                "const_count": float(var_const_model.count),
                                "const_position_error_m": var_const_metrics["position_error_m"],
                                "const_position_ospa_m": var_const_metrics["position_ospa_m"],
                                "const_position_ospa_cutoff_m":
                                    var_const_metrics["position_ospa_cutoff_m"]})
        var_valid_rep_metrics.append(var_valid_metrics)
        result_per_class.append(var_count_metrics["per_class_accuracy"])
        
        if var_r != var_repeat - 1:
            del model_density, optimizer, test_loader, pred_density, var_occupancy, true_density
            torch.cuda.empty_cache()
            gc.collect()

    
    # -------------------------------------- Aggregate ----------------------------------------
    
    var_num_classes = preset["nn"]["num_count_classes"]

    def mean_se(var_values):
        var_values = np.array(var_values)
        return (float(var_values.mean()),
                float(var_values.std(ddof=1) / np.sqrt(len(var_values))) if len(var_values) > 1 else 0.0)

    # every numeric metric of the chosen rule, so layout-free adds its mass and position metrics
    var_metric_names = ["accuracy", "balanced_accuracy", "mae",
                        "mass_accuracy", "mass_balanced_accuracy", "mass_mae",
                        "position_error_m", "position_ospa_m", "position_ospa_cutoff_m",
                        "position_miss_rate", "position_false_positive_rate",
                        "const_count", "const_position_error_m", "const_position_ospa_m",
                        "const_position_ospa_cutoff_m",
                        "occupancy_accuracy", "occupancy_f1"]
    results = {}
    for var_name in var_metric_names:
        if all(var_name in var_rep for var_rep in var_rep_metrics):
            var_mean, var_se = mean_se([var_rep[var_name] for var_rep in var_rep_metrics])
            results[f"avg_{var_name}"] = var_mean
            results[f"se_{var_name}"] = var_se
        # the same aggregation on the validation split, under the valid_ prefix
        if all(var_name in var_rep for var_rep in var_valid_rep_metrics):
            var_mean, var_se = mean_se([var_rep[var_name] for var_rep in var_valid_rep_metrics])
            results[f"valid_avg_{var_name}"] = var_mean
            results[f"se_valid_{var_name}"] = var_se
    # the decision every metric above was produced under (mean over repeats)
    for var_key in ("threshold", "empty_threshold", "peak_threshold", "per_person_mass"):
        var_values = np.array([var_rep.get(var_key, np.nan) for var_rep in var_rep_metrics], dtype=float)
        results[f"avg_{var_key}"] = (float(np.nanmean(var_values))
                                     if np.isfinite(var_values).any() else float("nan"))
    results["per_class_accuracy"] = {
        var_class: float(np.mean([var_rep[var_class] for var_rep in result_per_class]))
        for var_class in range(var_num_classes)
    }
    if all("mass_per_class_accuracy" in var_rep for var_rep in var_rep_metrics):
        results["mass_per_class_accuracy"] = {
            var_class: float(np.mean([var_rep["mass_per_class_accuracy"][var_class]
                                      for var_rep in var_rep_metrics]))
            for var_class in range(var_num_classes)
        }
    
    wandb.log({f"avg_{var_name}": results[f"avg_{var_name}"] for var_name in
               ("accuracy", "balanced_accuracy", "mae", "occupancy_accuracy", "occupancy_f1")})
    wandb.finish()
    
    return results


# ------------------------------------ cross-domain runner ------------------------------------- #

def run_density_map_cross_domain(train_sets_by_env,
                                 test_sets_by_env,
                                 var_repeat=10, var_task="count",
                                 save_path="./visualizations/temp",
                                 var_loss_mode="bce"):
    """
    [description]
    : cross-domain run of the density-map group-counting model. Trains on every room in
      train_sets_by_env and evaluates on every room in test_sets_by_env. Pass a single training room
      for the old one-room protocol, or two training rooms for leave-one-room-out (train on two, test
      on the third), which is what stops the decoder from memorising one room's spatial layout.
      Each training room contributes its own 90/10 split, so model selection and the occupancy
      threshold are anchored on a validation split that covers every training room; the test rooms
      contribute no labels at all.
    [parameter]
    : train_sets_by_env: dict, env name -> (CSI amplitude, occupancy targets) of a training room
    : test_sets_by_env: dict, env name -> (CSI amplitude, occupancy targets) of a held-out room,
      or (CSI amplitude, (POS, MASK)) for a continuous-target anywhere test room
    : var_repeat: int, number of repeated experiments
    : var_task: str, task name kept for interface compatibility (the model is always counting)
    : save_path: str, directory for the per-room visualizations
    : var_loss_mode: "bce" (default) or "dem" (smooth-L1 direct error minimization)
    : return: dict, env name -> averaged count and per-location occupancy metrics with SE
    """
    if (var_task == "localization" and preset["density"].get("head", "density") == "density"
            and preset["density"].get("count_rule", "layout_free") != "layout_free"):
        print("density_map localization: using density.count_rule='layout_free' for predicted positions")
        preset["density"]["count_rule"] = "layout_free"
    # coordinate-regression head: one head that directly predicts user locations and counts them
    if preset["density"].get("head", "density") == "coords":
        return run_density_map_coords(train_sets_by_env, test_sets_by_env,
                                      var_repeat=var_repeat, save_path=save_path,
                                      var_task=var_task)
    var_output_mode = "raw" if var_loss_mode == "dem" else "probability"
    var_run_prefix = "DensityMapCDDEM" if var_loss_mode == "dem" else "DensityMapCD"
    device = select_device()
    print(f"Using device: {device}")
    for var_env_name in list(test_sets_by_env):
        var_x_env, var_y_env = test_sets_by_env[var_env_name]
        if not is_position_target(var_y_env):
            test_sets_by_env[var_env_name] = (
                var_x_env, np.asarray(var_y_env, dtype=np.float32))
    for var_env_name, (_, var_y_train) in train_sets_by_env.items():
        if is_position_target(var_y_train):
            raise ValueError(
                f"density heads support the anywhere position-set source only as a test room; "
                f"training room {var_env_name!r} needs a real WiMANS layout")
    var_train_envs = list(train_sets_by_env)
    var_layout = preset["layouts"][var_train_envs[0]]
    var_count_rule = preset["density"].get("count_rule", "layout_free")
    var_grid_size = preset["density"]["grid_size"]
    var_sigma = preset["density"]["sigma"]
    
    # Constant-position baseline: the mean occupied position over the training rooms, in the shared
    # TX-anchored frame (meters). It is model-independent -- a function of the training rooms' layouts
    # and labels alone -- so it can be printed next to any configuration's Position Error (m). A model
    # whose cross-domain position error matches it has not learned a transferable mapping; it is the
    # reference the report must carry (mirrors src/models/room_density.run_room_density_cross_domain).
    var_train_positions, var_train_counts = [], []
    for var_env_name, (_, var_y_train) in train_sets_by_env.items():
        var_y_train = np.asarray(var_y_train)
        var_train_positions.extend(occupancy_to_positions(var_y_train, preset["layouts"][var_env_name]))
        # one count per training frame: people are not observable in the occupancy vector when two
        # share a location, so this is the same distinct-occupied-cell count the metrics score
        var_train_counts.extend(
            var_y_train.sum(axis=tuple(range(1, var_y_train.ndim))).round().astype(int).tolist())
    from src.models.dummy_model import DUMMYSet
    var_const_model = DUMMYSet.from_labels(var_train_positions, var_train_counts).to(device)
    #
    # one unit-mass kernel bank per training room; each sample is rendered and read out with its own
    # room's kernels, which is what lets several rooms share one model
    var_kernel_bank = torch.stack([
        torch.from_numpy(build_kernels(preset["layouts"][var_env_name], var_grid_size, var_sigma)[0])
        for var_env_name in var_train_envs]).to(device)
    var_room_index = {var_env_name: var_idx for var_idx, var_env_name in enumerate(var_train_envs)}

    # ============================================ Preprocess ============================================
    # Each training room keeps its CSI in place: torch.from_numpy shares the buffer and the 90/10
    # split is a Subset over indices, so a multi-room run costs no extra CSI memory beyond the rooms
    # themselves (concatenating the arrays would copy several GB per room and OOM the node).
    var_train_datasets, var_valid_datasets = [], []
    var_valid_x, var_valid_y, var_valid_room = [], [], []
    for var_env_name in var_train_envs:
        var_x_env, var_y_env = train_sets_by_env[var_env_name]
        var_y_env = np.asarray(var_y_env, dtype=np.float32)
        var_x_env = np.asarray(var_x_env).reshape(var_x_env.shape[0], var_x_env.shape[1], -1)
        var_room_env = np.full(var_x_env.shape[0], var_room_index[var_env_name], dtype=np.int64)
        var_dataset = TensorDataset(torch.from_numpy(var_x_env), torch.from_numpy(var_y_env),
                                    torch.from_numpy(var_room_env))
        var_perm = np.random.RandomState(39).permutation(len(var_dataset))
        var_num_valid = max(1, round(0.1 * len(var_dataset)))
        var_valid_idx = np.sort(var_perm[:var_num_valid])
        var_train_idx = np.sort(var_perm[var_num_valid:])
        var_train_datasets.append(torch.utils.data.Subset(var_dataset, var_train_idx.tolist()))
        var_valid_datasets.append(torch.utils.data.Subset(var_dataset, var_valid_idx.tolist()))
        # only the 10% validation slice is copied; it anchors selection and the threshold
        var_valid_x.append(var_x_env[var_valid_idx])
        var_valid_y.append(var_y_env[var_valid_idx])
        var_valid_room.append(var_room_env[var_valid_idx])
    data_train_set = torch.utils.data.ConcatDataset(var_train_datasets)
    data_valid_set = torch.utils.data.ConcatDataset(var_valid_datasets)
    var_valid_x = np.concatenate(var_valid_x)
    var_valid_y = np.concatenate(var_valid_y)
    var_valid_room = np.concatenate(var_valid_room)
    var_x_shape = tuple(var_train_datasets[0].dataset.tensors[0].shape[1:])
    print(f"Training rooms: {var_train_envs} ({len(data_train_set)} train / "
          f"{len(data_valid_set)} valid) | Test rooms: {list(test_sets_by_env)}")
    var_macs, var_params = get_model_complexity_info(
        DensityMapNet(var_x_shape, var_layout, grid_size=var_grid_size,
                      var_output_mode=var_output_mode), var_x_shape, as_strings=False)
    print("Parameters:", var_params, "- FLOPs:", var_macs * 2)

    # ========================================= Train & Evaluate =========================================
    env_rep_metrics = {}
    env_last_density = {}
    env_last_occupancy = {}
    for var_r in range(var_repeat):
        print("Repeat", var_r)
        name_run = f"{var_run_prefix}{var_r}_" + "_".join(var_train_envs)
        wandb.init(project="density_map_cross_domain", name=name_run, config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        model_density = DensityMapNet(var_x_shape, var_layout,
                                      embedding_dim=100, grid_size=var_grid_size,
                                      var_output_mode=var_output_mode).to(device)
        optimizer = build_optimizer(model_density.parameters(), preset)
        var_best_weight = train_density(model=model_density,
                                        optimizer=optimizer,
                                        data_train_set=data_train_set,
                                        data_valid_set=data_valid_set,
                                        var_batch_size=preset["nn"]["batch_size"],
                                        var_epochs=preset["nn"]["epoch"],
                                        device=device,
                                        var_kernel_bank=var_kernel_bank,
                                        var_save_dir=save_path, var_tag=f"train_r{var_r}",
                                        var_loss_mode=var_loss_mode,
                                        var_task=var_task,
                                        var_room_layouts=[preset["layouts"][var_env_name]
                                                          for var_env_name in var_train_envs],
                                        var_room_spans=[room_span_for(var_env_name)
                                                        for var_env_name in var_train_envs])
        model_density.load_state_dict(var_best_weight)
        model_density.eval()
        
        # two-stage count decision from the training rooms' validation split
        with torch.no_grad():
            var_valid_density, _, _ = model_density(torch.from_numpy(var_valid_x).to(device))
            var_valid_occupancy = sample_location_occupancy(
                var_valid_density,
                var_kernel_bank[torch.from_numpy(var_valid_room).to(var_kernel_bank.device)]).cpu().numpy()
        var_empty_threshold, var_threshold = resolve_count_decision(
            var_valid_occupancy, var_valid_y.sum(axis=1).round(), density_map_maxima(var_valid_density))
        # layout-free count rule: calibrate the peak threshold and the per-person mass on the training
        # rooms' validation split, from the predicted maps alone. A continuous test target has no
        # layout/template, so it always needs this calibration even when the preset requests template.
        var_has_position_test = any(is_position_target(var_y_env)
                                   for _, var_y_env in test_sets_by_env.values())
        if var_count_rule == "layout_free" or var_has_position_test:
            var_peak_threshold, var_mass = layout_free_calibration(
                var_valid_density.cpu().numpy(), var_valid_y.sum(axis=1).round())
        else:
            var_peak_threshold, var_mass = None, None
        var_empty_threshold_log = _finite_or_nan(var_empty_threshold)
        
        # -------------------------------------- Test per room ----------------------------------------
        
        for var_env_name, (var_x_env, var_y_env) in test_sets_by_env.items():
            var_is_positions = is_position_target(var_y_env)
            var_x_env = var_x_env.reshape(var_x_env.shape[0], var_x_env.shape[1], -1)
            var_layout_test = None if var_is_positions else preset["layouts"][var_env_name]
            if var_is_positions:
                # anywhere: rasterize the continuous user positions directly and keep the map
                # target/labels purely layout-free (no template rule, no occupancy readout)
                var_test_kernels = None
                true_density = render_position_targets(
                    var_y_env[0], var_y_env[1], var_grid_size, var_sigma)
                var_true_positions = _continuous_true_positions_m(var_y_env)
            else:
                # render the maps with the real room's own layout kernels
                var_test_kernels = torch.from_numpy(
                    build_kernels(preset["layouts"][var_env_name], var_grid_size, var_sigma)[0])
                true_density = torch.einsum(
                    "bl,lhw->bhw", torch.from_numpy(var_y_env),
                    peak_normalized_kernels(var_test_kernels)).numpy()
                var_true_positions = occupancy_to_positions(var_y_env,
                                                             preset["layouts"][var_env_name])
            env_loader = torch.utils.data.DataLoader(
                TensorDataset(torch.from_numpy(var_x_env)),
                batch_size=preset["nn"]["batch_size"], shuffle=False)
            var_density_pred = []
            with torch.no_grad():
                for (var_x,) in env_loader:
                    var_density, _, _ = model_density(var_x.to(device))
                    var_density_pred.append(var_density.cpu())
            pred_density = torch.cat(var_density_pred, dim=0).numpy()
            var_count_metrics, var_extra = evaluate_count_rule(
                "layout_free" if var_is_positions else var_count_rule,
                pred_density, var_y_env, var_layout_test, var_test_kernels,
                var_threshold, var_empty_threshold, var_peak_threshold, var_mass,
                var_span=room_span_for(var_env_name))
            var_occupancy = var_extra["occupancy"]
            var_num_test = (len(var_y_env[0]) if var_is_positions else len(var_y_env))
            var_const_pred = var_const_model(var_num_test).cpu().numpy()
            var_const_metrics = _constant_position_metrics(
                var_const_pred, var_true_positions, room_span_for(var_env_name))
            var_rep = {**var_count_metrics, "threshold": var_threshold,
                       "empty_threshold": var_empty_threshold_log,
                       "peak_threshold": _finite_or_nan(var_peak_threshold),
                       "per_person_mass": _finite_or_nan(var_mass),
                       "const_count": float(var_const_model.count),
                       "const_position_error_m": var_const_metrics["position_error_m"],
                       "const_position_ospa_m": var_const_metrics["position_ospa_m"],
                       "const_position_ospa_cutoff_m":
                           var_const_metrics["position_ospa_cutoff_m"]}
            env_rep_metrics.setdefault(var_env_name, []).append(var_rep)
            env_last_density[var_env_name] = (true_density, pred_density)
            env_last_occupancy[var_env_name] = (var_occupancy, var_threshold, var_y_env, var_extra)
            var_metric_logs = {}
            if "mass_accuracy" in var_count_metrics:
                var_metric_logs = {
                    f"test_results_per_env/{var_env_name}/{var_name}": var_count_metrics[var_name]
                    for var_name in ("mass_accuracy", "mass_balanced_accuracy", "mass_mae",
                                     "position_error_m", "position_miss_rate",
                                     "position_false_positive_rate")}
            wandb.log({
                f"test_results_per_env/{var_env_name}/accuracy": var_count_metrics["accuracy"],
                f"test_results_per_env/{var_env_name}/balanced_accuracy": var_count_metrics["balanced_accuracy"],
                f"test_results_per_env/{var_env_name}/mae": var_count_metrics["mae"],
                f"test_results_per_env/{var_env_name}/occupancy_accuracy": var_count_metrics["occupancy_accuracy"],
                f"test_results_per_env/{var_env_name}/occupancy_f1": var_count_metrics["occupancy_f1"],
                f"test_results_per_env/{var_env_name}/empty_threshold": var_empty_threshold_log,
                **var_metric_logs,
            }, step=var_r + 100000)
            print(f"  [{var_env_name}] COUNT Acc {var_count_metrics['accuracy']:.4f} - "
                  f"Bal {var_count_metrics['balanced_accuracy']:.4f} - "
                  f"MAE {var_count_metrics['mae']:.4f} - "
                  f"Occ Acc {var_count_metrics['occupancy_accuracy']:.4f} - "
                  f"Occ F1 {var_count_metrics['occupancy_f1']:.4f} "
                  f"(Thr {var_threshold:.2f}, EmptyThr {var_empty_threshold_log:.3f})")
            if "mass_accuracy" in var_count_metrics:
                print(f"  [{var_env_name}] LAYOUT-FREE mass Acc {var_count_metrics['mass_accuracy']:.4f} - "
                      f"mass MAE {var_count_metrics['mass_mae']:.4f} - "
                      f"position err {var_count_metrics['position_error_m']:.3f} m "
                      f"(miss {var_count_metrics['position_miss_rate']:.3f}, "
                      f"fp {var_count_metrics['position_false_positive_rate']:.3f})")
        if var_r != var_repeat - 1:
            del model_density, optimizer
            torch.cuda.empty_cache()
            gc.collect()
        else:
            # keep the last repeat's weights so a live capture can be run through the model
            save_density_checkpoint(model_density, var_x_shape, var_train_envs[0], save_path)

    
    # -------------------------------------- Aggregate per room ----------------------------------------
    
    var_num_classes = preset["nn"]["num_count_classes"]
    var_metric_names = ("accuracy", "balanced_accuracy", "mae",
                        "mass_accuracy", "mass_balanced_accuracy", "mass_mae",
                        "position_error_m", "position_ospa_m", "position_ospa_cutoff_m",
                        "position_miss_rate", "position_false_positive_rate",
                        "const_position_error_m", "const_position_ospa_m",
                        "const_position_ospa_cutoff_m", "const_count",
                        "occupancy_accuracy", "occupancy_f1")
    results = {}
    for var_env_name, var_rep_list in env_rep_metrics.items():
        var_env_result = {}
        for var_name in var_metric_names:
            if not all(var_name in var_rep for var_rep in var_rep_list):
                continue
            var_arr = np.array([var_rep[var_name] for var_rep in var_rep_list])
            var_env_result[f"avg_{var_name}"] = float(var_arr.mean())
            var_std = float(var_arr.std(ddof=1)) if len(var_arr) > 1 else 0.0
            var_env_result[f"std_{var_name}"] = var_std
            var_env_result[f"se_{var_name}"] = var_std / np.sqrt(len(var_arr)) if len(var_arr) > 1 else 0.0
        var_env_result["avg_threshold"] = float(np.mean([var_rep["threshold"] for var_rep in var_rep_list]))
        var_empty_values = np.array([var_rep["empty_threshold"] for var_rep in var_rep_list])
        var_env_result["avg_empty_threshold"] = (float(np.nanmean(var_empty_values))
                                                 if np.isfinite(var_empty_values).any() else float("nan"))
        # the layout-free peak rule is derived too: record it next to the metrics it produced
        for var_key in ("peak_threshold", "per_person_mass"):
            var_values = np.array([var_rep[var_key] for var_rep in var_rep_list], dtype=float)
            var_env_result[f"avg_{var_key}"] = (float(np.nanmean(var_values))
                                                if np.isfinite(var_values).any() else float("nan"))
        var_env_result["per_class_accuracy"] = {
            var_class: float(np.mean([var_rep["per_class_accuracy"][var_class] for var_rep in var_rep_list]))
            for var_class in range(var_num_classes)
        }
        if all("mass_per_class_accuracy" in var_rep for var_rep in var_rep_list):
            var_env_result["mass_per_class_accuracy"] = {
                var_class: float(np.mean([var_rep["mass_per_class_accuracy"][var_class]
                                          for var_rep in var_rep_list]))
                for var_class in range(var_num_classes)
            }
        results[var_env_name] = var_env_result
        var_true_density, var_pred_density = env_last_density[var_env_name]
        var_occupancy_last, var_threshold_last, var_y_last, var_extra_last = env_last_occupancy[var_env_name]
        var_is_positions_last = is_position_target(var_y_last)
        var_peak_floor_last = (var_peak_threshold
                               if var_count_rule == "layout_free" or var_is_positions_last
                               else var_threshold_last)
        visualize_density_map(var_true_density, var_pred_density,
                              os.path.join(save_path, var_env_name),
                              var_threshold_frac=preset["density"]["peak_threshold"],
                              var_tag=var_env_name,
                              var_layout=None if var_is_positions_last else preset["layouts"][var_env_name],
                              var_true_occupancy=None if var_is_positions_last else var_y_last,
                              var_peak_floor=var_peak_floor_last,
                              var_pred_peak_counts=var_extra_last.get("peak_counts"),
                              var_pred_mass_counts=var_extra_last.get("mass_counts"))
        # the standard per-location performance figures, on the binarized occupancy of the last repeat;
        # continuous-position test rooms have no discrete occupancy/layout to visualize
        if not var_is_positions_last and var_occupancy_last is not None:
            visualize_model_performance(var_occupancy_last, var_y_last,
                                        save_dir=os.path.join(save_path, var_env_name),
                                        var_mode="occupancy", var_threshold=var_threshold_last)
        print(f"\n[{var_env_name}] avg over {var_repeat} repeats: "
              f"Accuracy {var_env_result['avg_accuracy']:.4f} ± {var_env_result['se_accuracy']:.4f} | "
              f"Balanced {var_env_result['avg_balanced_accuracy']:.4f} ± {var_env_result['se_balanced_accuracy']:.4f} | "
              f"MAE {var_env_result['avg_mae']:.4f} ± {var_env_result['se_mae']:.4f} | "
              f"Occ Acc {var_env_result['avg_occupancy_accuracy']:.4f} ± {var_env_result['se_occupancy_accuracy']:.4f} | "
              f"Occ F1 {var_env_result['avg_occupancy_f1']:.4f} ± {var_env_result['se_occupancy_f1']:.4f}")
    wandb.finish()
    return results

# ------------------------------------- few-shot runner --------------------------------------- #

def run_density_map_few_shot(train_sets_by_env, pool_sets_by_env,
                             var_few_shot_ratio=0.05,
                             var_kd_weight=1.0,
                             var_kd_temperature=1.0,
                             var_teacher_epochs=None,
                             var_student_epochs=None,
                             var_compile=True,
                             var_repeat=3, var_task="count",
                             save_path="./visualizations/temp",
                             var_loss_mode="bce",
                             var_support_rooms=None, var_query_rooms=None, var_seed=39):
    """
    [description]
    : Multi-room few-shot knowledge distillation for the density-map group-counting model, following
      the same convention as src/models/room_localization.run_few_shot_localization and
      src/models/AMAR_WO_RVQ.run_AMAR_WO_RVQ_few_shot.
        teacher -- DensityMapNet trained on every room in train_sets_by_env, then frozen.
        student -- warm-started settings follow the same KD path: trained on a small fraction of the
                   support rooms in pool_sets_by_env with the supervised occupancy loss plus
                   kd_weight * OccupancyDistillationLoss against the frozen teacher.
        test    -- the query rooms' frames that are neither support nor student validation.
      The support / validation / query split is computed here from room names and
      var_few_shot_ratio; callers pass room dictionaries, not precomputed global index arrays.
    : train_sets_by_env: dict, teacher room -> (CSI amplitude, occupancy targets)
    : pool_sets_by_env: dict, target room -> (CSI amplitude, occupancy targets). It is the support +
      query pool; rooms not named in var_query_rooms are used only for support.
    : var_support_rooms: pool room names that may supply the few-shot support and student validation
      frames. None (default) uses var_query_rooms.
    : var_query_rooms: pool room names that are scored. None (default) uses every pool room. Support
      and validation frames are removed from the query set.
    : var_few_shot_ratio: fraction of the support rooms' frames used to fine-tune the student
    : var_kd_weight: weight of the distillation term (0 = supervised few-shot only)
    : var_kd_temperature: temperature of the distillation soft targets
    : var_teacher_epochs / var_student_epochs: default preset["nn"]["epoch"]
    : var_compile: torch.compile the backbones of both models
    : var_repeat: number of repeated experiments
    : save_path: directory for the per-room visualizations
    : var_loss_mode: "bce" (default) or "dem" (smooth-L1 direct error minimization)
    : var_seed: seed of the support / validation / query split
    : return: dict, per-query-environment averaged count and occupancy metrics with SE
    """
    if (var_task == "localization" and preset["density"].get("head", "density") == "density"
            and preset["density"].get("count_rule", "layout_free") != "layout_free"):
        print("density_map localization: using density.count_rule='layout_free' for predicted positions")
        preset["density"]["count_rule"] = "layout_free"
    var_output_mode = "raw" if var_loss_mode == "dem" else "probability"
    var_run_prefix = "DensityMapFewShotDEM" if var_loss_mode == "dem" else "DensityMapFewShot"
    device = select_device()
    print(f"Using device: {device}")

    if var_teacher_epochs is None:
        var_teacher_epochs = preset["nn"]["epoch"]
    if var_student_epochs is None:
        var_student_epochs = preset["nn"]["epoch"]

    var_train_envs = list(train_sets_by_env)
    var_pool_envs = list(pool_sets_by_env)
    var_query_rooms = list(var_query_rooms) if var_query_rooms is not None else list(var_pool_envs)
    var_support_rooms = (list(var_support_rooms) if var_support_rooms is not None
                        else list(var_query_rooms))
    var_unknown = sorted(set(var_query_rooms + var_support_rooms) - set(var_pool_envs))
    if var_unknown:
        raise ValueError(f"support/query rooms {var_unknown} are not in pool_sets_by_env "
                         f"{var_pool_envs}")
    if not var_query_rooms:
        raise ValueError("var_query_rooms selects no pool room")
    if not var_support_rooms:
        raise ValueError("var_support_rooms selects no pool room")

    var_count_rule = preset["density"].get("count_rule", "layout_free")
    var_grid_size = preset["density"]["grid_size"]
    var_sigma = preset["density"]["sigma"]
    from src.data.load_data import wimans_room_source

    def room_layout(var_room):
        var_base_room = wimans_room_source(var_room)[0]
        try:
            return preset["layouts"][var_base_room]
        except KeyError as exc:
            raise ValueError(f"room {var_room!r} (base {var_base_room!r}) has no configured "
                             "location layout for density-map few-shot training") from exc

    var_layouts = {var_room: room_layout(var_room)
                   for var_room in var_train_envs + var_pool_envs}
    var_layout = var_layouts[var_train_envs[0]]
    var_x_shape = tuple(np.asarray(train_sets_by_env[var_train_envs[0]][0]).shape[1:])
    var_x_shape = (var_x_shape[0], int(np.prod(var_x_shape[1:])))

    #
    # ============================================ Preprocess ============================================
    # The teacher sees every source room through its own layout kernels; the student sees the target
    # pool through the pool rooms' kernels. Both datasets carry a room index as their third tensor,
    # so train_density renders each sample with the kernels of the room it came from.
    var_teacher_kernel_bank = torch.stack([
        torch.from_numpy(build_kernels(var_layouts[var_train_env], var_grid_size, var_sigma)[0])
        for var_train_env in var_train_envs]).to(device)
    var_pool_kernel_bank = torch.stack([
        torch.from_numpy(build_kernels(var_layouts[var_pool_env], var_grid_size, var_sigma)[0])
        for var_pool_env in var_pool_envs]).to(device)
    var_room_index = np.concatenate([
        np.full(len(pool_sets_by_env[var_pool_env][0]), var_idx, dtype=np.int64)
        for var_idx, var_pool_env in enumerate(var_pool_envs)])
    var_pool_starts = np.cumsum([0] + [len(pool_sets_by_env[var_pool_env][0])
                                       for var_pool_env in var_pool_envs[:-1]])

    var_teacher_train_datasets, var_teacher_valid_datasets = [], []
    for var_train_idx, var_train_env in enumerate(var_train_envs):
        var_x_env, var_y_env = train_sets_by_env[var_train_env]
        var_x_env = np.asarray(var_x_env, dtype=np.float32).reshape(
            var_x_env.shape[0], var_x_env.shape[1], -1)
        var_y_env = np.asarray(var_y_env, dtype=np.float32)
        var_room_env = np.full(len(var_x_env), var_train_idx, dtype=np.int64)
        var_dataset = TensorDataset(torch.from_numpy(var_x_env), torch.from_numpy(var_y_env),
                                    torch.from_numpy(var_room_env))
        var_perm = np.random.RandomState(var_seed).permutation(len(var_dataset))
        var_num_valid = max(1, round(0.1 * len(var_dataset)))
        var_valid_idx = np.sort(var_perm[:var_num_valid])
        var_train_idx = np.sort(var_perm[var_num_valid:])
        var_teacher_train_datasets.append(
            torch.utils.data.Subset(var_dataset, var_train_idx.tolist()))
        var_teacher_valid_datasets.append(
            torch.utils.data.Subset(var_dataset, var_valid_idx.tolist()))
    teacher_train_set = torch.utils.data.ConcatDataset(var_teacher_train_datasets)
    teacher_valid_set = torch.utils.data.ConcatDataset(var_teacher_valid_datasets)

    # Same split rule as src.data.activity_transfer.split_target_pool, so the density few-shot
    # query frames match the NTU/pure-split runners for the same support rooms and ratio.
    from src.data.activity_transfer import split_target_pool
    var_pool_sizes = [len(pool_sets_by_env[var_pool_env][0]) for var_pool_env in var_pool_envs]
    var_support_set = set(var_support_rooms)
    var_support_sizes = [var_size if var_pool_env in var_support_set else 0
                         for var_pool_env, var_size in zip(var_pool_envs, var_pool_sizes)]
    var_support_idx, var_valid_idx, var_query_all_idx = split_target_pool(
        var_pool_sizes, var_few_shot_ratio, var_seed=var_seed,
        var_support_sizes=var_support_sizes)
    if len(var_support_idx) == 0 or len(var_valid_idx) == 0:
        raise ValueError("the support rooms contain too few frames for a support/validation split")
    var_query_room_idx = [var_idx for var_idx, var_pool_env in enumerate(var_pool_envs)
                          if var_pool_env in set(var_query_rooms)]
    var_query_idx = var_query_all_idx[
        np.isin(var_room_index[var_query_all_idx], var_query_room_idx)]
    if len(var_query_idx) == 0:
        raise ValueError(f"var_query_rooms={var_query_rooms} leaves no query frames after the "
                         "support/validation split")

    def _gather_pool_rows(var_idx):
        """
        [description]
        : the rows of the per-env pool at the global indices var_idx, without building the whole
          concatenation (which would double the memory of a union run).
        : return: (x, y) of those rows, in ascending index order
        """
        var_x_parts, var_y_parts = [], []
        for var_pool_env, var_start, var_size in zip(var_pool_envs, var_pool_starts, var_pool_sizes):
            var_mask = (var_idx >= var_start) & (var_idx < var_start + var_size)
            if var_mask.any():
                var_local = var_idx[var_mask] - var_start
                var_x_part = np.asarray(pool_sets_by_env[var_pool_env][0][var_local],
                                        dtype=np.float32)
                var_x_parts.append(var_x_part.reshape(var_x_part.shape[0], var_x_part.shape[1], -1))
                var_y_parts.append(np.asarray(pool_sets_by_env[var_pool_env][1][var_local],
                                              dtype=np.float32))
        return np.concatenate(var_x_parts), np.concatenate(var_y_parts)

    var_support_x, var_support_y = _gather_pool_rows(var_support_idx)
    var_valid_x, var_valid_y = _gather_pool_rows(var_valid_idx)
    var_support_room = var_room_index[var_support_idx]
    var_valid_room = var_room_index[var_valid_idx]
    student_train_set = TensorDataset(torch.from_numpy(var_support_x),
                                      torch.from_numpy(var_support_y),
                                      torch.from_numpy(var_support_room))
    student_valid_set = TensorDataset(torch.from_numpy(var_valid_x),
                                      torch.from_numpy(var_valid_y),
                                      torch.from_numpy(var_valid_room))
    print(f"Teacher: {len(teacher_train_set)} train / {len(teacher_valid_set)} valid windows from "
          f"{var_train_envs}")
    print(f"Target pool {int(np.sum(var_pool_sizes))} frames -> support {len(var_support_idx)} "
          f"({var_few_shot_ratio:.2%}) | student validation {len(var_valid_idx)} | "
          f"query {len(var_query_idx)}")
    print(f"Support rooms: {', '.join(var_support_rooms)} | Query rooms: {', '.join(var_query_rooms)}")

    #
    # ---------------------------------------- Complexity ----------------------------------------
    #
    var_macs, var_params = get_model_complexity_info(
        DensityMapNet(var_x_shape, var_layout, grid_size=var_grid_size,
                      var_output_mode=var_output_mode), var_x_shape, as_strings=False)
    print("Parameters:", var_params, "- FLOPs:", var_macs * 2)

    
    # ========================================= Train & Evaluate =========================================
    
    env_rep_metrics = {}
    env_last_density = {}
    env_last_occupancy = {}

    for var_r in range(var_repeat):
        print("Repeat", var_r)
        name_run = f"{var_run_prefix}{var_r}_k{var_few_shot_ratio}"
        wandb.init(project="density_map_few_shot", name=name_run, config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        
        # ---------------------------------------- Teacher ----------------------------------------
        
        teacher = DensityMapNet(var_x_shape, var_layout,
                                embedding_dim=100, grid_size=var_grid_size,
                                var_output_mode=var_output_mode).to(device)
        if var_compile:
            teacher.backbone = torch.compile(teacher.backbone)
        teacher_optimizer = build_optimizer(teacher.parameters(), preset)
        teacher_time_0 = time.time()
        teacher_best_weight = train_density(model=teacher,
                                            optimizer=teacher_optimizer,
                                            data_train_set=teacher_train_set,
                                            data_valid_set=teacher_valid_set,
                                            var_batch_size=preset["nn"]["batch_size"],
                                            var_epochs=var_teacher_epochs,
                                            device=device,
                                            var_kernel_bank=var_teacher_kernel_bank,
                                            var_save_dir=save_path, var_tag=f"teacher_r{var_r}",
                                            var_loss_mode=var_loss_mode,
                                            var_task=var_task,
                                            var_room_layouts=[var_layouts[var_env_name]
                                                              for var_env_name in var_train_envs],
                                            var_room_spans=[room_span_for(var_env_name)
                                                            for var_env_name in var_train_envs])
        teacher_time_1 = time.time()
        teacher.load_state_dict(teacher_best_weight)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False

        
        # ---------------------------------------- Student ----------------------------------------
        
        student = DensityMapNet(var_x_shape, var_layout,
                                embedding_dim=100, grid_size=var_grid_size,
                                var_output_mode=var_output_mode).to(device)
        if var_compile:
            student.backbone = torch.compile(student.backbone)
        student_optimizer = build_optimizer(student.parameters(), preset)
        kd_loss = OccupancyDistillationLoss(temperature=var_kd_temperature)
        student_time_0 = time.time()
        student_best_weight = train_density(model=student,
                                            optimizer=student_optimizer,
                                            data_train_set=student_train_set,
                                            data_valid_set=student_valid_set,
                                            var_batch_size=preset["nn"]["batch_size"],
                                            var_epochs=var_student_epochs,
                                            device=device,
                                            teacher=teacher,
                                            kd_loss=kd_loss,
                                            kd_weight=var_kd_weight,
                                            var_kernel_bank=var_pool_kernel_bank,
                                            var_save_dir=save_path, var_tag=f"student_r{var_r}",
                                            var_loss_mode=var_loss_mode,
                                            var_task=var_task,
                                            var_room_layouts=[var_layouts[var_env_name]
                                                              for var_env_name in var_pool_envs],
                                            var_room_spans=[room_span_for(var_env_name)
                                                            for var_env_name in var_pool_envs])
        student_time_1 = time.time()
        student.load_state_dict(student_best_weight)
        student.eval()

        
        # two-stage count decision from the target validation split, reused for every test room
        
        with torch.no_grad():
            var_valid_density, _, _ = student(torch.from_numpy(var_valid_x).to(device))
            var_valid_kernels = var_pool_kernel_bank[
                torch.from_numpy(var_valid_room).to(var_pool_kernel_bank.device)]
            var_valid_occupancy = sample_location_occupancy(
                var_valid_density, var_valid_kernels).cpu().numpy()
        var_valid_count = var_valid_y.sum(axis=1).round()
        var_empty_threshold, var_threshold = resolve_count_decision(
            var_valid_occupancy, var_valid_count, density_map_maxima(var_valid_density))
        # layout-free count rule: calibrate the peak threshold and the per-person mass on the student's
        # validation split, from the predicted maps alone
        if var_count_rule == "layout_free":
            var_peak_threshold, var_mass = layout_free_calibration(
                var_valid_density.cpu().numpy(), var_valid_count)
        else:
            var_peak_threshold, var_mass = None, None
        var_empty_threshold_log = _finite_or_nan(var_empty_threshold)

        
        # ---------------------------- Test on the query rooms -----------------------------------
        
        for var_env_name in var_query_rooms:
            var_pool_idx = var_pool_envs.index(var_env_name)
            var_start = var_pool_starts[var_pool_idx]
            var_sel_local = var_query_idx[
                (var_query_idx >= var_start) &
                (var_query_idx < var_start + var_pool_sizes[var_pool_idx])] - var_start
            if len(var_sel_local) == 0:
                continue
            var_x_env = np.asarray(pool_sets_by_env[var_env_name][0][var_sel_local],
                                   dtype=np.float32).reshape(len(var_sel_local), -1,
                                                             var_x_shape[-1])
            var_y_env = np.asarray(pool_sets_by_env[var_env_name][1][var_sel_local],
                                   dtype=np.float32)
            var_test_kernels = var_pool_kernel_bank[var_pool_idx].cpu()
            env_loader = torch.utils.data.DataLoader(
                TensorDataset(torch.from_numpy(var_x_env)),
                batch_size=preset["nn"]["batch_size"], shuffle=False)
            var_density_pred = []
            with torch.no_grad():
                for (var_x,) in env_loader:
                    var_density, _, _ = student(var_x.to(device))
                    var_density_pred.append(var_density.cpu())
            pred_density = torch.cat(var_density_pred, dim=0)
            true_density = torch.einsum("bl,lhw->bhw",
                                        torch.from_numpy(var_y_env),
                                        peak_normalized_kernels(var_test_kernels)).numpy()
            pred_density = pred_density.numpy()
            var_count_metrics, var_extra = evaluate_count_rule(
                var_count_rule, pred_density, var_y_env, var_layouts[var_env_name],
                var_test_kernels, var_threshold, var_empty_threshold,
                var_peak_threshold, var_mass, var_span=room_span_for(var_env_name))
            var_occupancy = var_extra["occupancy"]
            var_rep = {**var_count_metrics, "threshold": var_threshold,
                       "empty_threshold": var_empty_threshold_log,
                       "teacher_train_time": teacher_time_1 - teacher_time_0,
                       "student_train_time": student_time_1 - student_time_0,
                       "peak_threshold": _finite_or_nan(var_peak_threshold),
                       "per_person_mass": _finite_or_nan(var_mass)}
            env_rep_metrics.setdefault(var_env_name, []).append(var_rep)
            env_last_density[var_env_name] = (true_density, pred_density)
            env_last_occupancy[var_env_name] = (var_occupancy, var_threshold, var_y_env, var_extra)
            var_metric_logs = {}
            if "mass_accuracy" in var_count_metrics:
                var_metric_logs = {
                    f"test_results_per_env/{var_env_name}/{var_name}": var_count_metrics[var_name]
                    for var_name in ("mass_accuracy", "mass_balanced_accuracy", "mass_mae",
                                     "position_error_m", "position_miss_rate",
                                     "position_false_positive_rate")}
            wandb.log({
                f"test_results_per_env/{var_env_name}/accuracy": var_count_metrics["accuracy"],
                f"test_results_per_env/{var_env_name}/balanced_accuracy": var_count_metrics["balanced_accuracy"],
                f"test_results_per_env/{var_env_name}/mae": var_count_metrics["mae"],
                f"test_results_per_env/{var_env_name}/occupancy_accuracy": var_count_metrics["occupancy_accuracy"],
                f"test_results_per_env/{var_env_name}/occupancy_f1": var_count_metrics["occupancy_f1"],
                f"test_results_per_env/{var_env_name}/threshold": var_threshold,
                f"test_results_per_env/{var_env_name}/empty_threshold": var_empty_threshold_log,
                f"test_results_per_env/{var_env_name}/teacher_train_time": teacher_time_1 - teacher_time_0,
                f"test_results_per_env/{var_env_name}/student_train_time": student_time_1 - student_time_0,
                **var_metric_logs,
            }, step=var_r + 100000)
            print(f"  [{var_env_name}] COUNT Acc {var_count_metrics['accuracy']:.4f} - "
                  f"Bal {var_count_metrics['balanced_accuracy']:.4f} - "
                  f"MAE {var_count_metrics['mae']:.4f} - "
                  f"Occ Acc {var_count_metrics['occupancy_accuracy']:.4f} - "
                  f"Occ F1 {var_count_metrics['occupancy_f1']:.4f} "
                  f"(Thr {var_threshold:.2f}, EmptyThr {var_empty_threshold_log:.3f})")
            if "mass_accuracy" in var_count_metrics:
                print(f"  [{var_env_name}] LAYOUT-FREE mass Acc {var_count_metrics['mass_accuracy']:.4f} - "
                      f"mass MAE {var_count_metrics['mass_mae']:.4f} - "
                      f"position err {var_count_metrics['position_error_m']:.3f} m "
                      f"(miss {var_count_metrics['position_miss_rate']:.3f}, "
                      f"fp {var_count_metrics['position_false_positive_rate']:.3f})")
        if var_r == var_repeat - 1:
            # keep the last repeat's student so a live capture can be run through it
            save_density_checkpoint(student, var_x_shape, var_train_envs[0], save_path, var_tag="student_model")
        del teacher_optimizer, student_optimizer, kd_loss
        del teacher_best_weight, student_best_weight, env_loader, var_occupancy
        del student, teacher
        torch.cuda.empty_cache()
        gc.collect()

    
    # -------------------------------------- Aggregate per room ----------------------------------------
    
    var_num_classes = preset["nn"]["num_count_classes"]
    var_metric_names = ("accuracy", "balanced_accuracy", "mae",
                        "mass_accuracy", "mass_balanced_accuracy", "mass_mae",
                        "position_error_m", "position_ospa_m", "position_ospa_cutoff_m",
                        "position_miss_rate", "position_false_positive_rate",
                        "occupancy_accuracy", "occupancy_f1")
    results = {}
    for var_env_name, var_rep_list in env_rep_metrics.items():
        var_env_result = {}
        for var_name in var_metric_names:
            if not all(var_name in var_rep for var_rep in var_rep_list):
                continue
            var_arr = np.array([var_rep[var_name] for var_rep in var_rep_list])
            var_env_result[f"avg_{var_name}"] = float(var_arr.mean())
            var_std = float(var_arr.std(ddof=1)) if len(var_arr) > 1 else 0.0
            var_env_result[f"std_{var_name}"] = var_std
            var_env_result[f"se_{var_name}"] = var_std / np.sqrt(len(var_arr)) if len(var_arr) > 1 else 0.0
        var_env_result["avg_threshold"] = float(np.mean([var_rep["threshold"] for var_rep in var_rep_list]))
        var_empty_values = np.array([var_rep["empty_threshold"] for var_rep in var_rep_list])
        var_env_result["avg_empty_threshold"] = (float(np.nanmean(var_empty_values))
                                                 if np.isfinite(var_empty_values).any() else float("nan"))
        # the layout-free peak rule is derived too: record it next to the metrics it produced
        for var_key in ("peak_threshold", "per_person_mass"):
            var_values = np.array([var_rep[var_key] for var_rep in var_rep_list], dtype=float)
            var_env_result[f"avg_{var_key}"] = (float(np.nanmean(var_values))
                                                if np.isfinite(var_values).any() else float("nan"))
        var_env_result["avg_teacher_train_time"] = float(
            np.mean([var_rep["teacher_train_time"] for var_rep in var_rep_list]))
        var_env_result["avg_student_train_time"] = float(
            np.mean([var_rep["student_train_time"] for var_rep in var_rep_list]))
        var_env_result["per_class_accuracy"] = {
            var_class: float(np.mean([var_rep["per_class_accuracy"][var_class] for var_rep in var_rep_list]))
            for var_class in range(var_num_classes)
        }
        if all("mass_per_class_accuracy" in var_rep for var_rep in var_rep_list):
            var_env_result["mass_per_class_accuracy"] = {
                var_class: float(np.mean([var_rep["mass_per_class_accuracy"][var_class]
                                          for var_rep in var_rep_list]))
                for var_class in range(var_num_classes)
            }
        results[var_env_name] = var_env_result
        var_true_density, var_pred_density = env_last_density[var_env_name]
        var_occupancy_last, var_threshold_last, var_y_last, var_extra_last = env_last_occupancy[var_env_name]
        var_peak_floor_last = var_peak_threshold if var_count_rule == "layout_free" else var_threshold_last
        visualize_density_map(var_true_density, var_pred_density,
                              os.path.join(save_path, var_env_name),
                              var_threshold_frac=preset["density"]["peak_threshold"],
                              var_tag=var_env_name,
                              var_layout=var_layouts[var_env_name],
                              var_true_occupancy=var_y_last,
                              var_peak_floor=var_peak_floor_last,
                              var_pred_peak_counts=var_extra_last.get("peak_counts"),
                              var_pred_mass_counts=var_extra_last.get("mass_counts"))
        visualize_model_performance(var_occupancy_last, var_y_last,
                                    save_dir=os.path.join(save_path, var_env_name),
                                    var_mode="occupancy", var_threshold=var_threshold_last)
        print(f"\n[{var_env_name}] avg over {var_repeat} repeats: "
              f"Accuracy {var_env_result['avg_accuracy']:.4f} ± {var_env_result['se_accuracy']:.4f} | "
              f"Balanced {var_env_result['avg_balanced_accuracy']:.4f} ± {var_env_result['se_balanced_accuracy']:.4f} | "
              f"MAE {var_env_result['avg_mae']:.4f} ± {var_env_result['se_mae']:.4f} | "
              f"Occ Acc {var_env_result['avg_occupancy_accuracy']:.4f} ± {var_env_result['se_occupancy_accuracy']:.4f} | "
              f"Occ F1 {var_env_result['avg_occupancy_f1']:.4f} ± {var_env_result['se_occupancy_f1']:.4f}")
    wandb.finish()
    return results



# --------------------------- coordinate-regression head runner ------------------------------- #

def _coords_position_batch(var_y, var_name):
    """
    [description]
    : the fixed-size padded position set the coord head trains/scores on: either an explicit
      (POS (N, K, 2), MASK (N, K)) target in the shared constant frame, or a per-location occupancy
      vector converted through the room's preset layout.
    """
    if isinstance(var_y, tuple):
        var_pos, var_mask = var_y
        return (np.asarray(var_pos, dtype=np.float32),
                np.asarray(var_mask, dtype=np.float32))
    return occupancy_to_position_batch(var_y, preset["layouts"][var_name])


def _coords_true_position_sets(var_y, var_name):
    """
    [description]
    : per-sample true positions in metres, either from an explicit position-set target or from an
      occupancy vector and the room's preset layout.
    """
    if isinstance(var_y, tuple):
        var_pos, var_mask = _coords_position_batch(var_y, var_name)
        return [normalized_to_meters(var_pos[var_idx][var_mask[var_idx] > 0.5])
                for var_idx in range(len(var_pos))]
    return occupancy_to_positions(np.asarray(var_y), preset["layouts"][var_name])


def _coords_true_counts(var_y):
    """
    [description]
    : per-sample true user counts, from the mask of a position-set target or the mass of an occupancy
      vector.
    """
    if isinstance(var_y, tuple):
        return np.asarray(var_y[1]).sum(axis=1).round().astype(int).tolist()
    var_occupancy = np.asarray(var_y)
    return var_occupancy.sum(axis=tuple(range(1, var_occupancy.ndim))).round().astype(int).tolist()


def run_density_map_coords(train_sets_by_env, test_sets_by_env, var_repeat=3,
                           save_path="./visualizations/coords", var_env=None,
                           var_task="localization"):
    """
    [description]
    : run the coordinate-regression head (a single head that directly regresses user locations). It
      trains on every room in train_sets_by_env and evaluates on every room in test_sets_by_env; pass
      one training room for the single-room protocol or two for leave-one-room-out. The count is the
      number of queries whose objectness clears the validation-calibrated threshold, and the predicted
      locations are reported in meters, so count and location come from the same head.
    : train_sets_by_env: dict, env name -> (CSI amplitude, occupancy targets or (POS, MASK) position
      sets). Position sets let a room without a layout (anywhere) keep its continuous multi-user
      positions; occupancy targets are converted with the room's preset layout.
    : test_sets_by_env: dict, env name -> (CSI amplitude, occupancy targets or (POS, MASK) position
      sets)
    : var_repeat: int, number of repeated experiments
    : var_env: optional env name used only for the run name (single-room dispatch)
    : return: dict, env name -> averaged count/location metrics with SE
    """
    from src.models.set_localization import SetLocalizer, select_sets
    device = select_device()
    print(f"Using device: {device}")
    var_num_queries = preset["nn"]["num_obj_queries"]
    var_train_envs = list(train_sets_by_env)

    # Constant-position baseline: the mean occupied position over the training rooms, in the shared
    # TX-anchored frame (meters). Model-independent, so it is the same reference next to any config's
    # Position Error (m) (mirrors run_density_map_cross_domain above and room_density's constant
    # baseline).
    var_train_positions, var_train_counts = [], []
    for var_name, (_, var_y) in train_sets_by_env.items():
        var_train_positions.extend(_coords_true_position_sets(var_y, var_name))
        var_train_counts.extend(_coords_true_counts(var_y))
    from src.models.dummy_model import DUMMYSet
    var_const_model = DUMMYSet.from_labels(var_train_positions, var_train_counts).to(device)
    var_train_sets, var_valid_sets = [], []
    for var_name in var_train_envs:
        var_x, var_y = train_sets_by_env[var_name]
        var_x = np.asarray(var_x, dtype=np.float32).reshape(len(var_x), var_x.shape[1], -1)
        var_pos, var_mask = _coords_position_batch(var_y, var_name)
        var_room_idx = torch.full((len(var_x),), var_train_envs.index(var_name), dtype=torch.int64)
        var_ds = TensorDataset(torch.from_numpy(var_x), torch.from_numpy(var_pos),
                               torch.from_numpy(var_mask), var_room_idx)
        var_perm = np.random.RandomState(39).permutation(len(var_ds))
        var_n_valid = max(1, round(0.1 * len(var_ds)))
        var_valid_sets.append(torch.utils.data.Subset(var_ds, var_perm[:var_n_valid].tolist()))
        var_train_sets.append(torch.utils.data.Subset(var_ds, var_perm[var_n_valid:].tolist()))
    var_train_set = torch.utils.data.ConcatDataset(var_train_sets)
    var_valid_set = torch.utils.data.ConcatDataset(var_valid_sets)
    var_x_shape = tuple(var_train_sets[0].dataset.tensors[0].shape[1:])
    print(f"Training rooms: {var_train_envs} ({len(var_train_set)} train / {len(var_valid_set)} valid) | "
          f"Test rooms: {list(test_sets_by_env)}")
    var_test = {}
    for var_name, (var_x, var_y) in test_sets_by_env.items():
        var_x = np.asarray(var_x, dtype=np.float32).reshape(len(var_x), var_x.shape[1], -1)
        var_pos, var_mask = _coords_position_batch(var_y, var_name)
        var_test[var_name] = (torch.from_numpy(var_x), torch.from_numpy(var_pos), torch.from_numpy(var_mask))
    var_env_metrics = {}
    for var_r in range(var_repeat):
        print("Repeat", var_r)
        wandb.init(project="density_map_coords",
                   name=f"Coord{var_r}_" + "_".join(var_train_envs), config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        model = SetLocalizer(var_x_shape, embedding_dim=100, num_queries=var_num_queries).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=preset["nn"]["lr"],
                                     weight_decay=preset["nn"]["weight_decay"])
        var_best_weight = train_coord(model, optimizer, var_train_set, var_valid_set,
                                      preset["nn"]["batch_size"], preset["nn"]["epoch"], device,
                                      patience=preset["density"].get("patience", 150),
                                      var_save_dir=save_path, var_tag=f"coord_r{var_r}",
                                      var_task=var_task,
                                      var_room_spans=[room_span_for(var_name)
                                                      for var_name in var_train_envs])
        model.load_state_dict(var_best_weight)
        model.eval()
      
        with torch.no_grad():
            var_vx, _, var_vmask, _ = next(iter(
                torch.utils.data.DataLoader(var_valid_set, len(var_valid_set))))
            _, var_vobj = model(var_vx.to(device))
        # two-stage count decision
        var_empty_threshold, var_threshold = resolve_coord_count_decision(
            var_vobj.cpu().numpy(), var_vmask.sum(axis=1).round().numpy())
        for var_name, (var_x, var_pos, var_mask) in var_test.items():
            with torch.no_grad():
                var_xy, var_obj = model(var_x.to(device))
            var_metrics = coord_metrics(var_xy.cpu().numpy(), var_obj.cpu().numpy(),
                                        var_pos.numpy(), var_mask.numpy(), var_threshold,
                                        var_empty_threshold, var_span=room_span_for(var_name))
            var_metrics["threshold"] = var_threshold
            var_metrics["empty_threshold"] = _finite_or_nan(var_empty_threshold)
            var_const_pred = var_const_model(len(var_pos)).cpu().numpy()
            var_metrics["const_count"] = float(var_const_model.count)
            var_const_metrics = _constant_position_metrics(
                var_const_pred,
                [normalized_to_meters(var_pos[var_i][var_mask[var_i] > 0.5].numpy())
                 for var_i in range(len(var_pos))],
                room_span_for(var_name))
            var_metrics["const_position_error_m"] = var_const_metrics["position_error_m"]
            var_metrics["const_position_ospa_m"] = var_const_metrics["position_ospa_m"]
            var_metrics["const_position_ospa_cutoff_m"] = var_const_metrics[
                "position_ospa_cutoff_m"]
            var_env_metrics.setdefault(var_name, []).append(var_metrics)
            wandb.log({f"test_results_per_env/{var_name}/accuracy": var_metrics["accuracy"],
                       f"test_results_per_env/{var_name}/balanced_accuracy": var_metrics["balanced_accuracy"],
                       f"test_results_per_env/{var_name}/mae": var_metrics["mae"],
                       f"test_results_per_env/{var_name}/position_error_m": var_metrics["position_error_m"],
                       f"test_results_per_env/{var_name}/threshold": var_threshold,
                       f"test_results_per_env/{var_name}/empty_threshold":
                           _finite_or_nan(var_empty_threshold)}, step=var_r + 100000)
            print(f"  [{var_name}] COUNT Acc {var_metrics['accuracy']:.4f} - "
                  f"Bal {var_metrics['balanced_accuracy']:.4f} - MAE {var_metrics['mae']:.4f} - "
                  f"PosErr {var_metrics['position_error_m']:.3f} m "
                  f"(miss {var_metrics['position_miss_rate']:.3f}, "
                  f"fp {var_metrics['position_false_positive_rate']:.3f}) - "
                  f"Thr {var_threshold:.2f} - EmptyThr {_finite_or_nan(var_empty_threshold):.3f}")
            if var_r == var_repeat - 1:
                # heatmap analogue of the density figure: rasterize the selected query set and the
                # ground-truth positions onto the same grid and save it next to the curves. The empty
                # gate is applied to the rendered sets too, so the figure shows the same decision the
                # metrics score.
                var_pred_sets = select_sets(var_xy, var_obj, var_threshold)
                if var_empty_threshold is not None:
                    var_obj_max = coord_objectness_maxima(var_obj.cpu())
                    var_pred_sets = [var_set if var_obj_max[var_i] >= var_empty_threshold
                                     else np.zeros((0, 2), dtype=var_set.dtype)
                                     for var_i, var_set in enumerate(var_pred_sets)]
                var_pos_np, var_mask_np = var_pos.numpy(), var_mask.numpy()
                var_true_sets = [var_pos_np[var_i][var_mask_np[var_i] > 0.5]
                                 for var_i in range(len(var_pos_np))]
                var_fig_path = visualize_coord_heatmap(var_true_sets, var_pred_sets, save_path,
                                                       var_tag=var_name)
                print(f"  Figure saved to {var_fig_path}")
        if var_r == var_repeat - 1:
            # keep the last repeat's weights, like the density head, so the run can be diagnosed /
            # re-evaluated / run on a live capture without retraining
            save_coord_checkpoint(model, var_x_shape, var_train_envs, save_path)
        del model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    var_num_classes = preset["nn"]["num_count_classes"]
    var_metric_names = ("accuracy", "balanced_accuracy", "mae", "occupancy_accuracy", "occupancy_f1",
                        "position_error_m", "position_ospa_m", "position_ospa_cutoff_m",
                        "position_miss_rate", "position_false_positive_rate",
                        "const_position_error_m", "const_position_ospa_m",
                        "const_position_ospa_cutoff_m", "const_count")
    results = {}
    for var_name, var_rep_list in var_env_metrics.items():
        var_env_result = {}
        for var_metric in var_metric_names:
            var_arr = np.array([var_rep[var_metric] for var_rep in var_rep_list], dtype=float)
            if np.isfinite(var_arr).any():
                var_env_result[f"avg_{var_metric}"] = float(np.nanmean(var_arr))
                var_std = float(np.nanstd(var_arr, ddof=1)) if len(var_arr) > 1 else 0.0
            else:
                #the occupancy metrics: the coordinate head has no per-location readout
                var_env_result[f"avg_{var_metric}"] = float("nan")
                var_std = 0.0
            var_env_result[f"std_{var_metric}"] = var_std
            var_env_result[f"se_{var_metric}"] = var_std / np.sqrt(len(var_arr)) if len(var_arr) > 1 else 0.0
        var_env_result["avg_threshold"] = float(np.mean([var_rep["threshold"] for var_rep in var_rep_list]))
        var_empty_values = np.array([var_rep["empty_threshold"] for var_rep in var_rep_list])
        var_env_result["avg_empty_threshold"] = (float(np.nanmean(var_empty_values))
                                                 if np.isfinite(var_empty_values).any() else float("nan"))
        var_env_result["per_class_accuracy"] = {
            var_class: float(np.mean([var_rep["per_class_accuracy"][var_class] for var_rep in var_rep_list]))
            for var_class in range(var_num_classes)}
        results[var_name] = var_env_result
        print(f"\n[{var_name}] avg over {var_repeat} repeats: "
              f"count Acc {var_env_result['avg_accuracy']:.4f} ± {var_env_result['se_accuracy']:.4f} | "
              f"MAE {var_env_result['avg_mae']:.4f} ± {var_env_result['se_mae']:.4f} | "
              f"PosErr {var_env_result['avg_position_error_m']:.4f} ± "
              f"{var_env_result['se_position_error_m']:.4f} m")
    wandb.finish()
    return results
