"""
[file]          utils_density.py
[description]   Density-map helpers shared by the model, its runners and the density analysis scripts.

                Kernels and target rendering, count/position metrics, threshold calibration, density
                and coordinate visualizations, checkpoint round-tripping, sampling weights and the
                per-epoch curve writer live here. src/models/density_map.py keeps the architecture and
                the run_* entry points; src/train.py keeps the training loops.
"""

import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import center_of_mass, label, maximum, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from configs.preset import preset
from src.data.localization_frame import (
    TX_FRAME_BOUNDS_M,
    TX_FRAME_SPAN_M,
    WIMANS_EXTENT_M,
    density_sigma_m_to_normalized,
    tx_frame_metadata,
    tx_layout_units_to_normalized,
    tx_xy_normalized_to_meters,
)

# ------------------------------- kernels and density targets ---------------------------------- #


def build_kernels(var_layout, var_grid_size, var_sigma):
    """
    [description]
    : build the fixed unit-mass Gaussian kernel of each location, in the sorted order of the layout.
      Layout coordinates are converted to the centered shared frame and var_sigma is metres, so the
      kernel width is independent of the frame normalization.
    [return]
    : kernels: numpy array (num_locations, grid_size, grid_size)
    : names: list of the location keys, in the same order as the kernels
    """
    var_names = sorted(var_layout)
    var_axis = (np.arange(var_grid_size) + 0.5) / var_grid_size
    var_yy, var_xx = np.meshgrid(var_axis, var_axis, indexing = "ij")  # rows -> y, cols -> x
    var_sigma_norm = float(np.ravel(density_sigma_m_to_normalized(var_sigma))[0])
    var_kernels = []
    for var_name in var_names:
        var_cx, var_cy = tx_layout_units_to_normalized(var_layout[var_name])
        var_blob = np.exp(-((var_xx - var_cx) ** 2 + (var_yy - var_cy) ** 2)
                          / (2 * var_sigma_norm ** 2))
        var_kernels.append(var_blob / var_blob.sum())
    return np.asarray(var_kernels, dtype = np.float32), var_names


def peak_normalized_kernels(var_kernels):
    """
    [description]
    : rescale each unit-mass kernel to a peak of 1. The target density then holds an occupancy
      probability of ~1 at an occupied location, which is what the per-location readout and the
      threshold calibration expect (a unit-mass kernel peaks at only ~0.04 on a 32x32 grid).
    : var_kernels: tensor (num_locations, grid, grid) or (batch, num_locations, grid, grid)
    : return: same shape as var_kernels
    """
    var_peak = var_kernels.flatten(-2).max(-1).values.clamp_min(1e-12)
    return var_kernels / var_peak.unsqueeze(-1).unsqueeze(-1)


def render_density_targets(var_occupancy, var_kernels):
    """
    [description]
    : render the Gaussian density target of a batch of per-location occupancy vectors. Each occupied
      location contributes one peak-normalized kernel, so the map is a per-cell occupancy
      probability whose peaks are the occupied locations.
    : var_occupancy: tensor (batch, num_locations) with 0/1 entries
    : var_kernels: tensor (num_locations, grid, grid) of unit-mass Gaussian kernels, or a per-sample
      tensor (batch, num_locations, grid, grid) when the batch mixes rooms
    : return: tensor (batch, grid, grid)
    """
    var_peak_kernels = peak_normalized_kernels(var_kernels)
    if var_peak_kernels.dim() == 3:
        var_target = torch.einsum("bl,lhw->bhw", var_occupancy, var_peak_kernels)
    else:
        var_target = torch.einsum("bl,blhw->bhw", var_occupancy, var_peak_kernels)
   #clamp so the map stays a probability.
    return var_target.clamp_(0.0, 1.0)


def is_position_target(var_y):
    """
    [description]
    : whether a label is the continuous multi-user position set (POS, MASK) returned by
      encode_room_positions, as opposed to a per-location occupancy vector.
    """
    return (isinstance(var_y, tuple) and len(var_y) == 2
            and np.asarray(var_y[0]).ndim == 3 and np.asarray(var_y[1]).ndim == 2)


def render_position_targets(var_positions, var_mask, var_grid_size, var_sigma):
    """
    [description]
    : rasterize continuous multi-user positions into a (batch, grid, grid) Gaussian target map.
      Each valid user contributes one peak-normalized Gaussian, the continuous analogue of
      render_density_targets' fixed layout kernels; the summed map is clamped to [0, 1].
    : var_positions: (batch, max_users, 2) normalized centered-frame positions
    : var_mask: (batch, max_users) 0/1 validity mask
    : var_grid_size: output grid side
    : var_sigma: Gaussian width in metres in the physical TX frame
    """
    var_positions = np.asarray(var_positions, dtype=np.float32)
    var_mask = np.asarray(var_mask, dtype=np.float32)
    var_targets = np.zeros((len(var_positions), var_grid_size, var_grid_size),
                           dtype=np.float32)
    var_axis = (np.arange(var_grid_size, dtype=np.float32) + 0.5) / var_grid_size
    var_yy, var_xx = np.meshgrid(var_axis, var_axis, indexing="ij")
    var_sigma_norm = float(np.ravel(density_sigma_m_to_normalized(var_sigma))[0])
    var_denom = 2.0 * var_sigma_norm ** 2
    for var_idx in range(len(var_positions)):
        var_valid = np.where(var_mask[var_idx] > 0.5)[0]
        if not len(var_valid):
            continue
        var_cx = var_positions[var_idx, var_valid, 0][:, None, None]
        var_cy = var_positions[var_idx, var_valid, 1][:, None, None]
        var_blobs = np.exp(-((var_xx[None] - var_cx) ** 2
                             + (var_yy[None] - var_cy) ** 2) / var_denom)
        var_blobs /= np.maximum(var_blobs.max(axis=(1, 2), keepdims=True), 1e-12)
        var_targets[var_idx] = np.clip(var_blobs.sum(axis=0), 0.0, 1.0)
    return var_targets


def sample_location_occupancy(var_density, var_kernels):
    """
    [description]
    : read the predicted occupancy at each known location off a continuous density map. The value at
      the location's kernel peak is the natural analogue of the per-location occupancy the previous
      formulation predicted directly, and it keeps the count and per-location metrics unchanged.
    : var_density: tensor (batch, grid, grid) predicted occupancy probabilities
    : var_kernels: tensor (num_locations, grid, grid) of unit-mass Gaussian kernels, or a per-sample
      tensor (batch, num_locations, grid, grid) when the batch mixes rooms
    : return: tensor (batch, num_locations)
    """
    var_density_flat = var_density.flatten(1)
    if var_kernels.dim() == 3:
        return var_density_flat[:, var_kernels.flatten(1).argmax(1)]
    var_peak_index = var_kernels.flatten(2).argmax(2)
    return var_density_flat.gather(1, var_peak_index)



def _peaks_with_values(var_map, var_threshold_frac, var_abs_floor=0.0):
    """
    [description]
    : local maxima of a single density map, with the value of each one. A cell is a peak when it is the
      maximum of its 3x3 neighbourhood and clears max(threshold_frac * map_max, abs_floor). Adjacent
      peak cells form one component, which contributes its centroid as the position and its maximum as
      the value, so a broad blob is one peak, not many.
    : var_abs_floor: absolute lower bound on the map maximum and on each peak value (normally the
      validation-calibrated count threshold). 0.0 keeps the relative-only behaviour.
    : return: (positions (M, 2) normalized, values (M,))
    """
    var_map = np.asarray(var_map, dtype=np.float32)
    var_max = float(var_map.max())
    if var_max <= 0 or var_max < var_abs_floor:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    var_cut = max(var_threshold_frac * var_max, var_abs_floor)
    var_mask = (var_map == maximum_filter(var_map, size=3)) & (var_map > var_cut)
    var_labels, var_num = label(var_mask)
    if var_num == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    var_height, var_width = var_map.shape
    var_centroids = center_of_mass(var_map, var_labels, range(1, var_num + 1))
    var_values = maximum(var_map, var_labels, range(1, var_num + 1))
    # cell i spans [i/N, (i+1)/N) and its centre is (i+0.5)/N (build_kernels / splat_positions), so a
    # continuous index c decodes to (c + 0.5) / N; c / N would bias every position by half a cell.
    var_positions = np.array([[(var_c[1] + 0.5) / var_width, (var_c[0] + 0.5) / var_height]
                              for var_c in var_centroids],
                             dtype=np.float32)
    return var_positions, np.asarray(var_values, dtype=np.float32)


def _extract_peaks(var_map, var_threshold_frac, var_abs_floor=0.0):
    """
    [description]
    : return the (x, y) normalized coordinates of the local maxima of a single density map. See
      _peaks_with_values for the peak definition; this is the positions-only view used for plotting.
    """
    return _peaks_with_values(var_map, var_threshold_frac, var_abs_floor)[0]


def normalized_to_meters(var_xy):
    """
    [description]
    : convert one normalized (x, y) position, or an (N, 2) array of them, in the centered shared
      TX-anchored frame back to meters. The frame is [-16, 16] m on both axes.
    """
    return tx_xy_normalized_to_meters(np.asarray(var_xy, dtype=np.float32))


def _panel_positions_meters(var_map, var_threshold_frac, var_layout=None, var_occupancy=None,
                            var_abs_floor=0.0):
    """
    [description]
    : the positions to circle on one density-map panel, in meters. A ground-truth panel uses the known
      layout directly when the occupancy is supplied (exact, and each position is labelled with its
      WiMANS location letter); otherwise the positions are the peaks of the map, unlabelled.
    : var_abs_floor: absolute gate forwarded to _extract_peaks on the peak panels.
    : return: (positions_m (M, 2), labels (M,) of str)
    """
    if var_layout is not None and var_occupancy is not None:
        var_names = sorted(var_layout)
        var_flags = np.asarray(var_occupancy)
        var_occupied = [var_name for var_name, var_flag in zip(var_names, var_flags) if var_flag > 0.5]
        return normalized_to_meters([tx_layout_units_to_normalized(var_layout[var_name])
                                     for var_name in var_occupied]), var_occupied
    var_peaks = _extract_peaks(var_map, var_threshold_frac, var_abs_floor)
    return normalized_to_meters(var_peaks), ["" for _ in range(len(var_peaks))]


def _format_positions_meters(var_positions, var_max_shown=8):
    """
    [description]
    : compact string of a list of (x, y) positions in meters, e.g. "(4.10, 6.00), (2.55, 4.55)".
      Only the first var_max_shown are listed so a noisy map cannot flood the log.
    """
    if var_positions is None or len(var_positions) == 0:
        return "[]"
    var_positions = np.asarray(var_positions)
    var_shown = ", ".join(f"({var_x:.2f}, {var_y:.2f})" for var_x, var_y in var_positions[:var_max_shown])
    if len(var_positions) > var_max_shown:
        var_shown += f", ... (+{len(var_positions) - var_max_shown} more)"
    return var_shown


def occupancy_to_positions(var_occupancy, var_layout):
    """
    [description]
    : the true (x, y) positions in meters of every occupied location of a batch, from the 0/1 occupancy
      targets and the room layout. Used only to score a layout-free prediction; the model itself never
      sees the layout.
    : var_occupancy: array (N, num_locations) of 0/1 occupancy targets
    : var_layout: dict {letter: (x_norm, y_norm)} of the room
    : return: list of (M, 2) float32 arrays in meters, one per sample (empty array for a count of 0)
    """
    var_names = sorted(var_layout)
    var_out = []
    for var_row in np.asarray(var_occupancy):
        var_occupied = [var_name for var_name, var_flag in zip(var_names, var_row) if var_flag > 0.5]
        if var_occupied:
            var_out.append(normalized_to_meters([tx_layout_units_to_normalized(var_layout[var_name])
                                                 for var_name in var_occupied]))
        else:
            var_out.append(np.zeros((0, 2), dtype=np.float32))
    return var_out


def room_diagonal_m(var_span):
    """
    [description]
    : diagonal length in meters of a room's (x_span, y_span) frame. Accepts one (2,) span or an
      (N, 2) array of per-sample spans.
    """
    var_span = np.asarray(var_span, dtype=np.float64)
    return np.hypot(var_span[..., 0], var_span[..., 1])


def ospa_distance_m(var_pred, var_true, var_cutoff_m, var_order=2.0):
    """
    [description]
    : OSPA distance between two position sets in meters, with order var_order and cutoff
      var_cutoff_m. The Hungarian assignment is used for the matched pairs; the cardinality
      mismatch is charged with var_cutoff_m, so both missed and spurious positions are penalized.
      A frame with two empty sets scores 0; a frame with one empty set scores var_cutoff_m.
    : var_pred / var_true: (M, 2) and (K, 2) arrays in meters
    : var_cutoff_m: cutoff in meters, normally half the room diagonal
    : return: float OSPA distance in meters
    """
    var_pred = np.asarray(var_pred, dtype=np.float64).reshape(-1, 2)
    var_true = np.asarray(var_true, dtype=np.float64).reshape(-1, 2)
    var_num_pred, var_num_true = len(var_pred), len(var_true)
    var_denom = max(var_num_pred, var_num_true)
    if var_denom == 0:
        return 0.0
    var_cutoff_m = float(var_cutoff_m)
    var_power = float(var_order)
    var_match_cost = 0.0
    if var_num_pred and var_num_true:
        var_cost = cdist(var_true, var_pred) ** var_power
        var_rows, var_cols = linear_sum_assignment(var_cost)
        var_match_cost = float(var_cost[var_rows, var_cols].sum())
    var_cardinality_cost = (var_cutoff_m ** var_power) * abs(var_num_true - var_num_pred)
    return float(((var_match_cost + var_cardinality_cost) / var_denom) ** (1.0 / var_power))


def ospa_position_metrics(var_pred_positions, var_true_positions, var_span=None,
                          var_cutoff_m=None):
    """
    [description]
    : OSPA p=2 localization error averaged per frame. Positions are already in meters. The cutoff is
      0.5 * room diagonal unless var_cutoff_m is supplied. This is the primary symmetric position
      metric: unlike the legacy position_error_metrics it charges extra predicted points and uses a
      bounded, room-scaled miss penalty.
    : var_pred_positions / var_true_positions: lists of per-sample (M, 2) / (K, 2) arrays in meters
    : var_span: (x_span, y_span) or (N, 2) per-sample spans in meters; required unless var_cutoff_m given
    : var_cutoff_m: optional explicit cutoff in meters
    : return: dict with position_ospa_m and position_ospa_cutoff_m
    """
    var_num = len(var_true_positions)
    var_spans = None
    if var_span is not None:
        var_spans = np.asarray(var_span, dtype=np.float64)
        if var_spans.ndim == 1:
            var_spans = np.tile(var_spans, (var_num, 1))
    var_distances, var_cutoffs = [], []
    for var_idx in range(var_num):
        if var_cutoff_m is not None:
            var_cutoff = float(var_cutoff_m)
        elif var_spans is not None:
            var_cutoff = 0.5 * float(room_diagonal_m(var_spans[var_idx]))
        else:
            raise ValueError("ospa_position_metrics needs var_span or var_cutoff_m")
        var_distances.append(ospa_distance_m(var_pred_positions[var_idx],
                                             var_true_positions[var_idx], var_cutoff))
        var_cutoffs.append(var_cutoff)
    return {
        "position_ospa_m": float(np.mean(var_distances)) if var_distances else float("nan"),
        "position_ospa_cutoff_m": float(np.mean(var_cutoffs)) if var_cutoffs else float("nan"),
    }


def position_error_metrics(var_pred_positions, var_true_positions):
    """
    [description]
    : localization error of a layout-free prediction, in meters. Predicted peaks are matched to the
      true occupied positions one-to-one with a minimum-cost assignment (Hungarian); an unmatched
      position costs the centered frame diagonal (sqrt(2) * 32 m), so a missing or spurious peak is
      penalized as a full-frame miss rather than ignored.
    : var_pred_positions: list of (M, 2) predicted peak positions in meters, one per sample
    : var_true_positions: list of (K, 2) true positions in meters, one per sample
    : return: dict with the mean per-true-position error, the fraction of true positions left
      unmatched, and the fraction of predicted peaks that are spurious (over-prediction)
    """
    var_penalty = float(np.hypot(*TX_FRAME_SPAN_M))
    var_errors, var_misses, var_spurious, var_true_total = [], 0, 0, 0
    for var_pred, var_true in zip(var_pred_positions, var_true_positions):
        var_pred = np.asarray(var_pred, dtype=np.float64).reshape(-1, 2)
        var_true = np.asarray(var_true, dtype=np.float64).reshape(-1, 2)
        var_true_total += len(var_true)
        if len(var_true) == 0:
            # every peak on an empty frame is spurious
            var_spurious += len(var_pred)
            continue
        if len(var_pred) == 0:
            var_errors.extend([var_penalty] * len(var_true))
            var_misses += len(var_true)
            continue
        var_size = max(len(var_true), len(var_pred))
        var_cost = np.full((var_size, var_size), var_penalty)
        var_cost[:len(var_true), :len(var_pred)] = cdist(var_true, var_pred)
        var_rows, var_cols = linear_sum_assignment(var_cost)
        for var_row, var_col in zip(var_rows, var_cols):
            if var_row >= len(var_true):
                # an extra predicted peak matched to a dummy true position
                var_spurious += 1
                continue
            var_cost_value = float(var_cost[var_row, var_col])
            var_errors.append(var_cost_value)
            var_misses += int(var_cost_value >= var_penalty - 1e-9)
    return {
        "position_error_m": float(np.mean(var_errors)) if var_errors else float("nan"),
        "position_miss_rate": float(var_misses / var_true_total) if var_true_total else float("nan"),
        "position_false_positive_rate": (float(var_spurious / var_true_total)
                                         if var_true_total else float("nan")),
    }


def _binary_f1(var_true, var_pred):
    """
    [description]
    : F1 of two boolean arrays, 0.0 when there is nothing positive to score.
    """
    var_true = np.asarray(var_true, dtype=bool)
    var_pred = np.asarray(var_pred, dtype=bool)
    var_tp = float(np.sum(var_true & var_pred))
    var_fp = float(np.sum(~var_true & var_pred))
    var_fn = float(np.sum(var_true & ~var_pred))
    var_precision = var_tp / (var_tp + var_fp) if (var_tp + var_fp) > 0 else 0.0
    var_recall = var_tp / (var_tp + var_fn) if (var_tp + var_fn) > 0 else 0.0
    return (2 * var_precision * var_recall / (var_precision + var_recall)
            if (var_precision + var_recall) > 0 else 0.0)


def count_metrics(var_true_count, var_pred_count,
                  var_true_occupancy=None, var_pred_occupancy=None,
                  var_threshold=0.5, var_num_classes=6):
    """
    [description]
    : group-count metrics: exact-count accuracy, balanced (macro) count accuracy, count MAE,
      per-location occupancy accuracy/F1 and per-count accuracy. balanced_accuracy is the macro-average
      of the per-count accuracy over the classes present, i.e. the empty class counts as much as the
      crowded ones; it drives threshold calibration and checkpoint selection.
    : var_true_occupancy / var_pred_occupancy: optional (N, num_locations) occupancy targets and
      predicted probabilities. When supplied, the occupancy metrics are computed over every
      (sample, location) cell with var_pred_occupancy binarized at var_threshold. Room-level presence
      ("is anyone in the room") is deliberately not reported: 94.7% of WiMANS frames contain someone,
      so always answering "yes" already scores 0.947 accuracy / 0.973 F1 and the metric hides every
      per-location error.
    : var_threshold: occupancy decision threshold used to binarize var_pred_occupancy.
    """
    var_true_count = np.asarray(var_true_count).astype(int)
    var_pred_count = np.asarray(var_pred_count).astype(int)
    var_exact = float(np.mean(var_true_count == var_pred_count))
    var_mae = float(np.mean(np.abs(var_true_count - var_pred_count)))
    #
    # per-location occupancy: which of the room's locations are occupied
    if var_true_occupancy is not None and var_pred_occupancy is not None:
        var_true_occ = np.asarray(var_true_occupancy) > 0.5
        var_pred_occ = np.asarray(var_pred_occupancy) > var_threshold
        var_occ_acc = float(np.mean(var_true_occ == var_pred_occ))
        var_occ_f1 = _binary_f1(var_true_occ, var_pred_occ)
    else:
        var_occ_acc, var_occ_f1 = float("nan"), float("nan")
    var_per_class = {}
    for var_class in range(var_num_classes):
        var_sel = var_true_count == var_class
        var_per_class[var_class] = float(np.mean(var_pred_count[var_sel] == var_class)) if var_sel.any() else 0.0
    
    # macro-average over the count classes actually present: weights the rare empty class as heavily
    # as the crowded one
    var_present = [var_class for var_class in range(var_num_classes) if np.any(var_true_count == var_class)]
    var_balanced = float(np.mean([var_per_class[var_class] for var_class in var_present])) if var_present else 0.0
    return {
        "accuracy": var_exact,
        "balanced_accuracy": var_balanced,
        "mae": var_mae,
        "occupancy_accuracy": var_occ_acc,
        "occupancy_f1": var_occ_f1,
        "per_class_accuracy": var_per_class,
    }


def predict_counts(var_occupancy, var_threshold=0.5):
    """
    [description]
    : binarize the per-location occupancy at a threshold and count the occupied locations. This is
      the decision rule behind the reported count: a location is occupied when its sigmoid output
      clears the threshold.
    [parameter]
    : var_occupancy: numpy array (N, num_locations) of occupancy probabilities
    : var_threshold: float, occupancy decision threshold
    [return]
    : numpy array (N,) of integer predicted counts
    """
    return (np.asarray(var_occupancy) > var_threshold).sum(axis=1)


def predict_counts_staged(var_occupancy, var_map_max, var_count_threshold, var_empty_threshold=None):
    """
    [description]
    : two-stage count decision. Stage 1 (empty gate): a sample whose density-map maximum is below
      var_empty_threshold is predicted empty, whatever its per-location readouts say. Stage 2: the
      remaining samples are counted by binarizing the per-location occupancy at var_count_threshold.
      The gate decouples "is the room empty" from "how many locations are occupied", which stops a
      raised map floor under domain shift from turning every empty frame into a count >= 1.
      With var_empty_threshold=None this is exactly the single-threshold rule of predict_counts.
    : var_occupancy: numpy array (N, num_locations) of per-location occupancy values
    : var_map_max: numpy array (N,) per-sample maximum of the density map
    : return: numpy array (N,) of integer predicted counts
    """
    var_counts = predict_counts(var_occupancy, var_count_threshold)
    if var_empty_threshold is not None:
        var_counts = np.where(np.asarray(var_map_max) < var_empty_threshold, 0, var_counts)
    return var_counts


def density_map_maxima(var_density):
    """
    [description]
    : per-sample maximum of an (N, H, W) density map (numpy array or torch tensor), the statistic the
      empty gate thresholds.
    : return: numpy array (N,)
    """
    if torch.is_tensor(var_density):
        return var_density.flatten(1).amax(1).cpu().numpy()
    var_density = np.asarray(var_density)
    return var_density.reshape(len(var_density), -1).max(axis=1)


def _balanced_accuracy(var_true_count, var_pred_count, var_num_classes, var_min_class=0):
    """
    [description]
    : macro-average of the per-count-class accuracy over the classes present in var_true_count at or
      above var_min_class. Unlike overall exact-count accuracy it weights the rare empty class as
      heavily as the crowded ones.
    """
    var_present = [var_class for var_class in range(var_min_class, var_num_classes)
                   if np.any(var_true_count == var_class)]
    if not var_present:
        return 0.0
    return float(np.mean([np.mean(var_pred_count[var_true_count == var_class] == var_class)
                          for var_class in var_present]))


def _finite_or_nan(var_value):
    """
    [description]
    : float(value), or nan when the value is None or not finite, so a disabled/degenerate threshold can
      still be logged and plotted.
    """
    if var_value is None:
        return float("nan")
    var_value = float(var_value)
    return var_value if np.isfinite(var_value) else float("nan")


def _ema_update(var_prev, var_value, var_decay):
    """
    [description]
    : one EMA step. Returns var_prev unchanged when var_value is missing/non-finite, so a degenerate
      per-epoch value (e.g. an empty-gate threshold of +-inf) cannot poison the whole smoothed curve.
    """
    if var_value is None or not np.isfinite(float(var_value)):
        return var_prev if var_prev is not None else float("nan")
    if var_prev is None:
        return float(var_value)
    return var_decay * float(var_value) + (1.0 - var_decay) * var_prev


def calibrate_count_threshold(var_occupancy, var_true_count,
                              var_grid=np.linspace(0.05, 0.99, 95), var_nonempty_only=True):
    """
    [description]
    : pick the occupancy threshold (stage 2) that maximizes the balanced per-count accuracy on the
      split. With var_nonempty_only the empty frames are excluded, because stage 1 already decides
      those, leaving the threshold free to separate counts 1..5. The sweep reaches 0.99 so a strict
      "only count a location when confident" rule is reachable. Ties go to the threshold closest to the
      neutral 0.5, so a small validation split cannot drag the decision boundary to an extreme.
    : return: (threshold, balanced_accuracy) at the best threshold
    """
    var_true_count = np.asarray(var_true_count).astype(int)
    var_occupancy = np.asarray(var_occupancy)
    var_num_classes = preset["nn"]["num_count_classes"]
    var_min_class = 1 if var_nonempty_only else 0
    var_sel = var_true_count >= var_min_class
    if not var_sel.any():
        return 0.5, 0.0
    var_occ_sel, var_true_sel = var_occupancy[var_sel], var_true_count[var_sel]
    var_best_threshold, var_best_score = 0.5, -1.0
    for var_threshold in var_grid:
        var_score = _balanced_accuracy(var_true_sel, predict_counts(var_occ_sel, var_threshold),
                                       var_num_classes, var_min_class)
        if (var_score > var_best_score
                or (var_score == var_best_score
                    and abs(var_threshold - 0.5) < abs(var_best_threshold - 0.5))):
            var_best_threshold, var_best_score = float(var_threshold), var_score
    return var_best_threshold, var_best_score


def calibrate_empty_threshold(var_map_max, var_true_count, var_grid=None):
    """
    [description]
    : pick the empty-gate threshold (stage 1): a sample is predicted empty when its density-map maximum
      is below the threshold. Candidate thresholds are swept over the observed maxima and the one
      maximizing the balanced accuracy of the empty / non-empty decision is kept. Calibrating the gate
      on the map maximum, rather than on the five per-location readouts, is what makes it robust to the
      readout scale drifting between rooms.
    : return: (threshold, balanced_accuracy). With no empty (or no non-empty) frames in the split the
      threshold degenerates to -inf (gate never fires) or +inf (always empty) and the score is 0.0.
    """
    var_map_max = np.asarray(var_map_max, dtype=np.float64)
    var_is_empty = np.asarray(var_true_count).astype(int) == 0
    if not var_is_empty.any():
        return -np.inf, 0.0
    if var_is_empty.all():
        return np.inf, 0.0
    if var_grid is None:
        var_lo, var_hi = float(var_map_max.min()), float(var_map_max.max())
        var_grid = np.linspace(var_lo, var_hi, 201)
    var_best_threshold, var_best_score, var_best_margin = float(var_grid[0]), -1.0, -1.0
    for var_threshold in var_grid:
        var_pred_empty = var_map_max < var_threshold
        var_score = 0.5 * (np.mean(var_pred_empty[var_is_empty])
                           + np.mean(~var_pred_empty[~var_is_empty]))
        # among the thresholds that separate equally well, keep the one furthest from any sample, so
        # the gate sits in the middle of the gap instead of on its edge
        var_margin = float(np.min(np.abs(var_map_max - var_threshold)))
        if (var_score > var_best_score
                or (var_score == var_best_score and var_margin > var_best_margin)):
            var_best_threshold, var_best_score, var_best_margin = (
                float(var_threshold), float(var_score), var_margin)
    return var_best_threshold, var_best_score


def resolve_count_decision(var_occupancy, var_true_count, var_map_max):
    """
    [description]
    : the two-stage count decision used for the reported metrics: (empty-gate threshold, occupancy
      threshold). preset["density"]["empty_threshold"] and preset["density"]["eval_threshold"] pin the
      two thresholds; otherwise they are calibrated on the given split with the balanced objective.
      preset["density"]["staged_count"] enables the gate: only an explicit False disables it (single
      occupancy threshold, calibrated on every frame); True, None and an absent key all keep the gate
      and calibrate it. None is the preset's documented "calibrate" value, so it must not be read as
      falsy -- doing that silently disables the gate AND sets nonempty_only=False, which is the
      single-threshold behaviour False is meant to select. Pinning matters for hyperparameter search:
      calibrating on the split that is then scored is optimistic and lets a config win by fitting the
      sweep rather than the model.
    : return: (empty_threshold or None, count_threshold)
    """
    var_true_count = np.asarray(var_true_count).astype(int)
    # None means "calibrate the gate", False means "disable it"
    var_staged = preset["density"].get("staged_count", True) is not False
    
    var_fixed_count = preset["density"].get("eval_threshold")
    if var_fixed_count is not None:
        var_count_threshold = float(var_fixed_count)
    else:
        var_count_threshold = calibrate_count_threshold(
            var_occupancy, var_true_count, var_nonempty_only=var_staged)[0]
    var_empty_threshold = None
    if var_staged:
        var_fixed_empty = preset["density"].get("empty_threshold")
        if var_fixed_empty is not None:
            var_empty_threshold = float(var_fixed_empty)
        else:
            var_empty_threshold = calibrate_empty_threshold(var_map_max, var_true_count)[0]
    return var_empty_threshold, var_count_threshold


def layout_free_calibration(var_valid_density, var_true_count):
    """
    [description]
    : calibrate the two layout-free count rules on the validation split, from the predicted maps alone
      (no room layout involved):
      - peak_threshold: a peak counts when its value is strictly above it. Swept over the midpoints of
        the observed peak values, keeping the one that maximizes balanced count accuracy, so the
        threshold can be raised until a near-empty map yields no peaks.
      - per_person_mass: the map mass one person contributes. The value that minimizes the count MAE
        of round(map_sum / mass) on the validation split, grid-searched between the observed
        mass-per-person ratios. A plain median is biased low when occupied locations sit near the
        frame edge (their kernel is clipped), so rounding under-counts those frames.
    : var_valid_density: numpy (N, H, W) predicted maps of the validation split
    : var_true_count: (N,) integer true counts
    : return: (peak_threshold, per_person_mass)
    """
    var_true_count = np.asarray(var_true_count).astype(int)
    var_num_classes = preset["nn"]["num_count_classes"]
    var_threshold_frac = preset["density"]["peak_threshold"]
    var_peak_values, var_map_sum = [], []
    for var_map in np.asarray(var_valid_density):
        var_peak_values.append(_peaks_with_values(var_map, var_threshold_frac, 0.0)[1])
        var_map_sum.append(float(np.sum(var_map)))
    var_map_sum = np.asarray(var_map_sum, dtype=np.float64)
    #
    # candidates sit between the observed peak values, plus one below the smallest (count everything)
    # and one above the largest (count nothing)
    var_all_values = np.concatenate(var_peak_values) if var_peak_values else np.zeros((0,), dtype=np.float32)
    if len(var_all_values):
        var_sorted = np.unique(var_all_values)
        var_candidates = np.concatenate([[var_sorted[0] - 1.0],
                                         (var_sorted[:-1] + var_sorted[1:]) / 2.0,
                                         [var_sorted[-1] + 1.0]])
    else:
        var_candidates = np.array([1e-6])
    var_best_threshold, var_best_score, var_best_margin = float(var_candidates[0]), -1.0, -1.0
    for var_threshold in var_candidates:
        var_counts = np.array([int(np.sum(var_values > var_threshold)) for var_values in var_peak_values])
        var_score = _balanced_accuracy(var_true_count, var_counts, var_num_classes, 0)
        var_margin = (float(np.min(np.abs(var_all_values - var_threshold))) if len(var_all_values)
                      else float("inf"))
        if (var_score > var_best_score
                or (var_score == var_best_score and var_margin > var_best_margin)):
            var_best_threshold, var_best_score, var_best_margin = float(var_threshold), var_score, var_margin
    var_nonempty = var_true_count > 0
    if var_nonempty.any():
        # grid-search the mass that minimizes the count MAE: a plain median of map_sum/count is
        # biased low when the occupied locations sit near the frame edge (their kernel is clipped),
        # so rounding under-counts those frames; the grid picks the value that balances the error
        var_ratios = var_map_sum[var_nonempty] / var_true_count[var_nonempty]
        var_lo, var_hi = float(var_ratios.min()), float(var_ratios.max())
        var_candidates = (np.linspace(var_lo * 0.5, var_hi * 1.5, 400)
                          if var_hi > var_lo else np.array([var_lo]))
        var_mass, var_best_mae = float(var_candidates[0]), np.inf
        for var_candidate in var_candidates:
            var_mae = float(np.mean(np.abs(np.round(var_map_sum / var_candidate) - var_true_count)))
            if var_mae < var_best_mae:
                var_mass, var_best_mae = float(var_candidate), var_mae
    else:
        var_mass = float(var_map_sum.max()) if len(var_map_sum) else 1.0
    var_mass = max(var_mass, 1e-6)
    return var_best_threshold, var_mass


def layout_free_counts(var_density, var_peak_threshold, var_mass, var_empty_threshold=None):
    """
    [description]
    : the two layout-free counts of a batch, plus the predicted peak positions.
      - peak count: number of map peaks whose value is strictly above var_peak_threshold.
      - mass count: round(map_sum / per_person_mass).
      The positions are the SAME peaks the peak count counts (the ones above var_peak_threshold), so a
      reported count and its reported positions describe one prediction. Scoring the positions on the
      looser relative-cut peak set instead makes position_error_m non-increasing in the number of
      peaks -- an extra peak only raises position_false_positive_rate, which the .txt report does not
      print -- so a diffuse map buys a better position score for free.
      Both counts are forced to 0, and the predicted positions emptied, when the map maximum is below
      var_empty_threshold (the same map-max gate the template rule uses), so the reported count and the
      "where" stay consistent: a frame the gate declares empty has neither a count nor a position.
    : var_density: numpy (N, H, W) predicted maps
    : var_peak_threshold: absolute peak value threshold from layout_free_calibration
    : var_mass: per-person map mass from layout_free_calibration
    : var_empty_threshold: optional map-max gate; None disables it
    : return: (peak_counts (N,), mass_counts (N,), peak_positions list of (M, 2) arrays in meters)
    """
    var_threshold_frac = preset["density"]["peak_threshold"]
    var_peak_counts, var_mass_counts, var_positions = [], [], []
    for var_map in np.asarray(var_density):
        var_peaks, var_values = _peaks_with_values(var_map, var_threshold_frac, 0.0)
        # one peak set for both: the peaks whose value clears the calibrated absolute threshold
        var_keep = var_values > var_peak_threshold
        var_peak_counts.append(int(var_keep.sum()))
        var_mass_counts.append(round(float(np.sum(var_map)) / var_mass))
        var_positions.append(normalized_to_meters(var_peaks[var_keep]))
    var_peak_counts = np.asarray(var_peak_counts, dtype=int)
    var_mass_counts = np.asarray(var_mass_counts, dtype=int)
    if var_empty_threshold is not None:
        var_is_empty = density_map_maxima(var_density) < var_empty_threshold
        var_peak_counts = np.where(var_is_empty, 0, var_peak_counts)
        var_mass_counts = np.where(var_is_empty, 0, var_mass_counts)
        var_positions = [np.zeros((0, 2), dtype=np.float32) if var_empty else var_pos
                         for var_empty, var_pos in zip(var_is_empty, var_positions)]
    return var_peak_counts, var_mass_counts, var_positions


def evaluate_count_rule(var_rule, var_pred_density, var_true_y, var_layout, var_kernels,
                        var_occ_threshold, var_empty_threshold,
                        var_peak_threshold=None, var_mass=None, var_span=None):
    """
    [description]
    : full metric dict of one evaluated room under the chosen count rule.
      "template": count = number of the room's known locations whose per-location occupancy readout
        clears var_occ_threshold (the original rule; needs the layout).
      "layout_free": count = number of map peaks above var_peak_threshold, with the mass count and the
        position error reported alongside; the per-location occupancy readout is still reported as an
        auxiliary metric but plays no part in the count. The empty gate (var_empty_threshold) zeroes
        both counts and drops the predicted positions of a frame it declares empty.
    : var_pred_density: numpy (N, H, W) predicted maps
    : var_true_y: (N, num_locations) 0/1 occupancy targets, or a continuous (POS, MASK) tuple
      from encode_room_positions. Continuous targets always use layout_free; template is rejected.
    : var_layout: dict of the room, used to score positions (never fed to the model); None for
      continuous targets
    : var_kernels: tensor (num_locations, H, W) used for the auxiliary occupancy readout; ignored for
      continuous targets
    : var_span: (x_span, y_span) in meters for OSPA; defaults to WIMANS_EXTENT_M
    : return: (metrics dict, extras dict with the raw occupancy / positions / counts)
    """
    var_pred_density = np.asarray(var_pred_density, dtype=np.float32)
    var_is_positions = is_position_target(var_true_y)
    if var_is_positions:
        if var_rule != "layout_free":
            raise ValueError("continuous position targets support only density.count_rule='layout_free'; "
                             "the template rule requires a room layout")
        var_true_positions_norm, var_true_mask = (
            np.asarray(var_true_y[0], dtype=np.float32),
            np.asarray(var_true_y[1], dtype=np.float32))
        var_true_count = var_true_mask.sum(axis=1).round().astype(int)
        var_occupancy = None
        var_peak_counts, var_mass_counts, var_positions = layout_free_counts(
            var_pred_density, var_peak_threshold, var_mass, var_empty_threshold)
        var_peak_metrics = count_metrics(var_true_count, var_peak_counts, None, None, var_occ_threshold)
        var_mass_metrics = count_metrics(var_true_count, var_mass_counts, None, None, var_occ_threshold)
        var_true_positions = [normalized_to_meters(
            var_true_positions_norm[var_idx][var_true_mask[var_idx] > 0.5])
            for var_idx in range(len(var_true_count))]
    else:
        var_true_y = np.asarray(var_true_y)
        var_true_count = var_true_y.sum(axis=1).round().astype(int)
        var_occupancy = sample_location_occupancy(
            torch.from_numpy(var_pred_density), torch.as_tensor(var_kernels)).numpy()
        var_map_max = density_map_maxima(var_pred_density)
        if var_rule == "template":
            var_metrics = count_metrics(
                var_true_count,
                predict_counts_staged(var_occupancy, var_map_max, var_occ_threshold,
                                      var_empty_threshold),
                var_true_y, var_occupancy, var_occ_threshold)
            return var_metrics, {"occupancy": var_occupancy}
        var_peak_counts, var_mass_counts, var_positions = layout_free_counts(
            var_pred_density, var_peak_threshold, var_mass, var_empty_threshold)
        var_peak_metrics = count_metrics(var_true_count, var_peak_counts, var_true_y,
                                         var_occupancy, var_occ_threshold)
        var_mass_metrics = count_metrics(var_true_count, var_mass_counts, None, None, var_occ_threshold)
        var_true_positions = occupancy_to_positions(var_true_y, var_layout)
    var_position_metrics = position_error_metrics(var_positions, var_true_positions)
    var_position_metrics.update(ospa_position_metrics(
        var_positions, var_true_positions,
        var_span=WIMANS_EXTENT_M if var_span is None else var_span))
    var_metrics = {
        "accuracy": var_peak_metrics["accuracy"],
        "balanced_accuracy": var_peak_metrics["balanced_accuracy"],
        "mae": var_peak_metrics["mae"],
        "per_class_accuracy": var_peak_metrics["per_class_accuracy"],
        "mass_accuracy": var_mass_metrics["accuracy"],
        "mass_balanced_accuracy": var_mass_metrics["balanced_accuracy"],
        "mass_mae": var_mass_metrics["mae"],
        "mass_per_class_accuracy": var_mass_metrics["per_class_accuracy"],
        "occupancy_accuracy": var_peak_metrics["occupancy_accuracy"],
        "occupancy_f1": var_peak_metrics["occupancy_f1"],
        **var_position_metrics,
    }
    return var_metrics, {"occupancy": var_occupancy, "positions": var_positions,
                         "peak_counts": var_peak_counts, "mass_counts": var_mass_counts,
                         "true_positions_m": var_true_positions}


def visualize_density_map(data_true_density,
                          data_pred_density,
                          save_dir,
                          var_num_samples=6,
                          var_threshold_frac=0.25,
                          var_tag="density_map",
                          var_layout=None,
                          var_true_occupancy=None,
                          var_peak_floor=None,
                          var_pred_peak_counts=None,
                          var_pred_mass_counts=None):
    """
    [description]
    : plot the ground-truth and predicted density maps for a spread of test samples (one row per
      sample, ground truth on the left, prediction on the right). Both panels share a metric axis in
      meters over the shared TX-anchored frame (x to the right, y away from the transmitter), every
      position is circled and annotated with its (x, y) in meters, and the ground-truth panel labels
      each occupied location with its WiMANS letter. The predicted and true positions are also printed
      per sample, so the comparison is readable without opening the figure. All panels share one
      colour scale, so a low-amplitude near-empty prediction is not stretched to full contrast.
    : var_layout: optional dict {letter: (x_norm, y_norm)} of the room, used to place the exact
      ground-truth positions in meters.
    : var_true_occupancy: optional (N, num_locations) 0/1 occupancy targets aligned with the density
      maps; with var_layout, the ground-truth panel shows the labelled true positions instead of the
      peaks of the rendered target.
    : var_peak_floor: optional absolute floor for the peak panels, normally the calibrated count
      threshold from resolve_count_decision. A map whose maximum is below it shows no peaks, and no
      cell below it counts, so the peak count uses the same bar as the reported count instead of the
      much looser empty-gate threshold.
    : var_pred_peak_counts / var_pred_mass_counts: optional (N,) inferred counts per sample; when
      given, the prediction panel title shows the layout-free peak count and mass count, so the figure
      states the number the model actually predicts rather than only how many circles are drawn.
    [return]
    : out_path: str, path of the saved figure
    """
    os.makedirs(save_dir, exist_ok=True)
    var_num_samples = min(var_num_samples, len(data_true_density))
    # the shared frame spans [-16, 16] m on both axes
    var_extent_m = TX_FRAME_BOUNDS_M
    # one colour scale for the whole figure, so a low-amplitude prediction reads as weak
    var_vmax = max(float(np.max(data_true_density)), float(np.max(data_pred_density)), 1e-6)
    var_abs_floor = 0.0 if var_peak_floor is None else float(var_peak_floor)
    #
    # spread the rows over the whole count range so the figure shows empty, single and crowded frames
    var_true_count = data_true_density.sum(axis=(1, 2))
    var_order = np.argsort(var_true_count)
    var_pick = var_order[np.linspace(0, len(var_order) - 1, var_num_samples).astype(int)]
    var_fig, var_axes = plt.subplots(var_num_samples, 2, figsize=(9, 3.2 * var_num_samples), squeeze=False)
    var_fig.suptitle(f"Density map - ground truth vs prediction (env {var_tag}, axes in meters)")
    for var_row, var_idx in enumerate(var_pick):
        var_true_occ = None if var_true_occupancy is None else np.asarray(var_true_occupancy)[var_idx]
        var_peak_count_row = (None if var_pred_peak_counts is None
                              else int(np.asarray(var_pred_peak_counts)[var_idx]))
        var_mass_count_row = (None if var_pred_mass_counts is None
                              else int(np.asarray(var_pred_mass_counts)[var_idx]))
        var_maps = ((data_true_density[var_idx], "ground truth", var_true_occ),
                    (data_pred_density[var_idx], "prediction", None))
        var_true_pos, var_pred_pos = None, None
        for var_col, (var_map, var_title, var_occ) in enumerate(var_maps):
            var_ax = var_axes[var_row][var_col]
            # origin="lower" puts y away from the transmitter upward, matching the shared frame; the
            # extent maps the grid onto meters so the scatter below can use meter coordinates directly
            var_ax.imshow(var_map, origin="lower", cmap="viridis", vmin=0, vmax=var_vmax,
                          extent=var_extent_m, aspect="equal")
            var_ax.set_xticks(np.arange(TX_FRAME_BOUNDS_M[0], TX_FRAME_BOUNDS_M[1] + 1e-6, 4.0))
            var_ax.set_yticks(np.arange(TX_FRAME_BOUNDS_M[2], TX_FRAME_BOUNDS_M[3] + 1e-6, 4.0))
            var_ax.set_xlabel("x (m)")
            var_ax.set_ylabel("y (m)")
            var_positions_m, var_labels = _panel_positions_meters(
                var_map, var_threshold_frac, var_layout, var_occ, var_abs_floor)
            if len(var_positions_m):
                var_ax.scatter(var_positions_m[:, 0], var_positions_m[:, 1],
                               s=90, facecolors="none", edgecolors="red", linewidths=1.5)
                for var_pos, var_label in zip(var_positions_m, var_labels):
                    var_prefix = f"{var_label} " if var_label else ""
                    var_ax.annotate(f"{var_prefix}({var_pos[0]:.2f}, {var_pos[1]:.2f}) m",
                                    (var_pos[0], var_pos[1]), textcoords="offset points", xytext=(6, 6),
                                    fontsize=7, color="red")
            var_ax.set_title(f"{var_title} - {len(var_positions_m)} "
                             + (("location" if len(var_positions_m) == 1 else "locations")
                                if var_occ is not None
                                else ("peak" if len(var_positions_m) == 1 else "peaks")))
            if var_title == "ground truth":
                var_true_pos = var_positions_m
            else:
                var_pred_pos = var_positions_m
                if var_peak_count_row is not None:
                    var_count_note = f"count {var_peak_count_row}"
                    if var_mass_count_row is not None:
                        var_count_note += f", mass {var_mass_count_row}"
                    var_ax.set_title(f"{var_ax.get_title()} ({var_count_note})")
        print(f"  [sample {var_idx}] true {_format_positions_meters(var_true_pos)} m | "
              f"pred {_format_positions_meters(var_pred_pos)} m"
              + (f" | count peaks {var_peak_count_row} mass {var_mass_count_row}"
                 if var_peak_count_row is not None else ""))
    var_fig.tight_layout(rect=[0, 0, 1, 0.96])
    var_out_path = os.path.join(save_dir, f"density_map_{var_tag}.png")
    var_fig.savefig(var_out_path, dpi=120)
    plt.close(var_fig)
    return var_out_path


#
# ---------------------------------------------------------------------------------------------- #
# --------------------------------------------- training --------------------------------------- #
#
#
def count_class_sampling_weights(data_set):
    """
    [description]
    : per-sample sampling weight that equalizes the count classes (0..num_count_classes-1), so the
      rare empty-room (count-0) frames are drawn as often as every other class. WiMANS has only 5.3%
      count-0 frames per room (99 of 1881), so a plain shuffle lets the model pay almost no price for
      never predicting an empty room. Inverse-frequency weighting fixes that without discarding any
      data, unlike undersampling the non-empty classes.
    : data_set: TensorDataset of (CSI, occupancy), or a Subset / ConcatDataset of one.
    : return: numpy array (N,) of non-negative sampling weights
    """
    var_count = _dataset_count_classes(data_set)
    var_num_classes = preset["nn"]["num_count_classes"]
    var_freq = np.bincount(var_count, minlength=var_num_classes).astype(np.float64)
    var_inverse = np.where(var_freq > 0, 1.0 / np.maximum(var_freq, 1.0), 0.0)
    return var_inverse[var_count]


def _dataset_count_classes(data_set):
    """
    [description]
    : count class (0..5) of every sample in a TensorDataset, Subset or ConcatDataset of them.
    : return: numpy array (N,) of ints
    """
    if isinstance(data_set, torch.utils.data.ConcatDataset):
        return np.concatenate([_dataset_count_classes(var_part) for var_part in data_set.datasets])
    if isinstance(data_set, torch.utils.data.Subset):
        return _dataset_count_classes(data_set.dataset)[data_set.indices]
    return data_set.tensors[1].sum(axis=1).round().long().numpy()


def set_count_sampling_weights(data_set):
    """
    [description]
    : per-sample sampling weight that equalizes the count classes (0..num_count_classes-1) for the
      coordinate/set head. The same measure as count_class_sampling_weights, which applies it to the
      density head: WiMANS has only 5.3% count-0 frames per room, so a plain shuffle lets the set head
      pay almost no price for never predicting an empty room. Inverse-frequency weighting fixes that
      without discarding data.
    : data_set: TensorDataset of (CSI, positions, mask) or (CSI, positions, mask, room), or a Subset /
      ConcatDataset of one. The mask is the per-sample slot-validity vector, so its sum is the count.
    : return: numpy array (N,) of non-negative sampling weights
    """
    var_count = _set_count_classes(data_set)
    var_num_classes = preset["nn"]["num_count_classes"]
    var_freq = np.bincount(var_count, minlength=var_num_classes).astype(np.float64)
    var_inverse = np.where(var_freq > 0, 1.0 / np.maximum(var_freq, 1.0), 0.0)
    return var_inverse[var_count]


def _set_count_classes(data_set):
    """
    [description]
    : count class (0..5) of every sample in a TensorDataset, Subset or ConcatDataset of them carrying
      the set head's (CSI, positions, mask[, room]) tuple. Mirrors _dataset_count_classes, which reads
      the density head's occupancy vector instead.
    : return: numpy array (N,) of ints
    """
    if isinstance(data_set, torch.utils.data.ConcatDataset):
        return np.concatenate([_set_count_classes(var_part) for var_part in data_set.datasets])
    if isinstance(data_set, torch.utils.data.Subset):
        return _set_count_classes(data_set.dataset)[data_set.indices]
    return data_set.tensors[2].sum(axis=1).round().long().numpy()


def save_density_checkpoint(model, var_x_shape, var_env, save_path, var_tag="model"):
    """
    [description]
    : save a trained density model together with the metadata needed to rebuild it, so a live CSI
      capture can be run through it later (scripts/run_pcap_inference.py).
    : return: str, path of the saved checkpoint
    """
    from src.models.bce_that import resolve_encoder_norm
    os.makedirs(save_path, exist_ok=True)
    var_out_path = os.path.join(save_path, f"{var_tag}.pth")
    torch.save({
        # Dispatcher key for src.models.checkpoints.load_cross_domain_model; the DEM variant is the
        # same module with a raw output head, so it is told apart by output_mode.
        "model_name": "density_map_dem" if model.output_mode == "raw" else "density_map",
        "head": "density",
        "model_state_dict": model.state_dict(),
        "x_shape": tuple(var_x_shape),
        "layout_name": var_env,
        "grid_size": model.grid_size,
        "sigma": preset["density"]["sigma"],
        "coordinate_frame": tx_frame_metadata(),
        "decoder_hidden": model.hidden_dim,
        "decoder_dropout": model.dropout,
        "output_mode": model.output_mode,
        "location_names": list(model.location_names),
        # The backbone and the encoder CNN norm are read from the preset by DensityMapNet (and
        # make_channel_norm), so they are not recoverable from the weights alone. Record them or a
        # reload cannot rebuild the module a checkpoint trained with nn.backbone=thatv* or a
        # non-batch nn.encoder_norm describes (load_density_checkpoint still infers them for
        # checkpoints written before this key existed).
        "backbone": preset["nn"].get("backbone", "default"),
        "encoder_norm": resolve_encoder_norm(),
        "embedding_dim": model.decoder_fc[0].in_features,
    }, var_out_path)
    print(f"  Checkpoint saved to {var_out_path}")
    return var_out_path


def infer_backbone_from_state_dict(var_state_dict):
    """
    [description]
    : recover the nn.backbone string a checkpoint was trained with from its parameter names. The
      THATV features leave unambiguous names, so the ablation string is exact; a state dict with THAT
      encoders but none of them is "default", and one with no THAT encoders is the AMAR CNN ("cnn").
      Needed for checkpoints written before save_density_checkpoint recorded "backbone".
    : return: str, a value DensityMapNet accepts as nn.backbone
    """
    var_keys = set(var_state_dict)
    var_use_stats = "backbone.layer_stats.0.weight" in var_keys
    var_use_tokens = "backbone.layer_left_cnn_0.layer_conv.weight" in var_keys
    var_use_pool = "backbone.layer_pool_proj.weight" in var_keys
    if not (var_use_stats or var_use_tokens or var_use_pool):
        return ("default" if "backbone.layer_left_encoder.0.layer_norm_0.weight" in var_keys
                else "cnn")
    var_disabled = [var_name for var_name, var_on in
                    (("stats", var_use_stats), ("tokens", var_use_tokens), ("pool", var_use_pool))
                    if not var_on]
    return "thatv" if not var_disabled else "thatv-" + ",".join("no" + var_name for var_name in var_disabled)


def infer_encoder_norm_from_state_dict(var_state_dict):
    """
    [description]
    : "batch" when the encoder CNN branches carry BatchNorm running statistics, else a sample-wise
      norm. GroupNorm and LayerNorm share parameter names and shapes, so either rebuilds the weights
      identically; "group" is returned as the representative. Needed for checkpoints written before
      save_density_checkpoint recorded "encoder_norm".
    : return: str
    """
    return ("batch"
            if "backbone.layer_left_encoder.0.layer_cnn.0.1.running_mean" in set(var_state_dict)
            else "group")


def load_density_checkpoint(var_checkpoint_path, var_device, var_backbone=None, var_encoder_norm=None):
    """
    [description]
    : rebuild the DensityMapNet a checkpoint describes and load its weights. backbone and encoder norm
      come from the checkpoint when present, else from the state-dict keys (see the infer_* helpers),
      else the current preset; an explicit var_backbone / var_encoder_norm wins over all three.
    : return: (model in eval mode, checkpoint dict)
    """
    # local import: density_map imports this module's helpers, so importing the architecture at
    # module scope would make the pair circular.
    from src.models.density_map import DensityMapNet
    var_checkpoint = torch.load(var_checkpoint_path, map_location=var_device)
    if var_checkpoint.get("coordinate_frame") != tx_frame_metadata():
        raise ValueError(
            f"density checkpoint {var_checkpoint_path!r} was trained under coordinate frame "
            f"{var_checkpoint.get('coordinate_frame')!r}, not the current centered TX frame "
            f"{tx_frame_metadata()!r}; retrain it before scoring")
    var_state_dict = var_checkpoint["model_state_dict"]
    var_backbone = (var_backbone or var_checkpoint.get("backbone")
                    or infer_backbone_from_state_dict(var_state_dict))
    var_encoder_norm = (var_encoder_norm or var_checkpoint.get("encoder_norm")
                        or infer_encoder_norm_from_state_dict(var_state_dict))
    # DensityMapNet reads the backbone from the preset and make_channel_norm reads the encoder norm
    # from the preset or the AMAR_ENCODER_NORM env, so set both before constructing; the env var is
    # set too so a stale export cannot rebuild a different norm than the checkpoint was trained with.
    preset["nn"]["backbone"] = var_backbone
    preset["nn"]["encoder_norm"] = var_encoder_norm
    os.environ["AMAR_ENCODER_NORM"] = var_encoder_norm
    var_layout_name = var_checkpoint["layout_name"]
    var_layout = (preset["layouts"].get(var_layout_name)
                  or preset["layouts"][preset["data"]["environment"][0]])
    var_model = DensityMapNet(tuple(var_checkpoint["x_shape"]), var_layout,
                              embedding_dim=var_checkpoint.get("embedding_dim", 100),
                              grid_size=var_checkpoint["grid_size"],
                              hidden_dim=var_checkpoint.get("decoder_hidden"),
                              sigma=var_checkpoint["sigma"],
                              dropout=var_checkpoint.get("decoder_dropout"),
                              var_output_mode=var_checkpoint.get("output_mode", "probability")).to(var_device)
    var_model.load_state_dict(var_state_dict)
    var_model.eval()
    return var_model, var_checkpoint


def plot_training_curves(var_history, var_save_path, var_tag="training"):
    """
    [description]
    : write the per-epoch training history to a PNG and a CSV. Called after every epoch by
      src.train.train_density, so both files on disk always show the run so far and can be opened
      while the training is still going, without needing a display on the training node.
    : var_history: dict of metric name -> list, one entry per epoch (see src.train.train_density).
    : var_save_path: directory of the run; nothing is written when it is None or empty.
    : var_tag: filename prefix, e.g. "train_r0" or "student_empty_room_r0".
    : return: (png path, csv path), or None when there is nothing to plot.
    """
    if not var_save_path or not var_history.get("epoch"):
        return None
    os.makedirs(str(var_save_path), exist_ok=True)
    #
    # (panel title, y label, [(history key, legend label, line style)])
    var_panels = [
        ("train loss (epoch mean)", "loss", [("train_loss", "train_loss", "-")]),
        ("valid loss (fixed batch)", "loss", [("valid_loss", "valid_loss", "-")]),
        ("distillation term", "KD",
         [("train_kd", "train_kd", "-"), ("valid_kd", "valid_kd", "--")]),
        ("valid exact-count accuracy", "accuracy",
         [("valid_accuracy", "raw", "-"), ("valid_accuracy_smoothed", "smoothed (EMA)", "--")]),
        ("valid balanced accuracy (selection)", "balanced acc",
         [("valid_balanced_accuracy", "raw", "-"),
          ("valid_balanced_accuracy_smoothed", "smoothed (EMA)", "--")]),
        ("valid count MAE", "MAE",
         [("valid_mae", "raw", "-"), ("valid_mae_smoothed", "smoothed (EMA)", "--")]),
        ("valid occupancy accuracy", "accuracy",
         [("valid_occupancy_accuracy", "raw", "-"),
          ("valid_occupancy_accuracy_smoothed", "smoothed (EMA)", "--")]),
        ("valid occupancy F1", "F1",
         [("valid_occupancy_f1", "raw", "-"), ("valid_occupancy_f1_smoothed", "smoothed (EMA)", "--")]),
        ("occupancy threshold", "threshold",
         [("valid_occupancy_threshold", "raw", "-"),
          ("valid_occupancy_threshold_smoothed", "smoothed (EMA)", "--")]),
        ("empty-gate threshold", "map max threshold",
         [("valid_empty_threshold", "raw", "-"),
          ("valid_empty_threshold_smoothed", "smoothed (EMA)", "--")]),
        ("peak threshold (layout-free)", "peak value",
         [("valid_peak_threshold", "raw", "-"),
          ("valid_peak_threshold_smoothed", "smoothed (EMA)", "--")]),
        ("learning rate", "lr", [("learning_rate", "lr", "-")]),
    ]
    var_epochs = var_history["epoch"]
    var_fig, var_axes = plt.subplots(3, 4, figsize=(20, 12), squeeze=False)
    var_flat_axes = var_axes.ravel()
    for var_ax, (var_title, var_ylabel, var_series) in zip(var_flat_axes, var_panels):
        for var_key, var_label, var_style in var_series:
            var_ax.plot(var_epochs, var_history[var_key], var_style, label=var_label)
        var_ax.set_title(var_title)
        var_ax.set_xlabel("epoch")
        var_ax.set_ylabel(var_ylabel)
        var_ax.grid(alpha=0.3)
        var_ax.legend(fontsize=8)
    for var_ax in var_flat_axes[len(var_panels):]:
        var_ax.axis("off")
    var_fig.suptitle(f"{var_tag} - metrics evolution")
    var_fig.tight_layout(rect=[0, 0, 1, 0.95])
    var_png = os.path.join(str(var_save_path), f"{var_tag}_curves.png")
    var_fig.savefig(var_png, dpi=110)
    plt.close(var_fig)
    #
    # the CSV mirrors the figure, one row per epoch, so the numbers survive the run
    var_csv = os.path.join(str(var_save_path), f"{var_tag}_curves.csv")
    var_keys = ["epoch"] + [var_key for _, _, var_series in var_panels for var_key, _, _ in var_series]
    with open(var_csv, "w", newline="") as var_file:
        var_writer = csv.writer(var_file)
        var_writer.writerow(var_keys)
        for var_row in range(len(var_epochs)):
            var_writer.writerow([var_history[var_key][var_row] for var_key in var_keys])
    return var_png, var_csv



# ----------------------------- coordinate-head helpers ---------------------------------------- #


def occupancy_to_position_batch(var_occupancy, var_layout):
    """
    [description]
    : turn a batch of per-location occupancy vectors into the fixed-size position set the coordinate
      head regresses: (positions (N, K, 2) normalized to the shared frame, mask (N, K)), K the largest
      count in the batch, unused slots masked out.
    : var_occupancy: (N, num_locations) array of 0/1 entries
    : var_layout: dict {letter: (x_norm, y_norm)}
    : return: (pos (N, K, 2) float32, mask (N, K) float32)
    """
    var_names = sorted(var_layout)
    var_occ = np.asarray(var_occupancy)
    var_k = max(1, round(float(var_occ.sum(axis=1).max())))
    var_pos = np.zeros((len(var_occ), var_k, 2), dtype=np.float32)
    var_mask = np.zeros((len(var_occ), var_k), dtype=np.float32)
    for var_i, var_row in enumerate(var_occ):
        var_pts = [tx_layout_units_to_normalized(var_layout[var_name])
                   for var_name, var_flag in zip(var_names, var_row) if var_flag > 0.5]
        for var_j, var_pt in enumerate(var_pts[:var_k]):
            var_pos[var_i, var_j] = var_pt
            var_mask[var_i, var_j] = 1.0
    return var_pos, var_mask


def calibrate_coord_threshold(var_obj, var_true_count, var_grid=np.linspace(0.05, 0.95, 19),
                              var_nonempty_only=False):
    """
    [description]
    : pick the objectness threshold (stage 2) whose selected-query count maximizes the balanced
      per-count accuracy on the split, so the count decision is calibrated rather than fixed. With
      var_nonempty_only the empty frames are excluded, because stage 1 already decides those, leaving
      the threshold free to separate counts 1..num_queries. Ties go to the threshold closest to the
      neutral 0.5, so a small validation split cannot drag the decision boundary to an extreme.
    : var_obj: (N, num_queries) objectness logits
    : return: (threshold, balanced_accuracy)
    """
    var_prob = 1.0 / (1.0 + np.exp(-np.asarray(var_obj, dtype=np.float64)))
    var_true_count = np.asarray(var_true_count).astype(int)
    var_num_classes = preset["nn"]["num_count_classes"]
    var_min_class = 1 if var_nonempty_only else 0
    var_sel = var_true_count >= var_min_class
    if not var_sel.any():
        return 0.5, 0.0
    var_prob_sel, var_true_sel = var_prob[var_sel], var_true_count[var_sel]
    var_best_threshold, var_best_score = float(var_grid[0]), -1.0
    for var_threshold in var_grid:
        var_counts = (var_prob_sel > var_threshold).sum(axis=1)
        var_score = _balanced_accuracy(var_true_sel, var_counts, var_num_classes, var_min_class)
        if (var_score > var_best_score
                or (var_score == var_best_score
                    and abs(var_threshold - 0.5) < abs(var_best_threshold - 0.5))):
            var_best_threshold, var_best_score = float(var_threshold), var_score
    return var_best_threshold, var_best_score


def coord_objectness_maxima(var_obj):
    """
    [description]
    : per-sample maximum objectness probability, the statistic the coordinate head's empty gate fires
      on. The analogue of density_map_maxima for the density head's map maximum.
    : var_obj: (N, num_queries) objectness logits
    : return: numpy array (N,)
    """
    var_prob = 1.0 / (1.0 + np.exp(-np.asarray(var_obj, dtype=np.float64)))
    return var_prob.max(axis=1)


def calibrate_coord_empty_threshold(var_obj, var_true_count, var_grid=None):
    """
    [description]
    : pick the empty-gate threshold (stage 1) of the coordinate head: a sample is predicted empty when
      the maximum objectness probability over its queries is below the threshold. Candidate thresholds
      are swept over the observed maxima and the one maximizing the balanced accuracy of the empty /
      non-empty decision is kept. Mirrors calibrate_empty_threshold, which does this on the density-map
      maximum; calibrating on a single pooled statistic, rather than on the per-query readouts, is what
      makes the gate robust to the objectness scale drifting between rooms.
    : return: (threshold, balanced_accuracy). With no empty (or no non-empty) frames in the split the
      threshold degenerates to -inf (gate never fires) or +inf (always empty) and the score is 0.0.
    """
    var_obj_max = coord_objectness_maxima(var_obj)
    var_is_empty = np.asarray(var_true_count).astype(int) == 0
    if not var_is_empty.any():
        return -np.inf, 0.0
    if var_is_empty.all():
        return np.inf, 0.0
    if var_grid is None:
        var_lo, var_hi = float(var_obj_max.min()), float(var_obj_max.max())
        var_grid = np.linspace(var_lo, var_hi, 201)
    var_best_threshold, var_best_score, var_best_margin = float(var_grid[0]), -1.0, -1.0
    for var_threshold in var_grid:
        var_pred_empty = var_obj_max < var_threshold
        var_score = 0.5 * (np.mean(var_pred_empty[var_is_empty])
                           + np.mean(~var_pred_empty[~var_is_empty]))
        # among the thresholds that separate equally well, keep the one furthest from any sample, so
        # the gate sits in the middle of the gap instead of on its edge
        var_margin = float(np.min(np.abs(var_obj_max - var_threshold)))
        if (var_score > var_best_score
                or (var_score == var_best_score and var_margin > var_best_margin)):
            var_best_threshold, var_best_score, var_best_margin = (
                float(var_threshold), float(var_score), var_margin)
    return var_best_threshold, var_best_score


def resolve_coord_count_decision(var_obj, var_true_count):
    """
    [description]
    : the two-stage count decision of the coordinate head: (empty-gate threshold or None, objectness
      threshold). preset["density"]["eval_threshold"] and ["empty_threshold"] pin the two thresholds;
      otherwise they are calibrated on the given split with the balanced objective.
      preset["density"]["staged_count"] disables the gate and falls back to the single objectness
      threshold calibrated on every frame. Pinning matters for hyperparameter search: calibrating on
      the split that is then scored is optimistic and lets a config win by fitting the sweep rather
      than the model. Mirrors resolve_count_decision, so the coordinate head follows the same counting
      protocol as the density head.
    : var_obj: (N, num_queries) objectness logits
    : return: (empty_threshold or None, objectness_threshold)
    """
    var_true_count = np.asarray(var_true_count).astype(int)
    var_staged = preset["density"].get("staged_count", True)
    var_fixed_count = preset["density"].get("eval_threshold")
    if var_fixed_count is not None:
        var_count_threshold = float(var_fixed_count)
    else:
        var_count_threshold = calibrate_coord_threshold(
            var_obj, var_true_count, var_nonempty_only=var_staged)[0]
    var_empty_threshold = None
    if var_staged:
        var_fixed_empty = preset["density"].get("empty_threshold")
        if var_fixed_empty is not None:
            var_empty_threshold = float(var_fixed_empty)
        else:
            var_empty_threshold = calibrate_coord_empty_threshold(var_obj, var_true_count)[0]
    return var_empty_threshold, var_count_threshold


def coord_metrics(var_xy, var_obj, var_true_pos, var_true_mask, var_threshold,
                  var_empty_threshold=None, var_span=None):
    """
    [description]
    : count and location metrics of a coordinate-head batch. A query is a predicted user when its
      objectness probability clears var_threshold; the count is the number of such queries and the
      predicted locations are their (x, y) in meters. Stage 1 (empty gate): a sample whose maximum
      objectness probability is below var_empty_threshold is predicted empty whatever its queries say,
      which decouples "is the room empty" from "how many people are in it". The position error matches
      predicted to true locations with a Hungarian assignment (position_error_metrics), penalizing
      misses and spurious locations, so the localization error keeps the multi-user structure.
    : var_xy: (N, num_queries, 2) normalized predicted positions
    : var_obj: (N, num_queries) objectness logits
    : var_true_pos: (N, K, 2) normalized true positions, var_true_mask: (N, K) 0/1
    : var_empty_threshold: optional stage-1 gate; None disables it
    : var_span: (x_span, y_span) in meters for OSPA; defaults to WIMANS_EXTENT_M
    : return: metrics dict
    """
    var_xy = np.asarray(var_xy, dtype=np.float64)
    var_prob = 1.0 / (1.0 + np.exp(-np.asarray(var_obj, dtype=np.float64)))
    var_true_pos = np.asarray(var_true_pos, dtype=np.float64)
    var_true_mask = np.asarray(var_true_mask)
    var_true_count = var_true_mask.sum(axis=1).round().astype(int)
    var_obj_max = var_prob.max(axis=1) if var_prob.size else np.zeros(len(var_prob))
    var_pred_positions, var_true_positions, var_pred_counts = [], [], []
    for var_i in range(len(var_xy)):
        var_sel = var_prob[var_i] > var_threshold
        if var_empty_threshold is not None and var_obj_max[var_i] < var_empty_threshold:
            var_sel = np.zeros_like(var_sel)
        var_pred_positions.append(normalized_to_meters(var_xy[var_i][var_sel]))
        var_pred_counts.append(int(var_sel.sum()))
        var_true_positions.append(normalized_to_meters(var_true_pos[var_i][var_true_mask[var_i] > 0.5]))
    var_metrics = count_metrics(var_true_count, np.asarray(var_pred_counts, dtype=int))
    var_metrics.update(position_error_metrics(var_pred_positions, var_true_positions))
    var_metrics.update(ospa_position_metrics(
        var_pred_positions, var_true_positions,
        var_span=WIMANS_EXTENT_M if var_span is None else var_span))
    return var_metrics


def splat_positions(var_positions, var_grid_size, var_sigma):
    """
    [description]
    : rasterize a set of normalized (x, y) positions into a (grid, grid) map by summing a
      peak-normalized Gaussian at each point and clamping to [0, 1] -- the same convention
      render_density_targets uses for the density head. This is the map analogue of the coordinate
      head's point set, so the figure is comparable to visualize_density_map's panels.
    : var_positions: (K, 2) array of normalized positions in the shared [0, 1]^2 frame
    : var_sigma: Gaussian width in metres in the physical TX frame
    : return: (grid, grid) float32 array in [0, 1]
    """
    var_positions = np.asarray(var_positions, dtype=np.float32).reshape(-1, 2)
    var_sigma = float(np.ravel(density_sigma_m_to_normalized(var_sigma))[0])
    var_axis = (np.arange(var_grid_size) + 0.5) / var_grid_size
    var_yy, var_xx = np.meshgrid(var_axis, var_axis, indexing="ij")  # rows -> y, cols -> x
    var_map = np.zeros((var_grid_size, var_grid_size), dtype=np.float32)
    for var_cx, var_cy in var_positions:
        var_blob = np.exp(-((var_xx - var_cx) ** 2 + (var_yy - var_cy) ** 2) / (2 * var_sigma ** 2))
        var_map = var_map + var_blob / max(float(var_blob.max()), 1e-12)
    return np.clip(var_map, 0.0, 1.0)


def visualize_coord_heatmap(var_true_sets, var_pred_sets, save_dir, var_tag="coords",
                            var_grid_size=None, var_sigma=None, var_num_samples=6):
    """
    [description]
    : density-map-style heatmap of the coordinate head's output. The head has no native field, so each
      panel is a synthetic map: the predicted query set (queries whose objectness clears the calibrated
      threshold) and the ground-truth position set are rasterized with splat_positions onto the same
      grid the density head uses, with the actual points circled and annotated in meters. Rows are test
      samples spread over the true count range, ground truth on the left, prediction on the right, one
      shared [0, 1] colour scale.
    : This is a rendering of the point output, not the head's own quantity: the count in each title is
      the number of points, not a map sum, so it is the coordinate head's query count and is not the
      same decision rule as the density head's peak/mass count.
    : var_true_sets / var_pred_sets: lists of (K, 2) normalized position arrays, one per sample
    : var_tag: filename suffix, normally the room name
    : return: str, path of the saved figure
    """
    os.makedirs(save_dir, exist_ok=True)
    var_grid_size = preset["density"]["grid_size"] if var_grid_size is None else var_grid_size
    var_sigma = preset["density"]["sigma"] if var_sigma is None else var_sigma
    var_num = min(var_num_samples, len(var_true_sets))
    var_extent_m = TX_FRAME_BOUNDS_M
    
    # spread the rows over the whole count range, as visualize_density_map does
    var_true_count = np.array([len(var_set) for var_set in var_true_sets])
    var_order = np.argsort(var_true_count)
    var_pick = var_order[np.linspace(0, len(var_order) - 1, var_num).astype(int)]
    var_fig, var_axes = plt.subplots(var_num, 2, figsize=(9, 3.2 * var_num), squeeze=False)
    var_fig.suptitle(f"Coordinate head heatmap - ground truth vs prediction (env {var_tag}, axes in meters)")
    for var_row, var_idx in enumerate(var_pick):
        var_true_pos_m = normalized_to_meters(var_true_sets[var_idx])
        var_pred_pos_m = normalized_to_meters(var_pred_sets[var_idx])
        var_panels = ((var_true_sets[var_idx], var_true_pos_m, "ground truth"),
                      (var_pred_sets[var_idx], var_pred_pos_m, "prediction"))
        for var_col, (var_set, var_pos_m, var_title) in enumerate(var_panels):
            var_ax = var_axes[var_row][var_col]
            var_ax.imshow(splat_positions(var_set, var_grid_size, var_sigma), origin="lower",
                          cmap="viridis", vmin=0, vmax=1, extent=var_extent_m, aspect="equal")
            var_ax.set_xticks(np.arange(TX_FRAME_BOUNDS_M[0], TX_FRAME_BOUNDS_M[1] + 1e-6, 4.0))
            var_ax.set_yticks(np.arange(TX_FRAME_BOUNDS_M[2], TX_FRAME_BOUNDS_M[3] + 1e-6, 4.0))
            var_ax.set_xlabel("x (m)")
            var_ax.set_ylabel("y (m)")
            if len(var_pos_m):
                var_ax.scatter(var_pos_m[:, 0], var_pos_m[:, 1],
                               s=90, facecolors="none", edgecolors="red", linewidths=1.5)
                for var_pos in var_pos_m:
                    var_ax.annotate(f"({var_pos[0]:.2f}, {var_pos[1]:.2f}) m",
                                    (var_pos[0], var_pos[1]), textcoords="offset points",
                                    xytext=(6, 6), fontsize=7, color="red")
            var_ax.set_title(f"{var_title} - {len(var_pos_m)} "
                             + ("point" if len(var_pos_m) == 1 else "points"))
        print(f"  [sample {var_idx}] true {_format_positions_meters(var_true_pos_m)} m | "
              f"pred {_format_positions_meters(var_pred_pos_m)} m")
    var_fig.tight_layout(rect=[0, 0, 1, 0.96])
    var_out_path = os.path.join(save_dir, f"coords_heatmap_{var_tag}.png")
    var_fig.savefig(var_out_path, dpi=120)
    plt.close(var_fig)
    return var_out_path


def _plot_coord_curves(var_history, var_save_path, var_tag="coord"):
    """
    [description]
    : write the coordinate-head training history (loss, balanced count accuracy, count MAE, position
      error, and the raw vs EMA-smoothed count-decision thresholds) to a PNG and a CSV after every
      epoch. The threshold panel is what makes the per-epoch jitter of the calibrated thresholds, and
      the smoothing that damps it, visible.
    """
    if not var_save_path or not var_history.get("epoch"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(str(var_save_path), exist_ok=True)
    var_panels = [("loss", "loss", [("train_loss", "train")]),
                  ("valid balanced count accuracy", "balanced acc",
                   [("valid_bal", "raw"), ("valid_bal_smoothed", "smoothed (EMA)")]),
                  ("valid count MAE", "MAE",
                   [("valid_mae", "raw"), ("valid_mae_smoothed", "smoothed (EMA)")]),
                  ("valid position error (m)", "m", [("valid_error_m", "raw")]),
                  ("count decision thresholds", "probability",
                   [("valid_threshold", "objectness (raw)"),
                    ("valid_threshold_smoothed", "objectness (EMA)"),
                    ("valid_empty_threshold", "empty gate (raw)"),
                    ("valid_empty_threshold_smoothed", "empty gate (EMA)")])]
    var_fig, var_axes = plt.subplots(1, len(var_panels), figsize=(25, 4))
    for var_ax, (var_title, var_ylabel, var_series) in zip(var_axes, var_panels):
        for var_key, var_label in var_series:
            var_ax.plot(var_history["epoch"], var_history[var_key], label=var_label)
        var_ax.set_title(var_title)
        var_ax.set_xlabel("epoch")
        var_ax.set_ylabel(var_ylabel)
        var_ax.grid(alpha=0.3)
        var_ax.legend(fontsize=8)
    var_fig.suptitle(f"{var_tag} - coordinate head")
    var_fig.tight_layout(rect=[0, 0, 1, 0.94])
    var_png = os.path.join(str(var_save_path), f"{var_tag}_curves.png")
    var_fig.savefig(var_png, dpi=110)
    plt.close(var_fig)
    var_csv = os.path.join(str(var_save_path), f"{var_tag}_curves.csv")
    var_keys = ["epoch"] + [var_key for _, _, var_series in var_panels for var_key, _ in var_series]
    with open(var_csv, "w", newline="") as var_file:
        var_writer = csv.writer(var_file)
        var_writer.writerow(var_keys)
        for var_row in range(len(var_history["epoch"])):
            var_writer.writerow([var_history[var_key][var_row] for var_key in var_keys])
    return var_png, var_csv
