"""
[file]          csi_preprocess.py
[description]   Pad-masked CSI amplitude preprocessing shared by every loader. load_data_x stores the
                amplitude front-zero-padded to preset["data"]["length"], so every statistic here is
                computed on the valid (non-pad) frames only. A statistic that includes the pad would
                encode the true sequence length, which is session/room dependent, i.e. it would leak
                the room identity instead of describing the signal.

                Every op rewrites the array in place, so a room that already occupies ~6 GB of float32
                gains no second copy. The ops are:
                  - per_room_zscore: standardize each feature with the room's own pad-masked mean/std.
                    Removes the room-specific gain/offset (AGC, NIC front-end) that otherwise lets the
                    network identify the room from a single scalar.
                  - static_removal: subtract each sample's pad-masked temporal mean per feature. The
                    time-average CSI is the static multipath, i.e. the room's fingerprint; removing it
                    leaves the motion-induced dynamic component that transfers across rooms.
                  - temporal_zscore: static_removal plus a per-feature division by the pad-masked
                    temporal std, normalizing the dynamic scale. This is the memory-safe realization
                    of "append mean/std as extra features": broadcasting them over 3000 frames would
                    triple the per-room array and OOM the node, and a channel that is constant over
                    time carries no temporal information the encoder could not already read from the
                    per-sample statistics it normalizes away.

                per_room_zscore is the one op with a fit stage, so it is split in two: fit the
                statistics with fit_room_stats / RoomStatsAccumulator over the TRAINING rows, then pass
                the frozen (mean, std) to preprocess_csi for every split. preprocess_csi refuses to
                fit on the array it is transforming, because the callers split after loading, so
                statistics pooled over that array would include the validation/test rows and leak them
                through the input scale. The loaders keep the raw array reachable (load_data_x_raw /
                load_wimans_room_x_raw) so a caller can split first and fit on the training groups.
"""
#
##
import os

import numpy as np

from configs.preset import preset

#
##
## The std floor keeps a near-static subcarrier from amplifying its own noise into a large feature.
_EPS = 1e-6
## Rows per accumulation block: bounds the transient (block, time, feature) temporaries.
_CHUNK = 64


def resolve_preprocess_config(var_config=None):
    """
    [description]
    : merge preset["data"]["preprocess"] with the AMAR_CSI_PREPROCESS environment override, so an
      ablation can be launched from a shell script without editing the preset.
    : var_config: optional dict, per-call override (takes precedence over the preset)
    : return: dict with the boolean keys static_removal, temporal_zscore, per_room_zscore
    """
    #
    ##
    var_resolved = dict(preset.get("data", {}).get("preprocess", {}))
    if var_config:
        var_resolved.update(var_config)
    #
    var_env = os.environ.get("AMAR_CSI_PREPROCESS")
    if var_env is not None:
        var_tokens = {var_token.strip().lower() for var_token in var_env.split(",") if var_token.strip()}
        if "none" in var_tokens:
            var_resolved.update(static_removal=False, temporal_zscore=False, per_room_zscore=False)
        else:
            var_resolved.update(static_removal="static" in var_tokens,
                                temporal_zscore="temporal" in var_tokens,
                                per_room_zscore="zscore" in var_tokens)
    #
    return {var_key: bool(var_resolved.get(var_key, False))
            for var_key in ("static_removal", "temporal_zscore", "per_room_zscore")}


def pad_mask(var_lengths, var_total_length):
    """
    [description]
    : boolean mask of the valid frames of front-padded sequences, True where the sample is real.
    : var_lengths: array (N,) of the original (unpadded) frame counts
    : var_total_length: padded length preset["data"]["length"]
    : return: bool array (N, var_total_length)
    """
    #
    var_lengths = np.asarray(var_lengths, dtype=np.int64)
    var_mask = np.zeros((len(var_lengths), var_total_length), dtype=bool)
    for var_idx, var_length in enumerate(var_lengths):
        var_length = int(min(max(var_length, 0), var_total_length))
        if var_length > 0:
            var_mask[var_idx, var_total_length - var_length:] = True
    return var_mask


def _masked_mean_std(var_x, var_mask):
    """
    [description]
    : per-sample per-feature mean and std over the valid frames, accumulated in blocks so no full
      (N, time, feature) temporary is ever materialized.
    : var_x: float32 array (N, time, feature)
    : var_mask: bool array (N, time)
    : return: (mean (N, feature) float64, std (N, feature) float64)
    """
    #
    var_num, var_time, var_feat = var_x.shape
    var_mask_float = var_mask.astype(np.float32)
    var_counts = np.maximum(var_mask_float.sum(axis=1), 1.0)
    var_mean = np.empty((var_num, var_feat), dtype=np.float64)
    var_std = np.empty((var_num, var_feat), dtype=np.float64)
    #
    for var_start in range(0, var_num, _CHUNK):
        var_stop = min(var_start + _CHUNK, var_num)
        var_x_block = var_x[var_start:var_stop]
        var_mask_block = var_mask_float[var_start:var_stop, :, None]
        var_count_block = var_counts[var_start:var_stop, None]
        var_mean[var_start:var_stop] = (var_x_block * var_mask_block).sum(axis=1) / var_count_block
        var_center = var_x_block - var_mean[var_start:var_stop][:, None, :]
        var_std[var_start:var_stop] = np.sqrt(
            np.maximum((var_center * var_center * var_mask_block).sum(axis=1) / var_count_block, 0.0))
    #
    return var_mean, var_std


class RoomStatsAccumulator:
    """
    [description]
    : streaming per-feature mean/std of one room, fed one block of rows at a time. Streaming rather
      than concatenating lets a caller fit on the training rows of a room it never holds whole: the
      cross-domain runner reads a training room as blocks and a test room is never read at all, and a
      few-shot fit can be drawn from named support rows. Each block is weighted by its valid-frame
      count, so padded samples do not dominate.
    : use: acc = RoomStatsAccumulator(); acc.update(x_block, lengths_block); mean, std = acc.finish()
    """

    def __init__(self):
        #
        ##
        self._counts = None
        self._sum = None
        self._sum_ex2 = None

    def update(self, var_x, var_lengths):
        """
        [description]
        : add a block of raw (untransformed) rows to the running statistic.
        : var_x: float32 array (rows, time, ...) as the loaders return it
        : var_lengths: array (rows,) of the original frame counts
        """
        #
        ##
        if len(var_x) == 0:
            return
        var_time = var_x.shape[1]
        var_flat = np.ascontiguousarray(var_x.reshape(len(var_x), var_time, -1), dtype=np.float32)
        var_mask = pad_mask(var_lengths, var_time)
        var_mean, var_std = _masked_mean_std(var_flat, var_mask)
        var_counts = np.maximum(var_mask.sum(axis=1).astype(np.float64), 1.0)
        ## E[x^2] from the per-row std and mean keeps arbitrary-length blocks additive without
        ## keeping any row resident: only three (feature,) vectors are carried across updates
        var_sum = (var_mean * var_counts[:, None]).sum(axis=0)
        var_sum_ex2 = ((var_std ** 2 + var_mean ** 2) * var_counts[:, None]).sum(axis=0)
        if self._counts is None:
            self._counts = 0.0
            self._sum = np.zeros_like(var_sum)
            self._sum_ex2 = np.zeros_like(var_sum_ex2)
        elif self._sum.shape != var_sum.shape:
            raise ValueError(f"accumulator was fitted on {self._sum.shape[0]} features; got a block "
                             f"with {var_sum.shape[0]}. Fit and apply must see the same CSI layout.")
        self._counts += float(var_counts.sum())
        self._sum += var_sum
        self._sum_ex2 += var_sum_ex2

    def finish(self):
        """
        [description]
        : the room statistic as float32 (mean, std) vectors, one entry per feature.
        """
        #
        ##
        if self._counts is None:
            raise ValueError("no rows were added to the room statistics; fitting an empty set would "
                             "leave the input unscaled")
        var_mean = self._sum / self._counts
        var_var = np.maximum(self._sum_ex2 / self._counts - var_mean ** 2, 0.0)
        return var_mean.astype(np.float32), np.sqrt(var_var).astype(np.float32)

    def merge(self, var_other):
        """
        [description]
        : fold another accumulator's rows into this one. Pooling the sufficient statistics keeps the
          memory cost to three vectors per room, so several training rooms can be fitted one block at a
          time instead of being concatenated.
        : var_other: RoomStatsAccumulator, or any of its attributes as (counts, sum, sum_ex2)
        : return: self, for chaining
        """
        #
        ##
        if not isinstance(var_other, RoomStatsAccumulator):
            raise TypeError(f"merge expects a RoomStatsAccumulator; got {type(var_other).__name__}")
        if var_other._counts is None:
            return self
        if self._counts is None:
            self._counts = 0.0
            self._sum = np.zeros_like(var_other._sum)
            self._sum_ex2 = np.zeros_like(var_other._sum_ex2)
        elif self._sum.shape != var_other._sum.shape:
            raise ValueError(f"accumulators disagree on the feature count: {self._sum.shape[0]} vs "
                             f"{var_other._sum.shape[0]}")
        self._counts += var_other._counts
        self._sum += var_other._sum
        self._sum_ex2 += var_other._sum_ex2
        return self

    def __len__(self):
        return 0 if self._counts is None else 1


def fit_room_stats(var_x, var_lengths):
    """
    [description]
    : the per-feature room statistic of the rows given, i.e. the statistic per_room_zscore applies.
      Only pass the TRAINING rows: the returned scale is applied to every split, so fitting on rows
      that include a validation/test row leaks that row into the input preprocessing.
    : var_x: raw float32 array (rows, time, ...), as load_data_x_raw / load_wimans_room_x_raw return it
    : var_lengths: array (rows,) of the original frame counts
    : return: (mean (feature,) float32, std (feature,) float32)
    """
    #
    var_stats = RoomStatsAccumulator()
    var_stats.update(var_x, var_lengths)
    return var_stats.finish()


def _flatten_by_feature(var_x, var_lengths, var_feature_count):
    """
    [description]
    : reshape a (rows, time, ...) array to (rows, time, feature) and check that it matches a fitted
      statistic. A mismatch is raised rather than broadcast, because a statistic of the wrong width
      would silently scale a subset of the features.
    """
    #
    var_time = var_x.shape[1]
    var_flat = np.ascontiguousarray(var_x.reshape(len(var_x), var_time, -1), dtype=np.float32)
    if var_flat.shape[2] != var_feature_count:
        raise ValueError(f"per_room_stats were fitted on {var_feature_count} features but this array "
                         f"has {var_flat.shape[2]}; fit and apply must see the same CSI layout")
    return var_flat


def preprocess_index_split(var_x, var_lengths, var_train_idx, var_test_idx, var_config=None):
    """
    [description]
    : preprocess an index split of one raw array: fit the per_room_zscore statistic on the training
      rows and apply it, unchanged, to both the training and the test rows. Use this instead of
      preprocess_csi on the whole array followed by a split -- that order fits the statistic on the
      test rows as well.
    : var_x: raw float32 array (N, time, ...), as load_data_x_raw returns it
    : var_lengths: (N,) valid frame count per row
    : var_train_idx / var_test_idx: the split indices
    : var_config: optional preprocess override, as preprocess_csi
    : return: (X_train, X_test), preprocessed
    """
    #
    var_cfg = resolve_preprocess_config(var_config)
    var_room_stats = None
    if var_cfg["per_room_zscore"]:
        var_room_stats = fit_room_stats(var_x[var_train_idx], var_lengths[var_train_idx])
    var_x_train = preprocess_csi(var_x[var_train_idx], var_lengths[var_train_idx],
                                 var_config, var_room_stats)
    var_x_test = preprocess_csi(var_x[var_test_idx], var_lengths[var_test_idx],
                                var_config, var_room_stats)
    return var_x_train, var_x_test


def preprocess_csi(var_x, var_lengths, var_config=None, var_room_stats=None):
    """
    [description]
    : apply the configured pad-masked preprocessing in place. With every op disabled the input is
      returned untouched (and keeps its original trailing shape); with any op enabled the trailing
      axes are flattened to (N, time, feature), which is the shape the models consume anyway.
    : var_x: float32 array (N, time, ...) as returned by load_data_x
    : var_lengths: array (N,) of the original frame counts
    : var_config: optional override, see resolve_preprocess_config
    : var_room_stats: (mean, std) from fit_room_stats, applied when per_room_zscore is on. Required
      there: this function will not fit the statistic on the array it is transforming, because the
      callers split after loading and such a fit would include the validation/test rows.
    : return: float32 array, preprocessed
    """
    #
    var_cfg = resolve_preprocess_config(var_config)
    if not any(var_cfg.values()) or var_x.size == 0:
        return var_x
    #
    var_mask = pad_mask(var_lengths, var_x.shape[1])
    var_mask_float = var_mask.astype(np.float32)
    var_flat = var_x.reshape(len(var_x), var_x.shape[1], -1)
    #
    ## -------------------------------------- per-room z-score -------------------------------------- ##
    #
    if var_cfg["per_room_zscore"]:
        if var_room_stats is None:
            raise ValueError(
                "per_room_zscore needs per_room_stats fitted on the training rows "
                "(csi_preprocess.fit_room_stats); fitting on the array passed here would include "
                "every row of this split, i.e. leak the validation/test rows into the input scale")
        var_room_mean = np.asarray(var_room_stats[0], dtype=np.float32)
        var_room_scale = np.maximum(np.asarray(var_room_stats[1], dtype=np.float32), _EPS)
        var_flat = _flatten_by_feature(var_flat, var_lengths, var_room_mean.shape[0])
        for var_start in range(0, len(var_flat), _CHUNK):
            var_stop = min(var_start + _CHUNK, len(var_flat))
            var_block_mask = var_mask[var_start:var_stop, :, None]
            var_centered = (var_flat[var_start:var_stop] - var_room_mean) / var_room_scale
            var_flat[var_start:var_stop] = np.where(var_block_mask, var_centered, 0.0)
    else:
        var_flat = np.ascontiguousarray(var_flat, dtype=np.float32)
    #
    var_num = len(var_flat)
    #
    ## --------------------------- per-sample static removal / z-score ------------------------------ ##
    #
    if var_cfg["temporal_zscore"] or var_cfg["static_removal"]:
        var_mean, var_std = _masked_mean_std(var_flat, var_mask)
        var_scale = np.maximum(var_std, _EPS).astype(np.float32) if var_cfg["temporal_zscore"] else None
        for var_start in range(0, var_num, _CHUNK):
            var_stop = min(var_start + _CHUNK, var_num)
            var_block_mask = var_mask[var_start:var_stop, :, None]
            var_centered = var_flat[var_start:var_stop] - var_mean[var_start:var_stop].astype(np.float32)[:, None, :]
            if var_scale is not None:
                var_centered = var_centered / var_scale[var_start:var_stop][:, None, :]
            var_flat[var_start:var_stop] = np.where(var_block_mask, var_centered, 0.0)
    #
    return var_flat
