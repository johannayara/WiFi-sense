"""
[file]          unified_rooms.py
[description]   Unified room registry over the WiMANS and H-WILD datasets, for room-agnostic
                leave-one-room-out localization on the pooled room set.

                Every room is expressed in the same centered shared TX [0, 1]^2 frame covering
                [-16, 16] m on both axes, so a model trained on rooms from either dataset predicts
                normalized coordinates that denormalize to metres from the transmitter in any room:
                  - H-WILD: the coordinate grid of obtain_parameters.m (src/data/hwild.py).
                  - WiMANS: the room rectangle (510 x 1030 cm, origin at the transmitter), with each
                    user's position taken from their occupied discrete location.

                Labels are SETS of positions, not a single point: a WiMANS sample keeps all of its
                occupied locations (up to MAX_USERS, one per user), and an H-WILD sample is a
                one-element set (the person's UWB position). This preserves the multi-user structure
                the density-map formulation is built on. Positions are returned padded to MAX_USERS
                with a 0/1 mask marking the valid entries.

                Feature vectors are made compatible with the H-WILD layout when needed: WiMANS CSI is
                (time, 3, 3, 30) = 270 values, and averaging one antenna axis gives the 3 x 30 = 90
                layout H-WILD uses, so one model can be trained on H-WILD and evaluated on WiMANS.
                The full 270-value grid can be kept instead for a WiMANS-only run. WiMANS samples are
                resampled from their native length to the shared window length.
"""

import os

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from configs.preset import preset
from src.data.csi_preprocess import preprocess_csi
from src.data.hwild import HWILD_ROOMS, load_hwild_room
from src.data.hwild import room_names as hwild_room_names
from src.data.load_data import (
    harmonize_wimans_antennas,
    load_data_y,
    wimans_room_names,
    wimans_room_source,
)
from src.data.localization_frame import (
    WIMANS_BOUNDS,
    tx_layout_units_to_normalized,
    tx_xy_meters_to_normalized,
    tx_xy_normalized_to_meters,
)
from src.data.phase import csi_dir, prepare_csi

WIMANS_ROOMS = ["empty_room", "meeting_room", "classroom"]
# WiMANS rooms are 510 x 1030 cm layout coordinates are in units of
# 1000 cm, i.e. 1 unit = 10 m, with the origin at the transmitter.
WIMANS_FEATURES = 90  # one antenna axis averaged -> 3 x 30 (the H-WILD layout)
WIMANS_FEATURES_FULL = 270  # the full 3 TX x 3 RX x 30 subcarrier grid
MAX_USERS = 6         # WiMANS labels up to 6 users; every room's label set is padded to this size





def unified_room_names():
    """
    [description]
    : every room of both datasets, WiMANS first. The WiMANS side is wimans_room_names(), so it holds
      the real rooms and, when preset["data"]["synth_wimans"]["enabled"], a "<room><suffix>" key per
      simulated room.
    """
    return wimans_room_names() + hwild_room_names()


def dataset_of(var_room):
    """
    [description]
    : which dataset a room belongs to ("wimans" or "hwild").
    """
    return "wimans" if var_room in wimans_room_names() else "hwild"


def room_bounds(var_room):
    """
    [description]
    : (x_min, x_max, y_min, y_max) of a room's frame in meters.
    """
    if var_room in wimans_room_names():
        return WIMANS_BOUNDS
    var_room_meta = HWILD_ROOMS[var_room]
    return (var_room_meta["x_range"][0], var_room_meta["x_range"][1],
            var_room_meta["y_range"][0], var_room_meta["y_range"][1])


def room_span(var_room):
    """
    [description]
    : (x_span, y_span) of a room's frame in meters.
    """
    var_bounds = room_bounds(var_room)
    return (var_bounds[1] - var_bounds[0], var_bounds[3] - var_bounds[2])


def normalize_xy_meters(var_xy_m, var_bounds):
    """
    [description]
    : map raw positions in meters into the room's [0, 1]^2 frame.
    """
    var_x0, var_x1, var_y0, var_y1 = var_bounds
    var_out = np.array(var_xy_m, dtype=np.float32, copy=True)
    var_out[..., 0] = (var_out[..., 0] - var_x0) / (var_x1 - var_x0)
    var_out[..., 1] = (var_out[..., 1] - var_y0) / (var_y1 - var_y0)
    return var_out


def _resample_time(var_x, var_length):
    """
    [description]
    : resample a CSI sequence along time to var_length (antialiased polyphase resampling). Shorter
      sequences are left zero-padded, the same convention load_data_x uses.
    """
    var_num = var_x.shape[0]
    if var_num == var_length:
        return var_x.astype(np.float32)
    if var_num < var_length:
        var_out = np.zeros((var_length, var_x.shape[1]), dtype=np.float32)
        var_out[var_length - var_num:] = var_x
        return var_out
    return resample_poly(var_x, var_length, var_num, axis=0).astype(np.float32)


def encode_room_positions(data_pd_y, var_environment, var_num_users=MAX_USERS):
    """
    [description]
    : encode one WiMANS-format room's annotation rows as multi-user position sets in the centered
      shared TX frame ([-16, 16] m on both axes). preset["layouts"] coordinates (10 m units from TX)
      and anywhere user_k_x/user_k_y metres are converted to metres and normalized into the same
      [0, 1]^2 frame. For "anywhere" the simulator's axes are transposed into the WiMANS frame
      exactly as load_wimans_room does.
    : data_pd_y: annotation rows for the room, from load_data_y
    : var_environment: base room key ("empty_room", "meeting_room", "classroom", or "anywhere")
    : var_num_users: number of user slots (default MAX_USERS)
    : return: (POS (N, var_num_users, 2) float32, MASK (N, var_num_users) float32); empty-room
      samples keep an all-zero mask
    """
    var_pos = np.zeros((len(data_pd_y), var_num_users, 2), dtype=np.float32)
    var_mask = np.zeros((len(data_pd_y), var_num_users), dtype=np.float32)
    var_is_anywhere = var_environment == "anywhere"
    var_layout = None if var_is_anywhere else preset["layouts"][var_environment]
    var_columns = set(data_pd_y.columns)
    for var_user in range(1, var_num_users + 1):
        if var_is_anywhere:
            var_col_x, var_col_y = f"user_{var_user}_x", f"user_{var_user}_y"
            if var_col_x not in var_columns or var_col_y not in var_columns:
                continue
            var_x = pd.to_numeric(data_pd_y[var_col_x], errors="coerce").to_numpy(dtype=np.float64)
            var_y = pd.to_numeric(data_pd_y[var_col_y], errors="coerce").to_numpy(dtype=np.float64)
            var_valid = np.isfinite(var_x) & np.isfinite(var_y)
            # WiMANS frame: x < 5.10 m, y < 10.30 m; the simulator writes x along the 10.3 m wall
            # and y along the 5.1 m wall, so emit (y, x) in metres, then normalize.
            var_xy_m = np.stack([var_y[var_valid], var_x[var_valid]], axis=-1)
            var_pos[var_valid, var_user - 1] = tx_xy_meters_to_normalized(var_xy_m)
            var_mask[var_valid, var_user - 1] = 1.0
        else:
            var_col = f"user_{var_user}_location"
            if var_col not in var_columns:
                continue
            var_locations = data_pd_y[var_col].fillna("").astype(str).to_numpy()
            for var_idx, var_location in enumerate(var_locations):
                if var_location in var_layout:
                    var_pos[var_idx, var_user - 1] = tx_layout_units_to_normalized(
                        var_layout[var_location])
                    var_mask[var_idx, var_user - 1] = 1.0
    return var_pos, var_mask


def load_wimans_room(var_room, var_max_samples=None, var_length=None, var_band=None, var_users=None,
                     var_antennas="avg", var_preprocess=None, var_room_stats=None,
                     var_return_lengths=False, var_skip_preprocess=False):
    """
    [description]
    : load one WiMANS room as multi-user (CSI, position-set) samples. A sample's label set holds the
      occupied discrete locations, one per user, in the centered shared TX [0, 1]^2 frame; an empty-room sample
      (count 0) is kept with an all-zero mask, so "no person" is a valid target.
    : var_room: a key of wimans_room_names(). The bare environment names read the real WiMANS source
      (preset["path"], preset["data"]["wifi_band"]); a "<name><suffix>" key reads the simulated source
      (preset["data"]["synth_wimans"]) with the same base room, so its layout and physical frame are
      the real room's.
    : var_length: window length in timesteps (defaults to preset["hwild"]["window"])
    : var_max_samples: int or None, cap the number of samples by a fixed-seed random subset
    : var_band: annotation band filter; None (default) uses the room's own source band
    : var_antennas: "avg" (default) averages one antenna axis, giving 90 features = H-WILD's (3 x 30)
      layout, which is what lets one model transfer between the two datasets; "full" keeps the whole
      (time, 3 TX, 3 RX, 30) grid flattened to 270 features, for a WiMANS-only run where the extra
      antenna diversity is signal rather than a compatibility cost.
    : var_preprocess / var_room_stats: the pad-masked preprocessing of src/data/csi_preprocess.py
      (static_removal / temporal_zscore / per_room_zscore), applied to the assembled (N, time, F)
      array exactly as the other loaders apply it. var_room_stats must be fitted on TRAINING rows
      only when per_room_zscore is on; the caller owns that split, this loader never fits.
    : var_return_lengths / var_skip_preprocess: for callers that must split before preprocessing.
      var_skip_preprocess returns the raw array; var_return_lengths also returns the per-row valid
      frame counts preprocess_csi needs.
    : return: (X (num_samples, length, features) float32, POS (num_samples, MAX_USERS, 2) normalized,
      MASK (num_samples, MAX_USERS) 0/1[, LENGTHS (num_samples,)]), features 90 for "avg" / 270
      for "full"
    """
    var_length = var_length if var_length is not None else preset["hwild"]["window"]
    var_users = var_users if var_users is not None else preset["data"]["num_users"]
    var_base, var_data_x, var_data_y, var_source_band = wimans_room_source(var_room)
    var_data_x = csi_dir(var_data_x)
    var_band = list(var_band) if var_band is not None else var_source_band
    USER_RANGE = range(1, MAX_USERS + 1)
    if var_base == "anywhere":
      var_base = "wimans-24"
      var_pd = load_data_y(var_data_y, [var_base], var_band, var_users)
      var_cols = [(f"user_{var_idx}_x",f"user_{var_idx}_y") for var_idx in USER_RANGE] 
      coord_cols = [c for pair in var_cols for c in pair]
      # the simulator already writes metres (x 0.38..8.50, y 0.36..4.75); the * 0.1 here is undone
      # by the * 10 below, so it is a no-op kept for continuity with the layout-unit rooms
      var_pd[coord_cols] = var_pd[coord_cols].apply(pd.to_numeric, errors="coerce") * 0.1


      var_labels, var_sets = [], []
      for _, var_row in var_pd.iterrows():
          # The simulator writes its coordinates in ITS room axes: x runs along the 10.30 m
          # TX-fed wall (0.38..8.50) and y along the 5.10 m one (0.36..4.75) -- the transpose of
          # the WiMANS frame every other room uses (x < 5.10, y < 10.30). Storing them as-is put
          # the whole source outside the room rectangle (normalized x up to 1.63), so a teacher
          # trained on "anywhere" learned a frame rotated by 90 degrees. Emit (y, x) so the room
          # lands in the same frame as the real rooms before normalize_xy_meters.
          var_pts = [(var_row[col_y], var_row[col_x]) for col_x, col_y in var_cols if not (pd.isna(var_row[col_x]) or pd.isna(var_row[col_y]))] # (nan, nan) if empty user 
          var_labels.append(var_row["label"])
          var_sets.append(var_pts)  # may be empty (empty room, count 0)
    else : 
      var_pd = load_data_y(var_data_y, [var_base], var_band, var_users)
      var_layout = preset["layouts"][var_base] # valid for wimans, wimans_sim rooms 
      var_cols = [f"user_{var_idx}_location" for var_idx in USER_RANGE] 
      var_labels, var_sets = [], []
      for _, var_row in var_pd.iterrows():
          var_pts = [var_layout[var_row[var_col]] for var_col in var_cols if var_row[var_col] in var_layout]
          var_labels.append(var_row["label"])
          var_sets.append(var_pts)  # may be empty (empty room, count 0)
    if var_max_samples is not None and len(var_labels) > var_max_samples:
        # WiMANS is ordered single-user first, so a "first N" cut would drop every multi-user
        # sample; draw a fixed-seed random subset instead.
        var_keep = np.sort(np.random.RandomState(39).choice(len(var_labels), var_max_samples, replace=False))
        var_labels = [var_labels[var_idx] for var_idx in var_keep]
        var_sets = [var_sets[var_idx] for var_idx in var_keep]
    if not var_labels:
        raise ValueError(f"no WiMANS samples for room {var_room!r}")
    var_num = len(var_labels)
    var_pos = np.zeros((var_num, MAX_USERS, 2), dtype=np.float32)
    var_mask = np.zeros((var_num, MAX_USERS), dtype=np.float32)
    for var_idx, var_pts in enumerate(var_sets):
        var_pts = np.asarray(var_pts, dtype=np.float32).reshape(-1, 2)[:MAX_USERS]
        if var_pts.size == 0:
            continue  # empty room: all-zero mask, no position
        var_pos[var_idx, :len(var_pts)] = var_pts
        var_mask[var_idx, :len(var_pts)] = 1.0
    var_pos = tx_layout_units_to_normalized(var_pos)  # layout units -> meters -> centered frame
    if var_antennas not in ("avg", "full"):
        raise ValueError(f"var_antennas must be 'avg' or 'full'; got {var_antennas!r}")
    var_features = WIMANS_FEATURES if var_antennas == "avg" else WIMANS_FEATURES_FULL
    var_x = np.empty((var_num, var_length, var_features), dtype=np.float32)
    var_lengths = np.zeros(var_num, dtype=np.int64)
    for var_idx, var_label in enumerate(var_labels):
        var_amp = prepare_csi(np.load(os.path.join(var_data_x, var_label + ".npy")).astype(np.float32))
        # real WiMANS is (time, 3 TX, 3 RX, 30); a single-link capture such as the simulated
        # few-shot dataset is (time, 1, 1, 30) and is broadcast to the 3 x 3 grid first
        var_amp = harmonize_wimans_antennas(var_amp)
        if var_antennas == "avg":
            # average one antenna axis -> (time, 3, 30) -> (time, 90), the layout H-WILD uses
            var_amp = var_amp.mean(axis=2)
        var_amp = var_amp.reshape(var_amp.shape[0], -1)
        # the pad-masked preprocess needs the true frame count: _resample_time front-pads shorter
        # captures, and a zero-padded tail must not enter a per-sample mean/std
        var_lengths[var_idx] = min(var_amp.shape[0], var_length)
        var_x[var_idx] = _resample_time(var_amp, var_length)
    # the same pad-masked preprocessing the other WiMANS loaders apply (src/data/csi_preprocess.py).
    # Applied here rather than in the caller so every consumer of this loader -- the localizer
    # runners, the pooled LOR set, the diagnostics -- reads one identical CSI transform.
    if not var_skip_preprocess:
        var_x = preprocess_csi(var_x, var_lengths, var_preprocess, var_room_stats)
    if var_return_lengths:
        return var_x, var_pos, var_mask, var_lengths
    return var_x, var_pos, var_mask


def load_wimans_room_targets(var_room, var_max_samples=None, var_length=None, var_band=None,
                             var_users=None, var_antennas="avg", var_preprocess=None,
                             var_room_stats=None, var_return_lengths=False,
                             var_skip_preprocess=False):
    """
    [description]
    : load one WiMANS room as single-target (X, XY) samples in the transmitter-anchored metric frame,
      for the single-target localizer (RoomLocalizer). A WiMANS frame labels up to six users, which a
      one-position model cannot consume, so only the frames with exactly one occupant are kept.
    : The frame is the one preset["layouts"] states: origin at the transmitter, +x right, +y away,
      in meters. That is the same physical frame tx_frame_xy() puts an H-WILD capture in, so a model
      trained on H-WILD can be evaluated on these positions with no per-room re-normalisation.
    : var_max_samples / var_length / var_band / var_users / var_antennas / var_preprocess /
      var_room_stats: as load_wimans_room
    : var_return_lengths / var_skip_preprocess: as load_wimans_room
    : return: (X (N, length, features) float32, Y (N, 2) float32 meters from the transmitter
      [, LENGTHS (N,)])
    """
    var_loaded = load_wimans_room(var_room, var_max_samples=var_max_samples,
                                  var_length=var_length, var_band=var_band,
                                  var_users=var_users, var_antennas=var_antennas,
                                  var_preprocess=var_preprocess,
                                  var_room_stats=var_room_stats,
                                  var_return_lengths=var_return_lengths,
                                  var_skip_preprocess=var_skip_preprocess)
    if var_return_lengths:
        var_x, var_pos, var_mask, var_lengths = var_loaded
    else:
        var_x, var_pos, var_mask = var_loaded
    var_single = np.where(var_mask.sum(axis=1).round().astype(int) == 1)[0]
    # var_pos is in the centered shared TX frame; decode it back to metres from the transmitter.
    var_y = tx_xy_normalized_to_meters(var_pos[var_single, 0])
    if var_return_lengths:
        return var_x[var_single], var_y, var_lengths[var_single]
    return var_x[var_single], var_y


def _hwild_room_sets(var_room, var_length=None, var_max_samples=None, **kwargs):
    """
    [description]
    : load one H-WILD room as one-element position sets (the person's UWB position), padded to
      MAX_USERS with the mask marking the single valid entry.
    """
    var_x, var_xy_m, _ = load_hwild_room(var_room, var_window=var_length,
                                         var_max_windows=var_max_samples, var_frame="tx", **kwargs)
    var_num = len(var_x)
    var_pos = np.zeros((var_num, MAX_USERS, 2), dtype=np.float32)
    var_mask = np.zeros((var_num, MAX_USERS), dtype=np.float32)
    var_pos[:, 0] = tx_xy_meters_to_normalized(var_xy_m)
    var_mask[:, 0] = 1.0
    return var_x, var_pos, var_mask


def load_unified_room(var_room, var_max_samples=None, var_length=None, **kwargs):
    """
    [description]
    : load any room of either dataset as (X (N, length, 90), POS (N, MAX_USERS, 2) normalized,
      MASK (N, MAX_USERS)).
    : var_max_samples: cap on samples/windows per room
    : kwargs: forwarded to the H-WILD loader (e.g. var_root, var_users, var_interference, var_max_files)
    """
    if var_room in wimans_room_names():
        return load_wimans_room(var_room, var_max_samples=var_max_samples, var_length=var_length)
    return _hwild_room_sets(var_room, var_length=var_length, var_max_samples=var_max_samples, **kwargs)


if __name__ == "__main__":
    for var_room in unified_room_names():
        var_x, var_pos, var_mask = load_unified_room(var_room, var_max_samples=50)
        var_counts = var_mask.sum(axis=1)
        print(f"{dataset_of(var_room):6s} {var_room:12s} X {var_x.shape} POS {var_pos.shape} "
              f"span {tuple(round(v, 2) for v in room_span(var_room))} "
              f"users/sample min {int(var_counts.min())} max {int(var_counts.max())} "
              f"mean {var_counts.mean():.2f}")
