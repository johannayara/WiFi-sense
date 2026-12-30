"""Fixed coordinate frame shared by the WiMANS and H-WILD localization loaders."""

import numpy as np

from src.data.hwild import HWILD_ROOMS

WIMANS_EXTENT_M = (5.10, 10.30)
WIMANS_BOUNDS = (0.0, WIMANS_EXTENT_M[0], 0.0, WIMANS_EXTENT_M[1])

# One canonical TX-centered square frame shared by every coordinate-predicting localizer (THAT,
# ResNet1D, density, DEM, coords, and the unified-room density/set runners). The transmitter sits at
# the centre (0, 0) and the normalized [0, 1]^2 output covers [-L, +L] metres on both axes. It is
# independent of room extent so a person behind or beside the transmitter is representable; L=16 m
# covers the union of the current WiMANS and H-WILD TX-frame geometry (max |coordinate| 14 m).
TX_FRAME_HALF_EXTENT_M = 16.0
TX_FRAME_BOUNDS_M = (-TX_FRAME_HALF_EXTENT_M, TX_FRAME_HALF_EXTENT_M,
                     -TX_FRAME_HALF_EXTENT_M, TX_FRAME_HALF_EXTENT_M)
TX_FRAME_SPAN_M = (2.0 * TX_FRAME_HALF_EXTENT_M, 2.0 * TX_FRAME_HALF_EXTENT_M)
TX_FRAME_NAME = "tx_centered_square_16m"


def tx_frame_metadata():
    """
    [description]
    : serializable description of the coordinate frame stored in checkpoints/results, so a model
      trained under a different chart cannot be silently decoded with this one.
    """
    return {"name": TX_FRAME_NAME, "bounds_m": list(TX_FRAME_BOUNDS_M),
            "span_m": list(TX_FRAME_SPAN_M)}


def tx_xy_meters_to_normalized(var_xy_m):
    """
    [description]
    : map positions in metres from the transmitter into the centered [0, 1]^2 frame:
      normalized = (meters + L) / (2L).
    """
    var_xy = np.asarray(var_xy_m, dtype=np.float32)
    var_out = np.empty_like(var_xy)
    var_out[..., 0] = ((var_xy[..., 0] - TX_FRAME_BOUNDS_M[0])
                       / TX_FRAME_SPAN_M[0])
    var_out[..., 1] = ((var_xy[..., 1] - TX_FRAME_BOUNDS_M[2])
                       / TX_FRAME_SPAN_M[1])
    return var_out


def tx_xy_normalized_to_meters(var_xy_norm):
    """
    [description]
    : inverse of tx_xy_meters_to_normalized: meters = normalized * 2L - L.
    """
    var_xy = np.asarray(var_xy_norm, dtype=np.float32)
    var_out = np.empty_like(var_xy)
    var_out[..., 0] = var_xy[..., 0] * TX_FRAME_SPAN_M[0] + TX_FRAME_BOUNDS_M[0]
    var_out[..., 1] = var_xy[..., 1] * TX_FRAME_SPAN_M[1] + TX_FRAME_BOUNDS_M[2]
    return var_out


def tx_layout_units_to_normalized(var_xy_layout):
    """
    [description]
    : preset["layouts"] stores positions in units of 10 m from the transmitter; convert one such
      coordinate (or an array) to metres, then to the centered normalized frame.
    """
    return tx_xy_meters_to_normalized(np.asarray(var_xy_layout, dtype=np.float32) * 10.0)


def density_sigma_m_to_normalized(var_sigma_m):
    """
    [description]
    : density.sigma is defined in metres in the physical TX frame; the kernel grid is normalized, so
      the Gaussian width is converted by the isotropic frame span.
    """
    return float(np.asarray(var_sigma_m, dtype=np.float32)) / TX_FRAME_SPAN_M[0]


def room_span_for(var_room):
    """Per-room (x_span, y_span) in meters. WiMANS rooms use the fixed WIMANS_EXTENT_M frame;
    H-WILD rooms use their own capture geometry."""
    if var_room in HWILD_ROOMS:
        var_meta = HWILD_ROOMS[var_room]
        return (var_meta["x_range"][1] - var_meta["x_range"][0],
                var_meta["y_range"][1] - var_meta["y_range"][0])
    return WIMANS_EXTENT_M


def shared_tx_frame_bounds_m():
    """Return the fixed centered TX frame bounds (x_min, x_max, y_min, y_max) in metres."""
    return TX_FRAME_BOUNDS_M
