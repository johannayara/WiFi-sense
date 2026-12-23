"""Fixed coordinate frame shared by the WiMANS and H-WILD localization loaders."""

import numpy as np

from src.data.hwild import HWILD_ROOMS, tx_frame_xy

WIMANS_EXTENT_M = (5.10, 10.30)
WIMANS_BOUNDS = (0.0, WIMANS_EXTENT_M[0], 0.0, WIMANS_EXTENT_M[1])


def room_span_for(var_room):
    """Per-room (x_span, y_span) in meters. WiMANS rooms use the fixed WIMANS_EXTENT_M frame;
    H-WILD rooms use their own capture geometry."""
    if var_room in HWILD_ROOMS:
        var_meta = HWILD_ROOMS[var_room]
        return (var_meta["x_range"][1] - var_meta["x_range"][0],
                var_meta["y_range"][1] - var_meta["y_range"][0])
    return WIMANS_EXTENT_M


def shared_tx_frame_bounds_m():
    """Return a dataset-metadata-derived frame, independent of held-out position labels."""
    var_x0, var_x1, var_y0, var_y1 = WIMANS_BOUNDS
    var_points = [np.asarray([[var_x, var_y] for var_x in (var_x0, var_x1)
                              for var_y in (var_y0, var_y1)], dtype=np.float32)]
    for var_room, var_meta in HWILD_ROOMS.items():
        var_rx0, var_rx1 = var_meta["x_range"]
        var_ry0, var_ry1 = var_meta["y_range"]
        var_corners = np.asarray([[var_x, var_y] for var_x in (var_rx0, var_rx1)
                                  for var_y in (var_ry0, var_ry1)], dtype=np.float32)
        for var_ap in var_meta["aps"]:
            var_points.append(tx_frame_xy(var_corners, var_room, var_ap))
    var_all_points = np.concatenate(var_points, axis=0)
    return (float(var_all_points[:, 0].min()), float(var_all_points[:, 0].max()),
            float(var_all_points[:, 1].min()), float(var_all_points[:, 1].max()))
