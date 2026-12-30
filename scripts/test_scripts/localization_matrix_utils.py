"""Shared fold definitions for cross-domain and few-shot localization matrices."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.localization_domains import (
    configure_localization_profiles,
    localization_profile_rooms,
)

TRANSFER_PAIRS = (
    ("wimans", "wimans"),
    ("wimans_synth", "wimans"),
    ("anywhere", "wimans"),
    ("hwild", "wimans"),
    ("mix", "wimans"), #mix == hwild + wimans 
    ("mix", "mix"),
    ("anywhere", "hwild"),
    ("wimans", "hwild"),
    ("anywhere", "mix"),
)


def localization_folds(var_source, var_target):
    """Create one target-room fold at a time, excluding overlapping rooms from training."""
    configure_localization_profiles((var_source, var_target))
    var_source_rooms = localization_profile_rooms(var_source)
    var_target_rooms = localization_profile_rooms(var_target)
    for var_test_room in var_target_rooms:
        var_train_rooms = [var_room for var_room in var_source_rooms
                           if var_room != var_test_room]
        if not var_train_rooms:
            raise ValueError(f"{var_source}->{var_target} leaves no training rooms "
                             f"when testing {var_test_room!r}")
        yield var_test_room, var_train_rooms, [var_test_room]


def output_root(var_kind, var_source, var_target):
    return os.path.join("output", var_kind, f"{var_source}_to_{var_target}")
