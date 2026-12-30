"""
Nested WiMANS room-holdout hyperparameter search for localization models.

Each variant selects its learning rate / weight decay / batch size on inner REAL rooms, then runs
the selected config once on an untouched outer target. Density-head variants also search the
Gaussian target width density.sigma. --test-profile chooses that target:
    real      the held-out real WiMANS room
    synth     that room's <room><suffix> synthetic counterpart (same layout, simulated source)
    anywhere  the synthetic anywhere room (localizer, coords, density and DEM variants; continuous
              positions are rasterized layout-free for density/DEM)
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from configs.preset import preset

ROOMS = ("empty_room", "meeting_room", "classroom")


def _grid_values(var_name, var_default, var_cast):
    """
    [description]
    : the search grid axis, overridable per launch so an extended sweep (for example batch 64) does
      not require editing the file. Unset keeps the historical grid, which is what already-launched
      searches must continue to use.
    : var_name: environment variable holding a comma-separated list
    """
    var_raw = os.environ.get(var_name)
    if not var_raw:
        return var_default
    try:
        var_values = tuple(var_cast(var_item.strip()) for var_item in var_raw.split(",")
                           if var_item.strip())
    except ValueError as var_error:
        raise SystemExit(f"{var_name}={var_raw!r} is not a comma-separated list of "
                         f"{var_cast.__name__}") from var_error
    if not var_values:
        raise SystemExit(f"{var_name}={var_raw!r} is empty")
    return var_values


SEARCH_GRID = {
    "lr": _grid_values("SEARCH_LRS", (0.0003, 0.0012, 0.003), float),
    "weight_decay": _grid_values("SEARCH_WEIGHT_DECAYS", (0.0, 0.0001), float),
    "batch_size": _grid_values("SEARCH_BATCHES", (16, 32), int),
    # Density target width in metres in the physical TX frame. Only density-head variants search
    # this axis.
    "sigma": _grid_values("SEARCH_SIGMAS", (0.4, 0.6, 0.8), float),
    # Density map resolution only overridden for the localization hyperparameter search; the
    # global preset keeps grid_size=32 for non-search runs. Default 64 gives 0.5 m cells in the
    # centered 32 m frame. SEARCH_GRID_SIZES=64,128 searches both resolutions.
    "grid_size": _grid_values("SEARCH_GRID_SIZES", (64,), int),
}
VARIANTS = {
    "that": {"model": "localizer", "task": "localization", "localizer_backbone": "that",
             "metric": "avg_mean_error_m", "prefix": "hwild", "user_family": "single"},
    "resnet1d": {"model": "localizer", "task": "localization",
                 "localizer_backbone": "resnet1d",
                 "metric": "avg_mean_error_m", "prefix": "hwild", "user_family": "single"},
    "resnet_count": {"model": "resnet_count", "task": "count", "metric": "avg_mae",
                     "prefix": "nn", "user_family": "count"},
    "density": {"model": "density_map", "task": "localization", "metric": "avg_position_ospa_m",
                "prefix": "nn", "head": "density", "count_rule": "layout_free",
                "user_family": "multi", "supports_anywhere": True},
    "density_resnet1d": {"model": "density_map", "task": "localization",
                         "metric": "avg_position_ospa_m", "prefix": "nn",
                         "head": "density", "nn_backbone": "resnet1d",
                         "count_rule": "layout_free", "user_family": "multi",
                         "supports_anywhere": True},
    "coords": {"model": "density_map", "task": "localization", "metric": "avg_position_ospa_m",
               "prefix": "nn", "head": "coords", "user_family": "multi",
               "supports_anywhere": True},
    "coords_resnet1d": {"model": "density_map", "task": "localization",
                        "metric": "avg_position_ospa_m", "prefix": "nn",
                        "head": "coords", "nn_backbone": "resnet1d", "user_family": "multi",
                        "supports_anywhere": True},
    "density_dem": {"model": "density_map_dem", "task": "localization",
                    "metric": "avg_position_ospa_m", "prefix": "nn",
                    "count_rule": "layout_free", "user_family": "multi",
                    "supports_anywhere": True},
    "density_dem_resnet1d": {"model": "density_map_dem", "task": "localization",
                             "metric": "avg_position_ospa_m", "prefix": "nn",
                             "nn_backbone": "resnet1d", "count_rule": "layout_free",
                             "user_family": "multi", "supports_anywhere": True},
    "amar": {"model": "AMAR_WO_RVQ", "task": "location", "metric": "avg_position_ospa_m",
             "prefix": "nn", "user_family": "multi"},
    "amar_thatv": {"model": "AMAR_WO_RVQ", "task": "location",
                   "metric": "avg_position_ospa_m", "prefix": "nn", "nn_backbone": "thatv",
                   "user_family": "multi"},
    "amar_count": {"model": "AMAR_WO_RVQ", "task": "count", "metric": "avg_mae",
                   "prefix": "nn", "user_family": "count"},
}

# How the untouched outer room is evaluated. Selection always stays on the real inner rooms, so
# changing the profile changes only the final target, not which hyperparameters win.
#   real      the held-out real WiMANS room
#   synth     that room's synthetic counterpart "<room><suffix>" (same layout, simulated source)
#   anywhere  the synthetic anywhere room; it has no per-room layout, so only variants with
#             supports_anywhere (localizers, coords, density, DEM) can load it
TEST_PROFILES = {
    "real": {"test_dataset": "wimans", "suffix": "", "enable_synth": False, "anywhere": False,
             "anywhere_capable_only": False},
    "synth": {"test_dataset": "wimans_synth",
              "suffix": (preset["data"].get("synth_wimans") or {}).get("suffix", "_synth"),
              "enable_synth": True, "anywhere": False, "anywhere_capable_only": False},
    "anywhere": {"test_dataset": "anywhere", "suffix": "", "enable_synth": False,
                 "anywhere": True, "anywhere_capable_only": True},
}


def supports_anywhere(var_variant_name):
    """
    [description]
    : whether the variant's model can load the anywhere room's continuous multi-user positions.
      Single-target localizers carry localizer_backbone; coords, density and DEM opt in explicitly.
    """
    var_spec = (VARIANTS[var_variant_name] if isinstance(var_variant_name, str)
                else var_variant_name)
    return bool(var_spec.get("localizer_backbone") or var_spec.get("supports_anywhere"))


def uses_density_axes(var_variant_name):
    """
    [description]
    : whether the variant predicts a rendered density map and therefore consumes density.sigma and
      density.grid_size. The coords head predicts positions directly, so it keeps the base grid.
    """
    var_spec = (VARIANTS[var_variant_name] if isinstance(var_variant_name, str)
                else var_variant_name)
    return var_spec.get("head") == "density" or var_spec["model"] == "density_map_dem"


def uses_sigma(var_variant_name):
    """Backward-compatible name for whether the sigma search axis applies."""
    return uses_density_axes(var_variant_name)


def uses_grid_size(var_variant_name):
    """Whether the search-only density.grid_size axis applies."""
    return uses_density_axes(var_variant_name)


def configurations(var_variant_name=None):
    var_axes = ["lr", "weight_decay", "batch_size"]
    if var_variant_name is not None and uses_density_axes(var_variant_name):
        var_axes.extend(["sigma", "grid_size"])
    return [
        dict(zip(var_axes, var_values))
        for var_values in itertools.product(*(SEARCH_GRID[var_axis] for var_axis in var_axes))
    ]


def _read_result(var_save_dir):
    var_files = sorted(Path(var_save_dir, "cross_domain").glob("*.json"),
                       key=lambda var_path: var_path.stat().st_mtime)
    if not var_files:
        raise RuntimeError(f"runner produced no result JSON in {var_save_dir!r}")
    with var_files[-1].open(encoding="utf-8") as var_file:
        return json.load(var_file), str(var_files[-1])


def _metric(var_result, var_room, var_variant):
    var_env = (var_result.get("per_env") or {}).get(var_room) or {}
    var_value = var_env.get(var_variant["metric"])
    if var_value is None and var_variant["metric"].startswith("avg_"):
        var_value = var_env.get(var_variant["metric"][4:])
    if var_value is None:
        raise KeyError(f"result lacks {var_variant['metric']!r} for {var_room!r}; "
                       f"available: {sorted(var_env)}")
    return float(var_value)


def test_room_for(var_test_profile, var_outer_room):
    """
    [description]
    : the room key the final outer run scores. The anywhere source is one room with no per-layout
      counterpart; the synth source keeps the held-out room's identity so the profiles stay paired.
    """
    var_target = TEST_PROFILES[var_test_profile]
    if var_target["anywhere"]:
        return "anywhere"
    return f"{var_outer_room}{var_target['suffix']}"


def search_output_dir(var_variant_name, var_test_profile="real"):
    """
    [description]
    : real keeps the historical output/hyperparameter_search/<variant>/search.json path; the other
      profiles get their own tree so a synth run cannot overwrite the real run it is compared to.
    """
    var_root = Path("output", "hyperparameter_search")
    return var_root / var_variant_name if var_test_profile == "real" else (
        var_root / var_test_profile / var_variant_name)


def _run(var_variant_name, var_variant, var_config, var_train_rooms, var_test_room,
         var_save_dir, var_epochs, var_repeat, var_test_profile="real"):
    var_target = TEST_PROFILES[var_test_profile]
    if var_target["anywhere_capable_only"] and not supports_anywhere(var_variant_name):
        raise ValueError(f"--test-profile anywhere supports localizer, coords, density and DEM "
                         f"variants only; {var_variant_name} uses {var_variant['model']}")
    var_scored_room = test_room_for(var_test_profile, var_test_room)
    var_prefix = var_variant["prefix"]
    var_cmd = [
        sys.executable, "scripts/run_cross_domain.py",
        "--model", var_variant["model"], "--task", var_variant["task"],
        "--train_dataset", "wimans", "--test_dataset", var_target["test_dataset"],
        "--train_envs", ",".join(var_train_rooms), "--test_envs", var_scored_room,
        "--repeat", str(var_repeat), "--epochs", str(var_epochs),
        "--hp", f"{var_prefix}.lr={var_config['lr']}",
        "--hp", f"{var_prefix}.weight_decay={var_config['weight_decay']}",
        "--hp", f"{var_prefix}.batch_size={var_config['batch_size']}",
        "--hp", f"path.save_dir={var_save_dir}",
    ]
    if var_target["enable_synth"]:
        var_cmd.extend(["--hp", "data.synth_wimans.enabled=true"])
    if var_target["anywhere"]:
        var_cmd.extend(["--hp", "data.synth_wimans.anywhere=true"])
    if var_variant.get("localizer_backbone"):
        var_cmd.extend(["--backbone", var_variant["localizer_backbone"], "--features", "avg",
                        "--standardize", "window"])
    if var_variant.get("head"):
        var_cmd.extend(["--hp", f"density.head={var_variant['head']}"])
    if "sigma" in var_config:
        var_cmd.extend(["--hp", f"density.sigma={var_config['sigma']}"])
    if "grid_size" in var_config:
        var_cmd.extend(["--hp", f"density.grid_size={var_config['grid_size']}"])
    if var_variant.get("nn_backbone"):
        var_cmd.extend(["--hp", f"nn.backbone={var_variant['nn_backbone']}"])
    if var_variant.get("count_rule"):
        var_cmd.extend(["--hp", f"density.count_rule={var_variant['count_rule']}"])
    print(f"Running {var_variant_name} {var_config}: {' '.join(var_cmd)}")
    subprocess.run(var_cmd, check=True)
    var_result, var_result_path = _read_result(var_save_dir)
    var_score = _metric(var_result, var_scored_room, var_variant)
    return {"score": var_score, "result_path": var_result_path,
            "train_rooms": var_train_rooms, "test_room": var_scored_room,
            "test_profile": var_test_profile}


def run_search(var_variant_name, var_epochs=60, var_search_repeat=1, var_final_repeat=3,
               var_test_profile="real"):
    var_variant = VARIANTS[var_variant_name]
    var_grid = configurations(var_variant_name)
    var_target = TEST_PROFILES[var_test_profile]
    if var_target["anywhere_capable_only"] and not supports_anywhere(var_variant_name):
        raise ValueError(f"--test-profile anywhere supports localizer, coords, density and DEM "
                         f"variants only; {var_variant_name} uses {var_variant['model']}")
    var_root = str(search_output_dir(var_variant_name, var_test_profile))
    os.makedirs(var_root, exist_ok=True)
    var_report = {
        "protocol": ("nested WiMANS leave-one-room-out; inner real-room selection, outer room "
                     "untouched; final target profile " + var_test_profile),
        "variant": var_variant_name,
        "model": var_variant["model"],
        "task": var_variant["task"],
        "selection_profile": "real",
        "test_profile": var_test_profile,
        "test_dataset": var_target["test_dataset"],
        "selection_metric": var_variant["metric"],
        "epochs": var_epochs,
        "search_repeat": var_search_repeat,
        "final_repeat": var_final_repeat,
        "grid": var_grid,
        "outer_folds": {},
    }

    for var_outer_room in ROOMS:
        var_outer_train = [var_room for var_room in ROOMS if var_room != var_outer_room]
        var_scores = {str(var_idx): [] for var_idx in range(len(var_grid))}
        var_inner_results = []
        for var_inner_room in var_outer_train:
            var_inner_train = [var_room for var_room in var_outer_train
                               if var_room != var_inner_room]
            for var_idx, var_config in enumerate(var_grid):
                var_tag = f"outer_{var_outer_room}/inner_{var_inner_room}/config_{var_idx:02d}"
                var_save_dir = os.path.join(var_root, var_tag)
                var_run = _run(var_variant_name, var_variant, var_config, var_inner_train,
                               var_inner_room, var_save_dir, var_epochs, var_search_repeat,
                               var_test_profile="real")
                var_scores[str(var_idx)].append(var_run["score"])
                var_inner_results.append({**var_run, "config_index": var_idx})
            var_report["outer_folds"][var_outer_room] = {
                "train_rooms": var_outer_train,
                "inner_results": var_inner_results,
                "config_mean_scores": {
                    var_idx: sum(var_values) / len(var_values)
                    for var_idx, var_values in var_scores.items() if var_values
                },
            }
            _write_report(var_root, var_report)

        var_best_idx = min(
            range(len(var_grid)),
            key=lambda var_idx: sum(var_scores[str(var_idx)]) / len(var_scores[str(var_idx)]))
        var_best_config = var_grid[var_best_idx]
        var_final_dir = os.path.join(var_root, f"outer_{var_outer_room}", "final")
        var_final_result = _run(var_variant_name, var_variant, var_best_config, var_outer_train,
                                var_outer_room, var_final_dir, var_epochs, var_final_repeat,
                                var_test_profile=var_test_profile)
        var_report["outer_folds"][var_outer_room].update({
            "selected_config": var_best_config,
            "selection_score": sum(var_scores[str(var_best_idx)]) / len(var_scores[str(var_best_idx)]),
            "final_outer_score": var_final_result["score"],
            "final_test_room": var_final_result["test_room"],
            "final_result_path": var_final_result["result_path"],
        })
        _write_report(var_root, var_report)

    var_global_scores = {str(var_idx): [] for var_idx in range(len(var_grid))}
    for var_fold in var_report["outer_folds"].values():
        for var_idx, var_score in var_fold["config_mean_scores"].items():
            var_global_scores[var_idx].append(var_score)
    var_global_best_idx = min(
        range(len(var_grid)),
        key=lambda var_idx: sum(var_global_scores[str(var_idx)])
        / len(var_global_scores[str(var_idx)]))
    var_report["overall_selection"] = {
        "config": var_grid[var_global_best_idx],
        "mean_inner_room_score": (
            sum(var_global_scores[str(var_global_best_idx)])
            / len(var_global_scores[str(var_global_best_idx)])),
        "note": "selected from inner room-validation scores; outer-fold scores above remain the "
                "unbiased evaluation",
    }
    _write_report(var_root, var_report)
    print(f"Search complete: {Path(var_root, 'search.json')}")
    return var_report


def _write_report(var_root, var_report):
    var_path = Path(var_root, "search.json")
    var_tmp_path = Path(var_root, "search.json.tmp")
    with var_tmp_path.open("w", encoding="utf-8") as var_file:
        json.dump(var_report, var_file, indent=2)
    var_tmp_path.replace(var_path)


def main(var_default_variant=None):
    var_parser = argparse.ArgumentParser(description=__doc__)
    var_parser.add_argument("--variant", choices=tuple(VARIANTS), default=var_default_variant)
    var_parser.add_argument("--list", action="store_true")
    var_parser.add_argument("--epochs", type=int, default=60)
    var_parser.add_argument("--search-repeat", type=int, default=1)
    var_parser.add_argument("--final-repeat", type=int, default=3)
    var_parser.add_argument("--test-profile", choices=tuple(TEST_PROFILES), default="real",
                            help="final outer target: real held-out room, its synth counterpart, "
                                 "or the anywhere source (localizer, coords, density and DEM "
                                 "variants)")
    var_args = var_parser.parse_args()
    if var_args.list:
        for var_name, var_spec in VARIANTS.items():
            print(f"{var_name:12s} {var_spec['model']:16s} "
                  f"metric={var_spec['metric']} configs={len(configurations(var_name))}")
        print(f"test profiles: {', '.join(TEST_PROFILES)} "
              f"(anywhere supports localizer, coords, density and DEM variants)")
        return
    if not var_args.variant:
        var_parser.error("--variant is required unless --list is used")
    run_search(var_args.variant, var_args.epochs, var_args.search_repeat, var_args.final_repeat,
               var_args.test_profile)


if __name__ == "__main__":
    main()
