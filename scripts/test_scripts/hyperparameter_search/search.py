"""Nested WiMANS room-holdout hyperparameter search for localization models."""

import argparse
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

ROOMS = ("empty_room", "meeting_room", "classroom")
SEARCH_GRID = {
    "lr": (0.0003, 0.0012, 0.003),
    "weight_decay": (0.0, 0.0001),
    "batch_size": (16, 32),
}
VARIANTS = {
    "that": {"model": "localizer", "task": "localization", "localizer_backbone": "that",
             "metric": "avg_mean_error_m", "prefix": "hwild"},
    "resnet1d": {"model": "localizer", "task": "localization",
                 "localizer_backbone": "resnet1d",
                 "metric": "avg_mean_error_m", "prefix": "hwild"},
    "density": {"model": "density_map", "task": "location", "metric": "avg_position_error_m",
                "prefix": "nn", "head": "density"},
    "density_resnet1d": {"model": "density_map", "task": "location",
                         "metric": "avg_position_error_m", "prefix": "nn",
                         "head": "density", "nn_backbone": "resnet1d"},
    "coords": {"model": "density_map", "task": "location", "metric": "avg_position_error_m",
               "prefix": "nn", "head": "coords"},
    "coords_resnet1d": {"model": "density_map", "task": "location",
                        "metric": "avg_position_error_m", "prefix": "nn",
                        "head": "coords", "nn_backbone": "resnet1d"},
    "density_dem": {"model": "density_map_dem", "task": "location",
                    "metric": "avg_position_error_m", "prefix": "nn"},
    "density_dem_resnet1d": {"model": "density_map_dem", "task": "location",
                             "metric": "avg_position_error_m", "prefix": "nn",
                             "nn_backbone": "resnet1d"},
    "amar": {"model": "AMAR_WO_RVQ", "task": "location", "metric": "avg_total_error",
             "prefix": "nn"},
    "amar_thatv": {"model": "AMAR_WO_RVQ", "task": "location",
                   "metric": "avg_total_error", "prefix": "nn", "nn_backbone": "thatv"},
}


def configurations():
    return [
        {"lr": var_lr, "weight_decay": var_decay, "batch_size": var_batch}
        for var_lr, var_decay, var_batch in itertools.product(
            SEARCH_GRID["lr"], SEARCH_GRID["weight_decay"], SEARCH_GRID["batch_size"])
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


def _run(var_variant_name, var_variant, var_config, var_train_rooms, var_test_room,
         var_save_dir, var_epochs, var_repeat):
    var_prefix = var_variant["prefix"]
    var_cmd = [
        sys.executable, "scripts/run_cross_domain.py",
        "--model", var_variant["model"], "--task", var_variant["task"],
        "--train_dataset", "wimans", "--test_dataset", "wimans",
        "--train_envs", ",".join(var_train_rooms), "--test_envs", var_test_room,
        "--repeat", str(var_repeat), "--epochs", str(var_epochs),
        "--hp", f"{var_prefix}.lr={var_config['lr']}",
        "--hp", f"{var_prefix}.weight_decay={var_config['weight_decay']}",
        "--hp", f"{var_prefix}.batch_size={var_config['batch_size']}",
        "--hp", f"path.save_dir={var_save_dir}",
    ]
    if var_variant.get("localizer_backbone"):
        var_cmd.extend(["--backbone", var_variant["localizer_backbone"], "--features", "avg",
                        "--standardize", "window"])
    if var_variant.get("head"):
        var_cmd.extend(["--hp", f"density.head={var_variant['head']}"])
    if var_variant.get("nn_backbone"):
        var_cmd.extend(["--hp", f"nn.backbone={var_variant['nn_backbone']}"])
    print(f"Running {var_variant_name} {var_config}: {' '.join(var_cmd)}")
    subprocess.run(var_cmd, check=True)
    var_result, var_result_path = _read_result(var_save_dir)
    var_score = _metric(var_result, var_test_room, var_variant)
    return {"score": var_score, "result_path": var_result_path,
            "train_rooms": var_train_rooms, "test_room": var_test_room}


def run_search(var_variant_name, var_epochs=60, var_search_repeat=1, var_final_repeat=3):
    var_variant = VARIANTS[var_variant_name]
    var_grid = configurations()
    var_root = os.path.join("output", "hyperparameter_search", var_variant_name)
    os.makedirs(var_root, exist_ok=True)
    var_report = {
        "protocol": "nested WiMANS leave-one-room-out; inner room selection only, outer room untouched",
        "variant": var_variant_name,
        "model": var_variant["model"],
        "task": var_variant["task"],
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
                               var_inner_room, var_save_dir, var_epochs, var_search_repeat)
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
                                var_outer_room, var_final_dir, var_epochs, var_final_repeat)
        var_report["outer_folds"][var_outer_room].update({
            "selected_config": var_best_config,
            "selection_score": sum(var_scores[str(var_best_idx)]) / len(var_scores[str(var_best_idx)]),
            "final_outer_score": var_final_result["score"],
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
    var_args = var_parser.parse_args()
    if var_args.list:
        for var_name, var_spec in VARIANTS.items():
            print(f"{var_name:12s} {var_spec['model']:16s} "
                  f"metric={var_spec['metric']} configs={len(configurations())}")
        return
    if not var_args.variant:
        var_parser.error("--variant is required unless --list is used")
    run_search(var_args.variant, var_args.epochs, var_args.search_repeat, var_args.final_repeat)


if __name__ == "__main__":
    main()
