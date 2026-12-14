"""Run the requested zero-shot localization source→target matrix."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from localization_matrix_utils import TRANSFER_PAIRS, localization_folds, output_root


BACKBONES = ("that", "resnet1d")


def build_cells(var_repeat=3, var_epochs=60, var_backbones=BACKBONES):
    var_cells = []
    for var_source, var_target in TRANSFER_PAIRS:
        for var_test_room, var_train_rooms, var_test_rooms in localization_folds(
                var_source, var_target):
            var_fold = f"{var_source}_to_{var_target}_{var_test_room}"
            for var_backbone in var_backbones:
                var_save_dir = os.path.join(output_root("cross_domain_matrix", var_source, var_target),
                                            var_test_room, var_backbone)
                var_cells.append({
                    "name": f"{var_fold}_{var_backbone}",
                    "source": var_source,
                    "target": var_target,
                    "test_room": var_test_room,
                    "train_rooms": var_train_rooms,
                    "test_rooms": var_test_rooms,
                    "backbone": var_backbone,
                    "cmd": [
                        sys.executable, "scripts/run_cross_domain.py",
                        "--model", "localizer", "--task", "localization",
                        "--train_dataset", var_source, "--test_dataset", var_target,
                        "--train_envs", ",".join(var_train_rooms),
                        "--test_envs", ",".join(var_test_rooms),
                        "--backbone", var_backbone, "--features", "avg",
                        "--standardize", "window", "--repeat", str(var_repeat),
                        "--epochs", str(var_epochs),
                        "--hp", f"path.save_dir={var_save_dir}",
                    ],
                })
    return var_cells


def collect():
    var_files = sorted(Path("output/cross_domain_matrix").glob("**/cross_domain/*.json"))
    if not var_files:
        print("No cross-domain matrix results found.")
        return
    print("source -> target | held-out room | backbone | MDE (m) | SE (m) | constant (m)")
    for var_path in var_files:
        try:
            with var_path.open(encoding="utf-8") as var_file:
                var_data = json.load(var_file)
        except (OSError, json.JSONDecodeError) as var_error:
            print(f"{var_path}: unable to read result: {var_error}")
            continue
        var_rooms = var_data.get("per_env") or {}
        for var_room, var_metrics in var_rooms.items():
            def value(var_key):
                try:
                    return f"{float(var_metrics[var_key]):.4f}"
                except (KeyError, TypeError, ValueError):
                    return "n/a"

            print(f"{var_data.get('train_profile')} -> {var_data.get('test_profile')} | "
                  f"{var_room} | {var_data.get('backbone')} | "
                  f"{value('avg_mean_error_m')} | {value('se_mean_error_m')} | "
                  f"{value('avg_const_mean_error_m')}")


def main():
    var_parser = argparse.ArgumentParser(description=__doc__)
    var_action = var_parser.add_mutually_exclusive_group(required=True)
    var_action.add_argument("--list", action="store_true", help="list every run")
    var_action.add_argument("--run", type=int, help="run one 1-based cell")
    var_action.add_argument("--run-all", action="store_true", help="run every cell sequentially")
    var_action.add_argument("--collect", action="store_true", help="summarize saved results")
    var_parser.add_argument("--repeat", type=int, default=3)
    var_parser.add_argument("--epochs", type=int, default=60)
    var_parser.add_argument("--backbones", default="that,resnet1d",
                            help="comma-separated subset of THAT and ResNet1D")
    var_args = var_parser.parse_args()
    var_backbones = tuple(var_item.strip() for var_item in var_args.backbones.split(","))
    if not var_backbones or set(var_backbones) - set(BACKBONES):
        var_parser.error(f"--backbones must be selected from {BACKBONES}")
    var_cells = build_cells(var_args.repeat, var_args.epochs, var_backbones)
    if var_args.list:
        for var_index, var_cell in enumerate(var_cells, start=1):
            print(f"{var_index:4d} {var_cell['name']}: {len(var_cell['train_rooms'])} train room(s)")
    elif var_args.collect:
        collect()
    else:
        if var_args.run and not 1 <= var_args.run <= len(var_cells):
            var_parser.error(f"--run must be between 1 and {len(var_cells)}")
        var_selected = var_cells if var_args.run_all else [var_cells[var_args.run - 1]]
        for var_cell in var_selected:
            print(f"Running {var_cell['name']}: {' '.join(var_cell['cmd'])}")
            subprocess.run(var_cell["cmd"], check=True)


if __name__ == "__main__":
    main()
