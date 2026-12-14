"""Factorial few-shot localization matrix for teacher initialization, support ratio, and KD weight."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from localization_matrix_utils import TRANSFER_PAIRS, localization_folds, output_root


FEW_SHOT_RATIOS = (0.01, 0.05, 0.10, 0.20)
KD_WEIGHTS = (0.0, 0.1, 0.3, 1.0, 3.0)
BACKBONES = ("that", "resnet1d")


def build_cells(var_repeat=3, var_teacher_epochs=60, var_student_epochs=60,
                var_backbones=("resnet1d",)):
    var_cells = []
    for var_source, var_target in TRANSFER_PAIRS:
        for var_test_room, var_train_rooms, var_test_rooms in localization_folds(
                var_source, var_target):
            for var_backbone in var_backbones:
                for var_init in (True, False):
                    for var_ratio in FEW_SHOT_RATIOS:
                        for var_kd_weight in KD_WEIGHTS:
                            var_tag = (f"{var_source}_to_{var_target}_{var_test_room}_"
                                       f"{var_backbone}_init{int(var_init)}_"
                                       f"fs{var_ratio:g}_kd{var_kd_weight:g}")
                            var_save_dir = os.path.join(
                                output_root("few_shot_matrix", var_source, var_target), var_tag)
                            var_cmd = [
                                sys.executable, "scripts/run_few_shot_multi_rooms.py",
                                "--model", "room_localizer", "--task", "localization",
                                "--train_dataset", var_source, "--test_dataset", var_target,
                                "--train_rooms", ",".join(var_train_rooms),
                                "--test_rooms", ",".join(var_test_rooms),
                                "--support_rooms", ",".join(var_test_rooms),
                                "--backbone", var_backbone, "--features", "avg",
                                "--standardize", "window", "--repeat", str(var_repeat),
                                "--teacher_epochs", str(var_teacher_epochs),
                                "--student_epochs", str(var_student_epochs),
                                "--few_shot_ratio", str(var_ratio),
                                "--kd_weight", str(var_kd_weight),
                                "--hp", f"path.save_dir={var_save_dir}",
                            ]
                            if not var_init:
                                var_cmd.append("--no_init_from_teacher")
                            var_cells.append({
                                "name": var_tag,
                                "source": var_source,
                                "target": var_target,
                                "test_room": var_test_room,
                                "backbone": var_backbone,
                                "init_from_teacher": var_init,
                                "few_shot_ratio": var_ratio,
                                "kd_weight": var_kd_weight,
                                "cmd": var_cmd,
                            })
    return var_cells


def collect():
    var_files = sorted(Path("output/few_shot_matrix").glob("**/few_shot_multi_rooms/*.json"))
    if not var_files:
        print("No few-shot matrix results found.")
        return
    print("source -> target | room | backbone | init | ratio | KD | student MDE ± SE (m) | "
          "teacher MDE ± SE (m)")
    for var_path in var_files:
        try:
            with var_path.open(encoding="utf-8") as var_file:
                var_data = json.load(var_file)
        except (OSError, json.JSONDecodeError) as var_error:
            print(f"{var_path}: unable to read result: {var_error}")
            continue
        for var_room, var_metrics in (var_data.get("per_env") or {}).items():
            print(f"{var_data.get('train_dataset')} -> {var_data.get('test_dataset')} | "
                  f"{var_room} | {var_data.get('backbone')} | "
                  f"{var_data.get('init_from_teacher')} | {var_data.get('few_shot_ratio')} | "
                  f"{var_data.get('kd_weight')} | "
                  f"{var_metrics.get('avg_student_mean_error_m', float('nan')):.4f} | "
                  f"{var_metrics.get('se_student_mean_error_m', float('nan')):.4f} | "
                  f"{var_metrics.get('avg_teacher_mean_error_m', float('nan')):.4f} | "
                  f"{var_metrics.get('se_teacher_mean_error_m', float('nan')):.4f}")


def main():
    var_parser = argparse.ArgumentParser(description=__doc__)
    var_action = var_parser.add_mutually_exclusive_group(required=True)
    var_action.add_argument("--list", action="store_true", help="list every factorial cell")
    var_action.add_argument("--run", type=int, help="run one 1-based cell")
    var_action.add_argument("--run-all", action="store_true", help="run the full matrix sequentially")
    var_action.add_argument("--collect", action="store_true", help="summarize saved results")
    var_parser.add_argument("--repeat", type=int, default=3)
    var_parser.add_argument("--teacher-epochs", type=int, default=60)
    var_parser.add_argument("--student-epochs", type=int, default=60)
    var_parser.add_argument("--backbones", default="resnet1d",
                            help="comma-separated subset of THAT and ResNet1D")
    var_args = var_parser.parse_args()
    var_backbones = tuple(var_item.strip() for var_item in var_args.backbones.split(","))
    if not var_backbones or set(var_backbones) - set(BACKBONES):
        var_parser.error(f"--backbones must be selected from {BACKBONES}")
    var_cells = build_cells(var_args.repeat, var_args.teacher_epochs, var_args.student_epochs,
                            var_backbones)
    if var_args.list:
        print(f"{len(var_cells)} cells: {len(TRANSFER_PAIRS)} profile pairs × target-room folds × "
              "backbone × init × few-shot ratio × KD weight")
        for var_index, var_cell in enumerate(var_cells, start=1):
            print(f"{var_index:5d} {var_cell['name']}")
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
