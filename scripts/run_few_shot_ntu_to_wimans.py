"""
[file]          run_few_shot_ntu_to_wimans.py
[description]   Few-shot knowledge distillation for the NTU-Fi HAR -> WiMANS activity transfer.

                Teacher : AMAR_WO_RVQ trained on every NTU-Fi HAR capture of the shared activities,
                          then frozen.
                Student : AMAR_WO_RVQ warm-started from the teacher and fine-tuned on a small fraction
                          of the WiMANS pool (--few_shot_ratio) with HungarianMatchingLoss plus
                          --kd_weight * SetDistillationLoss against the frozen teacher.
                Test    : the WiMANS query frames, held out of both the support set and the student's
                          validation slice, so the reported metrics are on frames neither model was
                          tuned on. The teacher (the source-only model, which is what
                          scripts/run_ntu_to_wimans.py reports) and the trivial majority-activity
                          baseline are reported alongside.

                --activities picks the label space and therefore what the WiMANS test set contains:

                    shared        (default) only the activity names both datasets have. NTU-Fi HAR and
                                  WiMANS share {walk} alone, so this is walk against no-object and
                                  every query frame is positive: the teacher scores perfectly and the
                                  run only shows whether fine-tuning degrades it.
                    walk_nothing  that vocabulary plus WiMANS's idle activity "nothing", so the target
                                  test is walking against nothing. The source has no "nothing"
                                  captures, so only the few-shot student can learn that class.
                    union         every activity of both datasets, mapped by name (14 classes: the 6
                                  NTU-Fi HAR classes and the 9 WiMANS activities, "walk" shared). The
                                  teacher is trained on NTU-Fi HAR's 6 and tested on all 9 WiMANS
                                  activities, the 8 target-only ones included.

                Both runners build the task through
                src.data.activity_transfer.prepare_transfer_task with the same seed, --few_shot_ratio
                and --activities, so the pure-split and few-shot numbers are on exactly the same query
                frames.

                Example:
                    python scripts/run_few_shot_ntu_to_wimans.py --activities walk_nothing --kd_weight 1.0
                    python scripts/run_few_shot_ntu_to_wimans.py --activities union --few_shot_ratio 0.1
                    python scripts/run_few_shot_ntu_to_wimans.py --activities union --kd_weight 0

                Dataset paths, features, band and window length come from the preset (see
                configs/preset.py); --hp overrides any of them for one run, e.g.
                --hp ntu_har.path=/data/ntu_har. The WiMANS occupant filter is --wimans_users
                (default "1"); widening it gives the set-prediction head several real targets per
                frame, which is what lets its queries specialise (see --wimans_users).
"""
#
#

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.preset import preset
from src.data.activity_transfer import (ACTIVITY_VOCABULARIES, majority_activity,
                                        majority_query_metrics, prepare_transfer_task)
from src.models import run_AMAR_WO_RVQ_few_shot
from src.data.load_data import wimans_room_names
from src.utils import (save_run_outputs, build_run_stem, join_envs, run_timestamp, reserve_viz_dir,
                       build_parser, apply_hp_overrides, viz_path_for_output)

#
#
VAR_METRIC_NAMES = ("accuracy", "precision", "recall", "f1_score",
                    "perfect_prediction_percentage", "total_error",
                    "micro_f1", "present_f1", "present_recall")


def parse_args():
    """
    [description]
    : command line arguments for the NTU-Fi HAR -> WiMANS few-shot run.
    """
    var_args = build_parser(var_flags=("repeat", "hp"),
                            var_overrides={"repeat": {"default": 3}})
    var_args.add_argument("--activities", default="shared", choices=ACTIVITY_VOCABULARIES,
                          help="label space of the transfer, and therefore what the WiMANS test set "
                               "holds: 'shared' (default) only the activity names both datasets have "
                               "(on NTU-Fi HAR x WiMANS that is {walk} alone, a walk-vs-no-object task "
                               "with no negatives); 'walk_nothing' adds WiMANS's idle activity, so the "
                               "target test is walking against nothing; 'union' keeps every activity of "
                               "both datasets (14 classes).")
    var_args.add_argument("--wimans_rooms", default=None, type=str,
                          help="comma-separated WiMANS rooms forming the support/query pool "
                               "(default preset['data']['environment'])")
    var_args.add_argument("--wimans_users", default="1", type=str,
                          help="comma-separated occupant counts of the WiMANS support/query pool "
                               "(default '1', matching NTU-Fi HAR's single-person captures). A "
                               "single-occupant pool gives the set-prediction head exactly one real "
                               "target per frame, so the Hungarian matching uses a single query and "
                               "the head collapses to a single-query classifier; widening it, e.g. "
                               "'1,2,3', gives the matching several real targets per frame and is "
                               "what lets the queries specialise. The NTU-Fi HAR teacher is still "
                               "single-person, so pair this with the set-aware distillation in "
                               "SetDistillationLoss or the KD term re-imposes the collapse.")
    var_args.add_argument("--standardize", default="window", choices=("none", "window"),
                          help="'window' z-scores each CSI window, removing the per-device gain/AGC "
                               "scale that differs between NTU-Fi HAR and WiMANS; 'none' feeds raw "
                               "amplitude")
    var_args.add_argument("--few_shot_ratio", default=0.05, type=float,
                          help="fraction of the WiMANS pool used to fine-tune the student; it also "
                               "defines the query frames the pure-split runner is scored on")
    var_args.add_argument("--kd_weight", default=1.0, type=float,
                          help="weight of the distillation term (0 = supervised few-shot only)")
    var_args.add_argument("--kd_temperature", default=1.0, type=float,
                          help="temperature of the distillation soft targets")
    var_args.add_argument("--separation_weight", default=None, type=float,
                          help="weight of QuerySeparationLoss on the student: a supervised contrastive "
                               "term on the Hungarian-matched query embeddings, so the representation "
                               "separates activities instead of leaving it to class_embed. Default: "
                               "preset['nn']['loss']['separation_weight'] (0 = off).")
    var_args.add_argument("--no_init_from_teacher", action="store_true",
                          help="start the student from random weights instead of the teacher's")
    var_args.add_argument("--no_compile", action="store_true",
                          help="disable torch.compile of the feature extractors")
    var_args.add_argument("--teacher_epochs", default=None, type=int,
                          help="override the teacher's epochs (default preset['nn']['epoch'])")
    var_args.add_argument("--student_epochs", default=None, type=int,
                          help="override the student's epochs (default preset['nn']['epoch'])")
    return var_args.parse_args()


def format_result(var_result, var_shared, var_majority_name):
    """
    [description]
    : human-readable report: student, teacher and majority-activity baseline per target room.
    """
    #
    #
    var_lines = ["=" * 80,
                 f"NTU-Fi HAR -> WiMANS FEW-SHOT ACTIVITY DISTILLATION "
                 f"(support {var_result['few_shot_ratio']:.2%}, kd_weight {var_result['kd_weight']}, "
                 f"kd_temperature {var_result['kd_temperature']}, "
                 f"separation_weight {var_result['separation_weight']})",
                 f"Shared activities ({var_result['vocabulary']}): {var_shared} | support frames: "
                 f"{var_result['support_frames']} | query frames: {var_result['query_frames']} | "
                 f"occupants: {var_result['wimans_users']}",
                 "=" * 80]
    for var_room, var_env_result in var_result["per_env"].items():
        var_lines.append(f"\n{var_room}:")
        for var_who, var_note in (("student", ""), ("teacher", "  (NTU-Fi HAR teacher, no WiMANS fine-tuning)")):
            var_lines.append(f"  {var_who.capitalize():8s}" + " | ".join(
                f"{var_label} {var_env_result[f'avg_{var_who}_{var_name}']:.4f} ± "
                f"{var_env_result[f'se_{var_who}_{var_name}']:.4f} (SE)"
                for var_name, var_label in (("micro_f1", "microF1"), ("present_f1", "presentF1"),
                                            ("accuracy", "Acc(TN-inflated)"),
                                            ("perfect_prediction_percentage", "PPP"),
                                            ("total_error", "Total Error"))) + var_note)
        var_lines.append("  Majority" + " | ".join(
            f"{var_label} {var_env_result[f'majority_{var_name}']:.4f}"
            for var_name, var_label in (("micro_f1", "microF1"), ("present_f1", "presentF1"),
                                        ("accuracy", "Acc(TN-inflated)"),
                                        ("perfect_prediction_percentage", "PPP"),
                                        ("total_error", "Total Error"))))
        # how many of the head's num_obj_queries slots the Hungarian matching actually assigns an
        # occupant to -- 1 means the set predictor has collapsed to a single-query classifier
        var_clustering = var_env_result.get("clustering", {})
        if var_clustering:
            var_lines.append("  Slots    " + " | ".join(
                f"{var_who} {len(var_clustering[var_who]['slots'])}/"
                f"{var_result['num_obj_queries']} used" for var_who in ("teacher", "student")))
    var_lines.append(
        f"\nMajority activity: {var_majority_name} (the most frequent NTU-Fi HAR activity; always "
        f"predicting it is the reference to beat)")
    var_lines.append(
        "Read microF1 / presentF1. Acc(TN-inflated) averages a per-class accuracy in which a class "
        "absent from a single-occupant frame is a true negative, so it sits near (C-2)/C whatever the "
        "model does -- on this vocabulary a constant and a random guess land on the same number.")
    return "\n".join(var_lines)


def run():
    """
    [description]
    : run the NTU-Fi HAR -> WiMANS few-shot distillation.
    """
    #
    #
    SEED = 103
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    #
    var_args = parse_args()
    var_hp_applied = apply_hp_overrides(var_args.hp)
    #
    # ------------------------------- load the shared-activity task -------------------------------
    var_task = prepare_transfer_task(
        var_wimans_rooms=([var_room.strip() for var_room in var_args.wimans_rooms.split(',')]
                          if var_args.wimans_rooms else None),
        var_wimans_users=[var_user.strip() for var_user in var_args.wimans_users.split(',')],
        var_standardize=var_args.standardize,
        var_few_shot_ratio=var_args.few_shot_ratio,
        var_vocabulary=var_args.activities,
        # the runner recomputes the same split internally from the room names and ratio and never
        # touches the per-room query tensors, whose copy of 80% of the pool would push the run past
        # the job's memory. It also streams the pool itself (var_stream_pool): the union vocabulary
        # at --wimans_users 1,2,3 is ~20 GiB of frames, which does not fit a 32 GB job once the
        # support/validation copies and the source data sit beside it.
        var_with_query=False, var_stream_pool=True)
    var_shared = var_task["var_shared"]
    preset["nn"]["num_classes"] = var_task["var_num_classes"]
    preset["task"] = "activity"
    if len(var_shared) == 1:
        print(f"\nNOTE: the shared vocabulary is the single activity {var_shared[0]!r}, so this is a "
              f"{var_shared[0]!r}-vs-no-object detection task and every query frame is positive: the "
              f"teacher is already perfect on it and the run only shows whether fine-tuning degrades "
              f"it. Pass --activities walk_nothing to test it against WiMANS's idle frames, or "
              f"--activities union for every activity of both datasets.")
    #
    # --------------------------- the trivial always-majority baseline -----------------------------
    var_majority = majority_activity(var_task["ntu_class_indices"])
    var_majority_name = var_shared[var_majority] if var_majority >= 0 else None
    var_baseline = {var_room: {f"majority_{var_name}": float(majority_query_metrics(
        var_majority, var_query_classes, var_task["var_num_classes"])[var_name])
        for var_name in VAR_METRIC_NAMES}
        for var_room, var_query_classes in var_task["query_class_indices_by_env"].items()}
    #
    # ------------------------------------ run the distillation ------------------------------------
    var_output_dir = preset["path"].get("save_dir", "output")
    var_save_path = reserve_viz_dir(
        path=viz_path_for_output(var_output_dir, "few_shot_ntu_to_wimans", "ntu_har"))
    var_sep_weight = (preset["nn"]["loss"].get("separation_weight", 0.0)
                      if var_args.separation_weight is None else var_args.separation_weight)
    var_real_pool_envs = [var_room for var_room in var_task["pool_by_env"]
                          if var_room in preset["data"]["environment"]]
    var_support_envs = (var_real_pool_envs
                        if len(var_real_pool_envs) != len(var_task["pool_by_env"]) else None)
    var_per_env = run_AMAR_WO_RVQ_few_shot(
        var_task["train_sets_by_env"], var_task["pool_by_env"],
        var_few_shot_ratio=var_args.few_shot_ratio, var_kd_weight=var_args.kd_weight,
        var_kd_temperature=var_args.kd_temperature,
        var_teacher_epochs=var_args.teacher_epochs, var_student_epochs=var_args.student_epochs,
        var_init_from_teacher=not var_args.no_init_from_teacher,
        var_compile=not var_args.no_compile, var_repeat=var_args.repeat, var_task="activity",
        var_env="ntu_har", save_path=var_save_path, var_class_names=var_shared,
        var_separation_weight=var_args.separation_weight,
        var_support_rooms=var_support_envs)
    for var_room, var_metrics in var_baseline.items():
        if var_room in var_per_env:
            var_per_env[var_room].update(var_metrics)
    #
    var_result = {
        "protocol": "train NTU-Fi HAR teacher -> few-shot KD on the WiMANS pool -> test held-out "
                    "WiMANS query frames",
        "model": "AMAR_WO_RVQ",
        "task": "activity",
        "shared_activities": var_shared,
        "vocabulary": var_task["var_vocabulary"],
        "ntu_classes": var_task["var_ntu_classes"],
        "majority_activity": var_majority_name,
        "num_classes": var_task["var_num_classes"],
        "num_obj_queries": preset["nn"]["num_obj_queries"],
        "ntu_root": preset["ntu_har"]["path"],
        "ntu_splits": preset["ntu_har"]["splits"],
        "features": preset["ntu_har"]["features"],
        "wimans_rooms": var_args.wimans_rooms or wimans_room_names(),
        "wimans_users": var_args.wimans_users,
        "band": preset["data"]["wifi_band"],
        "length": preset["data"]["length"],
        "standardize": var_args.standardize,
        "few_shot_ratio": var_args.few_shot_ratio,
        "kd_weight": var_args.kd_weight,
        "kd_temperature": var_args.kd_temperature,
        "separation_weight": var_sep_weight,
        "init_from_teacher": not var_args.no_init_from_teacher,
        "compile": not var_args.no_compile,
        "support_frames": int(len(var_task["support_idx"])),
        "valid_frames": int(len(var_task["valid_idx"])),
        "query_frames": int(len(var_task["query_idx"])),
        "repeat": var_args.repeat,
        "teacher_epochs": (var_args.teacher_epochs if var_args.teacher_epochs is not None
                           else preset["nn"]["epoch"]),
        "student_epochs": (var_args.student_epochs if var_args.student_epochs is not None
                           else preset["nn"]["epoch"]),
        "nn": preset["nn"],
        "hp_overrides": var_hp_applied,
        "visualizations_dir": str(var_save_path),
        "per_env": var_per_env,
    }
    #
    var_formatted = format_result(var_result, var_shared, var_majority_name)
    var_formatted += f"\n\nVisualizations saved to: {var_save_path}"
    var_stem = build_run_stem("few_shot_ntu_to_wimans", "activity",
                              f"vocab-{var_task['var_vocabulary']}",
                              f"test-{join_envs(list(var_task['pool_by_env']))}",
                              f"fs{var_args.few_shot_ratio}", f"kd{var_args.kd_weight}",
                              f"r{var_args.repeat}", var_args.standardize, run_timestamp())
    var_json_path, var_txt_path = save_run_outputs(
        var_output_dir, "few_shot_ntu_to_wimans", var_stem, var_result, var_formatted)
    #
    print(var_formatted)
    print(f"\nResults saved to: {var_json_path}")
    print(f"Report saved to:  {var_txt_path}")
    print(f"Visualizations saved to: {var_save_path}")


if __name__ == "__main__":
    #
    #
    var_start = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - var_start))
