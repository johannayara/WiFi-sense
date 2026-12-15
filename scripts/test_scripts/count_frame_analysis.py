"""
[file]          count_frame_analysis.py
[description]   Per-frame count analysis for the density head: dump each frame's predicted count under
                every count rule, then compare the rules with paired tests.

                WHY THIS EXISTS. Every location run reports its count metrics as means over repeats
                (e.g. "Exact-count Accuracy 0.1508 ± 0.0104"), so three questions about counting cannot
                be answered from the reports:

                  - mass vs peak. The peak count and the mass count are two decisions applied to the
                    SAME predicted map. Comparing their repeat means throws away the pairing, and with
                    3-5 repeats the difference (typically 0.01-0.05 exact-count) is inside the noise.
                    A per-frame paired test is the only way to say which rule is better.
                  - can the model count at all. The reports print a constant-POSITION baseline but no
                    constant-COUNT baseline, so a count metric cannot be read as good or bad. This
                    script computes the analytic constant predictor on the identical frames.
                  - the empty class. `per_class_accuracy[0]` is a mean over repeats; the per-frame
                    dump exposes exactly which empty frames were right.

                The empty gate and the occupancy threshold are NOT re-derived here: they are read from
                the validation split exactly as the training run built it, with the same preset knobs
                pinned on the command line (--staged-count/--eval-threshold/--empty-threshold), so the
                dump scores the same decision rule the report scored.

                Two entry points:
                    dump     checkpoint + room -> <out>.npz of per-frame counts + <out>.json of metadata
                    compare  one or more dumps -> paired tests, per-file and pooled
                    baseline annotation only -> the constant-count predictor per room

                Usage:
                    python scripts/test_scripts/count_frame_analysis.py dump \
                        --checkpoint visualizations/cross_domain/empty_room_meeting_room/42/model.pth \
                        --env classroom --train_envs empty_room,meeting_room \
                        --out output/questions/q7/frames_classroom.npz

                    python scripts/test_scripts/count_frame_analysis.py compare \
                        --npz output/questions/q7/frames_classroom.npz \
                              output/questions/q7/frames_meeting_room.npz \
                        --out output/questions/q7/compare.json

                    python scripts/test_scripts/count_frame_analysis.py baseline \
                        --out output/questions/q6/baseline.json
"""
#
##

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
## the sibling helpers do the checkpoint/room loading, so this script never grows a second copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from configs.preset import preset

## the rules `dump` writes one column for; "template" is the occupancy-readout rule, the other two the
## layout-free pair the reports print side by side
COUNT_RULES = ("peak", "mass", "template")


#
## -------------------------------------------------------------------------------------------- ##
## ----------------------------------------- helpers ---------------------------------------- ##
## -------------------------------------------------------------------------------------------- ##
#
##
def parse_bool(var_value):
    """
    [description]
    : parse a CLI boolean the way the repo's --hp parser does ("true"/"false"/"none"), so a value with
      the same spelling can be passed both here and to run_main.py.
    """
    var_lower = str(var_value).strip().lower()
    if var_lower in ("true", "1", "yes"):
        return True
    if var_lower in ("false", "0", "no"):
        return False
    if var_lower in ("none", "null"):
        return None
    raise argparse.ArgumentTypeError(f"expected true/false/none, got {var_value!r}")


def parse_optional_float(var_value):
    """
    [description]
    : float, or None for "none"/"null" (the preset's documented "calibrate" value).
    """
    var_lower = str(var_value).strip().lower()
    if var_lower in ("none", "null", ""):
        return None
    return float(var_value)


def pin_preset(var_args):
    """
    [description]
    : set every preset knob the dump depends on, BEFORE any model or loader is built. These are the
      same knobs the training run pinned; a mismatch here would score a decision rule the report never
      used, which is the failure mode this script exists to avoid.
    """
    preset["data"]["wifi_band"] = [var_args.band]
    preset["density"]["count_rule"] = var_args.count_rule
    preset["density"]["staged_count"] = var_args.staged_count
    preset["density"]["eval_threshold"] = var_args.eval_threshold
    preset["density"]["empty_threshold"] = var_args.empty_threshold
    if var_args.encoder_norm:
        preset["nn"]["encoder_norm"] = var_args.encoder_norm
        ## resolve_encoder_norm() reads the env var first, so export the same value; a stale export on
        ## the cluster would otherwise silently rebuild a different norm than the preset says
        os.environ["AMAR_ENCODER_NORM"] = var_args.encoder_norm
    ## preprocessing is an env override too: unset it so the dump loads the same raw amplitude the
    ## checkpoint was trained on
    if not os.environ.get("AMAR_CSI_PREPROCESS"):
        os.environ["AMAR_CSI_PREPROCESS"] = "none"


def mean_se(var_values):
    """
    [description]
    : (mean, standard error) of a 1-D array; SE is 0 for a single value.
    """
    var_values = np.asarray(var_values, dtype=np.float64)
    var_se = float(var_values.std(ddof=1) / np.sqrt(len(var_values))) if len(var_values) > 1 else 0.0
    return float(var_values.mean()), var_se


def balanced_accuracy(var_true, var_pred, var_num_classes=6):
    """
    [description]
    : macro-average of the per-count accuracy over the count classes present in var_true, i.e. the
      metric the reports call "Balanced-count Accuracy" (count_metrics' balanced_accuracy). Reproduced
      here so the per-frame comparison uses the identical definition.
    """
    var_true = np.asarray(var_true).astype(int)
    var_pred = np.asarray(var_pred).astype(int)
    var_present = [var_class for var_class in range(var_num_classes) if np.any(var_true == var_class)]
    if not var_present:
        return 0.0
    return float(np.mean([np.mean(var_pred[var_true == var_class] == var_class)
                          for var_class in var_present]))


def count_scores(var_true, var_pred):
    """
    [description]
    : the three count metrics the reports print, on one array of per-frame predictions.
    """
    var_true = np.asarray(var_true).astype(int)
    var_pred = np.asarray(var_pred).astype(int)
    return {
        "exact": float(np.mean(var_true == var_pred)),
        "balanced": balanced_accuracy(var_true, var_pred),
        "mae": float(np.mean(np.abs(var_true - var_pred))),
        "per_class": {int(var_class): float(np.mean(var_pred[var_true == var_class] == var_class))
                      for var_class in range(6) if np.any(var_true == var_class)},
    }


def constant_counts(var_true):
    """
    [description]
    : the constant-count predictors on the same frames: for each k, predict every frame has k people.
      The "best" entries are the reference a real model must beat -- a count metric above them is the
      only evidence that the model counts. Reported for every k so the choice of reference is visible.
    """
    var_true = np.asarray(var_true).astype(int)
    var_rows = {}
    for var_k in range(6):
        var_rows[var_k] = count_scores(var_true, np.full_like(var_true, var_k))
    var_best_exact = max(var_rows, key=lambda var_k: var_rows[var_k]["exact"])
    var_best_mae = min(var_rows, key=lambda var_k: var_rows[var_k]["mae"])
    var_freq = np.bincount(var_true, minlength=6).astype(float)
    return {
        "per_k": var_rows,
        "best_exact_k": int(var_best_exact),
        "best_exact": var_rows[var_best_exact]["exact"],
        "best_mae_k": int(var_best_mae),
        "best_mae": var_rows[var_best_mae]["mae"],
        "true_frequency": {int(var_k): int(var_count) for var_k, var_count in enumerate(var_freq)},
        "true_share": {int(var_k): float(var_count / len(var_true))
                       for var_k, var_count in enumerate(var_freq)},
    }


#
## -------------------------------------------------------------------------------------------- ##
## ------------------------------------------- dump ----------------------------------------- ##
## -------------------------------------------------------------------------------------------- ##
#
##
def _coord_predict(var_model, var_x, var_device, var_batch_size=32):
    """
    [description]
    : forward the coordinate head over a whole array.
    : return: (xy (N, Q, 2) normalized, objectness logits (N, Q))
    """
    import torch
    var_xy_all, var_obj_all = [], []
    with torch.no_grad():
        for var_start in range(0, len(var_x), var_batch_size):
            var_batch = torch.from_numpy(np.asarray(var_x[var_start:var_start + var_batch_size],
                                                     dtype=np.float32)).to(var_device)
            var_xy, var_obj = var_model(var_batch)
            var_xy_all.append(var_xy.cpu().numpy())
            var_obj_all.append(var_obj.cpu().numpy())
    return np.concatenate(var_xy_all), np.concatenate(var_obj_all)


def _dump_coords(var_args, var_model, var_checkpoint, var_train_envs, var_device):
    """
    [description]
    : dump the coordinate head's per-frame count. The count is the number of queries whose objectness
      clears the validation-calibrated threshold (and, when the gate is enabled, the frame is counted
      empty if its maximum objectness is below the calibrated empty threshold). There is no mass/peak
      pair to compare: the head emits a point set, not a map, so only the "peak" column is written.
    """
    from src.utils_density import resolve_coord_count_decision, coord_objectness_maxima
    from visualize_density_checkpoint import load_room

    var_xy_valid, var_obj_valid, var_count_valid = [], [], []
    for var_env in var_train_envs:
        var_x, var_y = load_room(var_env, var_args.users)
        var_perm = np.random.RandomState(39).permutation(len(var_x))
        var_num_valid = max(1, int(round(0.1 * len(var_x))))
        var_idx = np.sort(var_perm[:var_num_valid])
        var_xy, var_obj = _coord_predict(var_model, var_x[var_idx], var_device)
        var_xy_valid.append(var_xy)
        var_obj_valid.append(var_obj)
        var_count_valid.append(np.asarray(var_y[var_idx]).sum(axis=1).round())
    var_obj_valid = np.concatenate(var_obj_valid)
    var_count_valid = np.asarray(np.concatenate(var_count_valid)).astype(int)
    var_empty_threshold, var_count_threshold = resolve_coord_count_decision(
        var_obj_valid, var_count_valid)

    var_x, var_y = load_room(var_args.env, var_args.users)
    var_xy, var_obj = _coord_predict(var_model, var_x, var_device)
    var_prob = 1.0 / (1.0 + np.exp(-var_obj.astype(np.float64)))
    var_counts = (var_prob > var_count_threshold).sum(axis=1).astype(int)
    if var_empty_threshold is not None:
        var_counts = np.where(coord_objectness_maxima(var_obj) < var_empty_threshold, 0, var_counts)
    var_true = np.asarray(var_y).sum(axis=1).round().astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(var_args.out)), exist_ok=True)
    var_npz_path = var_args.out if var_args.out.endswith(".npz") else var_args.out + ".npz"
    np.savez_compressed(var_npz_path, true=var_true, peak=var_counts.astype(int))
    var_meta = {
        "checkpoint": var_args.checkpoint,
        "model_name": "density_map_coords",
        "env": var_args.env,
        "train_envs": var_train_envs,
        "count_rule": "objectness",
        "staged_count": var_args.staged_count,
        "eval_threshold": var_args.eval_threshold,
        "band": var_args.band,
        "users": var_args.users,
        "backbone": var_checkpoint.get("backbone"),
        "count_threshold": float(var_count_threshold),
        "calibrated_empty_threshold": (float(var_empty_threshold)
                                       if var_empty_threshold is not None
                                       and np.isfinite(var_empty_threshold) else None),
        "valid_frames": int(len(var_count_valid)),
        "valid_empty_frames": int(np.sum(var_count_valid == 0)),
        "frames": int(len(var_true)),
        "scores": {"peak": count_scores(var_true, var_counts)},
        "constant": constant_counts(var_true),
    }
    var_meta_path = os.path.splitext(var_npz_path)[0] + ".json"
    with open(var_meta_path, "w") as var_file:
        json.dump(var_meta, var_file, indent=1)
    print(f"\nframes {len(var_true)} | objectness threshold {var_count_threshold:.4f} | "
          f"empty gate {var_meta['calibrated_empty_threshold']}")
    var_score = var_meta["scores"]["peak"]
    print(f"  count     exact {var_score['exact']:.4f}  balanced {var_score['balanced']:.4f}  "
          f"MAE {var_score['mae']:.4f}")
    print(f"  constant  exact {var_meta['constant']['best_exact']:.4f} (k="
          f"{var_meta['constant']['best_exact_k']})  MAE {var_meta['constant']['best_mae']:.4f} "
          f"(k={var_meta['constant']['best_mae_k']})")
    print(f"\nWrote {var_npz_path}\nWrote {var_meta_path}")


def run_dump(var_args):
    """
    [description]
    : score one checkpoint on one room and write every frame's predicted count. A density map writes
      peak/mass/template columns; the coordinate head writes its single objectness count. The decision
      rule is rebuilt exactly as the run built it: the same 10% validation split per training room
      (RandomState(39)), the same calibration functions, the same pinned knobs.
    """
    import torch
    from src.models.checkpoints import checkpoint_model_name, load_cross_domain_model
    from src.utils_density import (build_kernels, density_map_maxima, layout_free_calibration,
                                        layout_free_counts, predict_counts_staged,
                                        resolve_count_decision, sample_location_occupancy)
    from src.utils import select_device
    from reeval_density_checkpoint import build_validation_split
    from visualize_density_checkpoint import load_model, load_room, predict_density

    pin_preset(var_args)
    var_device = select_device()
    var_train_envs = [var_env.strip() for var_env in var_args.train_envs.split(",") if var_env.strip()]
    if var_args.env in var_train_envs:
        ## a dump of a training room measures in-sample fits, not transfer; refuse rather than mislead
        raise ValueError(f"--env {var_args.env!r} is also a training room {var_train_envs}; "
                         f"pass a held-out room so the dump measures transfer")
    print(f"Checkpoint: {var_args.checkpoint}")
    print(f"Room: {var_args.env} | train: {var_train_envs} | count_rule={var_args.count_rule} "
          f"staged_count={var_args.staged_count} eval_threshold={var_args.eval_threshold} "
          f"empty_threshold={var_args.empty_threshold}")

    var_model, var_checkpoint = load_cross_domain_model(var_args.checkpoint, var_device)
    var_model_name = checkpoint_model_name(var_checkpoint)
    if var_model_name == "density_map_coords":
        if var_args.backbone or var_args.encoder_norm:
            print("  (backbone/encoder-norm override ignored: the coords checkpoint fixes its ctor)")
        _dump_coords(var_args, var_model, var_checkpoint, var_train_envs, var_device)
        return
    if var_args.backbone or var_args.encoder_norm:
        var_model, var_checkpoint = load_model(var_args.checkpoint, var_device,
                                               var_backbone=var_args.backbone,
                                               var_encoder_norm=var_args.encoder_norm)
    var_grid_size = var_checkpoint["grid_size"]
    var_sigma = var_checkpoint["sigma"]

    ## the calibration split, exactly as the runner built it
    var_valid_density, var_valid_occ, var_valid_count, var_valid_max = build_validation_split(
        var_model, var_train_envs, var_grid_size, var_sigma, var_device, var_args.users)
    var_empty_threshold, var_occ_threshold = resolve_count_decision(
        var_valid_occ, var_valid_count, var_valid_max)
    var_peak_threshold, var_mass = layout_free_calibration(var_valid_density, var_valid_count)
    print(f"Calibrated: Thr {var_occ_threshold:.4f} - EmptyThr "
          f"{'nan' if var_empty_threshold is None else format(var_empty_threshold, '.4f')} - "
          f"peakThr {var_peak_threshold:.4f} - mass/person {var_mass:.3f}")

    ## inference on the held-out room, each frame scored with that room's own kernels
    var_kernels = torch.from_numpy(build_kernels(preset["layouts"][var_args.env],
                                                 var_grid_size, var_sigma)[0])
    var_x, var_y = load_room(var_args.env, var_args.users)
    var_density = predict_density(var_model, var_x, var_device).numpy()
    var_occupancy = sample_location_occupancy(torch.from_numpy(var_density), var_kernels).numpy()
    var_map_max = density_map_maxima(var_density)

    var_peak_counts, var_mass_counts, _ = layout_free_counts(
        var_density, var_peak_threshold, var_mass, var_empty_threshold)
    var_template_counts = predict_counts_staged(
        var_occupancy, var_map_max, var_occ_threshold, var_empty_threshold)
    var_true = np.asarray(var_y).sum(axis=1).round().astype(int)

    os.makedirs(os.path.dirname(os.path.abspath(var_args.out)), exist_ok=True)
    if var_args.out.endswith(".npz"):
        var_npz_path = var_args.out
    else:
        var_npz_path = var_args.out + ".npz"
    np.savez_compressed(
        var_npz_path,
        true=var_true,
        peak=var_peak_counts.astype(int),
        mass=var_mass_counts.astype(int),
        template=var_template_counts.astype(int),
        occupancy=var_occupancy.astype(np.float32),
        map_max=var_map_max.astype(np.float32),
        gated=(var_map_max < (np.inf if var_empty_threshold is None else var_empty_threshold)).astype(np.int8),
    )

    var_meta = {
        "checkpoint": var_args.checkpoint,
        "env": var_args.env,
        "train_envs": var_train_envs,
        "count_rule": var_args.count_rule,
        "staged_count": var_args.staged_count,
        "eval_threshold": var_args.eval_threshold,
        "empty_threshold": var_args.empty_threshold,
        "band": var_args.band,
        "users": var_args.users,
        "encoder_norm": var_args.encoder_norm,
        "backbone": var_checkpoint.get("backbone"),
        "grid_size": var_grid_size,
        "sigma": var_sigma,
        "peak_threshold": float(var_peak_threshold),
        "per_person_mass": float(var_mass),
        "occ_threshold": float(var_occ_threshold),
        "calibrated_empty_threshold": (float(var_empty_threshold)
                                       if var_empty_threshold is not None
                                       and np.isfinite(var_empty_threshold) else None),
        "valid_frames": int(len(var_valid_count)),
        "valid_empty_frames": int(np.sum(np.asarray(var_valid_count) == 0)),
        "frames": int(len(var_true)),
        "frames_gated": int(np.sum(var_map_max < (np.inf if var_empty_threshold is None
                                                  else var_empty_threshold))),
        "scores": {var_rule: count_scores(var_true, {
            "peak": var_peak_counts, "mass": var_mass_counts, "template": var_template_counts,
        }[var_rule]) for var_rule in COUNT_RULES},
        "constant": constant_counts(var_true),
    }
    var_meta_path = os.path.splitext(var_npz_path)[0] + ".json"
    with open(var_meta_path, "w") as var_file:
        json.dump(var_meta, var_file, indent=1)

    print(f"\nframes {len(var_true)} (gated {var_meta['frames_gated']}) | "
          f"valid {var_meta['valid_frames']} frames, {var_meta['valid_empty_frames']} empty")
    for var_rule in COUNT_RULES:
        var_score = var_meta["scores"][var_rule]
        print(f"  {var_rule:9s} exact {var_score['exact']:.4f}  balanced {var_score['balanced']:.4f}  "
              f"MAE {var_score['mae']:.4f}")
    print(f"  constant  exact {var_meta['constant']['best_exact']:.4f} (k={var_meta['constant']['best_exact_k']})  "
          f"MAE {var_meta['constant']['best_mae']:.4f} (k={var_meta['constant']['best_mae_k']})")
    print(f"\nWrote {var_npz_path}\nWrote {var_meta_path}")


#
## -------------------------------------------------------------------------------------------- ##
## ----------------------------------------- compare ---------------------------------------- ##
## -------------------------------------------------------------------------------------------- ##
#
##
def mcnemar_exact(var_hit_a, var_hit_b):
    """
    [description]
    : exact McNemar test on two paired correctness vectors (the exact-count hit/miss of the same
      frames under two rules). Only the discordant frames carry information, so the test is an exact
      binomial on (b, b + c) at p = 0.5.
    : return: dict with the discordant counts and the two-sided p-value.
    """
    from scipy.stats import binomtest
    var_a = np.asarray(var_hit_a, dtype=bool)
    var_b = np.asarray(var_hit_b, dtype=bool)
    var_b_only = int(np.sum(~var_a & var_b))     ## b: rule B right, rule A wrong
    var_a_only = int(np.sum(var_a & ~var_b))     ## c: rule A right, rule B wrong
    var_discordant = var_a_only + var_b_only
    var_p = float(binomtest(var_b_only, var_discordant, 0.5).pvalue) if var_discordant else 1.0
    return {"b_b_only": var_b_only, "c_a_only": var_a_only,
            "discordant": var_discordant, "p_value": var_p}


def paired_bootstrap_mae(var_true, var_pred_a, var_pred_b, var_num_boot=2000, var_seed=103):
    """
    [description]
    : paired bootstrap over frames for the difference in count MAE, (A - B), so a negative value means
      A has the lower error. The same frame indices are resampled for both rules, which is what makes
      the interval a paired one.
    : return: dict with the point difference and the 95% percentile interval.
    """
    var_true = np.asarray(var_true).astype(int)
    var_err_a = np.abs(var_true - np.asarray(var_pred_a).astype(int))
    var_err_b = np.abs(var_true - np.asarray(var_pred_b).astype(int))
    var_rng = np.random.RandomState(var_seed)
    var_num = len(var_true)
    var_deltas = np.empty(var_num_boot, dtype=np.float64)
    for var_idx in range(var_num_boot):
        var_pick = var_rng.randint(0, var_num, var_num)
        var_deltas[var_idx] = var_err_a[var_pick].mean() - var_err_b[var_pick].mean()
    return {"delta_mae": float(var_err_a.mean() - var_err_b.mean()),
            "ci_low": float(np.percentile(var_deltas, 2.5)),
            "ci_high": float(np.percentile(var_deltas, 97.5)),
            "boot": var_num_boot}


def compare_one(var_npz_path, var_num_boot):
    """
    [description]
    : every rule's scores on one dump plus the paired tests that only a per-frame comparison supports.
      peak vs mass is the question under test; template is carried for reference.
    """
    with np.load(var_npz_path) as var_data:
        var_true = var_data["true"]
        var_pred = {var_rule: var_data[var_rule] for var_rule in COUNT_RULES if var_rule in var_data}
    var_scores = {var_rule: count_scores(var_true, var_pred[var_rule]) for var_rule in var_pred}
    var_tests = {}
    for var_a, var_b in (("peak", "mass"), ("peak", "template"), ("mass", "template")):
        if var_a not in var_pred or var_b not in var_pred:
            continue
        var_tests[f"{var_a}_vs_{var_b}"] = {
            "exact": mcnemar_exact(var_true == var_pred[var_a], var_true == var_pred[var_b]),
            "mae": paired_bootstrap_mae(var_true, var_pred[var_a], var_pred[var_b], var_num_boot),
        }
    return {"npz": var_npz_path, "frames": int(len(var_true)),
            "scores": var_scores, "tests": var_tests, "constant": constant_counts(var_true)}


def run_compare(var_args):
    """
    [description]
    : compare the dumps given on the command line, per file and pooled over files (pooling the frame
      vectors, not the per-file means, keeps the pairing across rooms).
    """
    var_present = [var_npz for var_npz in var_args.npz if os.path.exists(var_npz)]
    for var_npz in var_args.npz:
        if var_npz not in var_present:
            print(f"skip {var_npz}: not written yet")
    if not var_present:
        raise SystemExit("no dump to compare; run the q6_dump cells first")
    var_results = [compare_one(var_npz, var_args.boot) for var_npz in var_present]
    var_pooled = None
    if len(var_results) > 1:
        var_true_all, var_pred_all = [], {var_rule: [] for var_rule in COUNT_RULES}
        for var_npz in var_present:
            with np.load(var_npz) as var_data:
                var_true_all.append(var_data["true"])
                for var_rule in COUNT_RULES:
                    if var_rule in var_data:
                        var_pred_all[var_rule].append(var_data[var_rule])
        var_true_all = np.concatenate(var_true_all)
        var_pred_all = {var_rule: (np.concatenate(var_chunks) if var_chunks else None)
                        for var_rule, var_chunks in var_pred_all.items()}
        var_scores = {var_rule: count_scores(var_true_all, var_pred_all[var_rule])
                      for var_rule in COUNT_RULES if var_pred_all[var_rule] is not None}
        var_tests = {}
        for var_a, var_b in (("peak", "mass"), ("peak", "template"), ("mass", "template")):
            if var_pred_all[var_a] is None or var_pred_all[var_b] is None:
                continue
            var_tests[f"{var_a}_vs_{var_b}"] = {
                "exact": mcnemar_exact(var_true_all == var_pred_all[var_a],
                                       var_true_all == var_pred_all[var_b]),
                "mae": paired_bootstrap_mae(var_true_all, var_pred_all[var_a],
                                            var_pred_all[var_b], var_args.boot),
            }
        var_pooled = {"frames": int(len(var_true_all)), "scores": var_scores, "tests": var_tests,
                      "constant": constant_counts(var_true_all)}

    var_out = {"per_file": var_results, "pooled": var_pooled, "boot": var_args.boot}
    var_json = var_args.out if var_args.out.endswith(".json") else var_args.out + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(var_json)), exist_ok=True)
    with open(var_json, "w") as var_file:
        json.dump(var_out, var_file, indent=1)

    for var_entry in var_results:
        var_label = os.path.basename(var_entry["npz"])
        print(f"\n{var_label}  ({var_entry['frames']} frames)")
        print(f"  {'rule':9s} {'exact':>7s} {'balanced':>9s} {'MAE':>7s}")
        for var_rule, var_score in var_entry["scores"].items():
            print(f"  {var_rule:9s} {var_score['exact']:7.4f} {var_score['balanced']:9.4f} "
                  f"{var_score['mae']:7.4f}")
        var_const = var_entry["constant"]
        print(f"  {'constant':9s} {var_const['best_exact']:7.4f} "
              f"{'':9s} {var_const['best_mae']:7.4f}   "
              f"(best k: exact {var_const['best_exact_k']}, MAE {var_const['best_mae_k']})")
        for var_name, var_test in var_entry["tests"].items():
            print(f"  {var_name}: exact p={var_test['exact']['p_value']:.4g} "
                  f"(discordant {var_test['exact']['discordant']}) | "
                  f"dMAE {var_test['mae']['delta_mae']:+.4f} "
                  f"[{var_test['mae']['ci_low']:+.4f}, {var_test['mae']['ci_high']:+.4f}]")
    if var_pooled:
        print(f"\nPOOLED  ({var_pooled['frames']} frames)")
        for var_rule, var_score in var_pooled["scores"].items():
            print(f"  {var_rule:9s} exact {var_score['exact']:.4f}  balanced {var_score['balanced']:.4f}  "
                  f"MAE {var_score['mae']:.4f}")
        print(f"  constant  exact {var_pooled['constant']['best_exact']:.4f}  "
              f"MAE {var_pooled['constant']['best_mae']:.4f}")
        for var_name, var_test in var_pooled["tests"].items():
            print(f"  {var_name}: exact p={var_test['exact']['p_value']:.4g} | "
                  f"dMAE {var_test['mae']['delta_mae']:+.4f} "
                  f"[{var_test['mae']['ci_low']:+.4f}, {var_test['mae']['ci_high']:+.4f}]")
    print(f"\nWrote {var_json}")


#
## -------------------------------------------------------------------------------------------- ##
## ---------------------------------------- baseline ---------------------------------------- ##
## -------------------------------------------------------------------------------------------- ##
#
##
def run_baseline(var_args):
    """
    [description]
    : the constant-count predictor per room, straight from the annotation. No model, no checkpoint:
      this is the reference line a reported count metric has to beat, printed next to nothing.
    """
    from src.data.load_data import load_data_y

    pin_preset(var_args)
    var_rooms = ([var_room.strip() for var_room in var_args.rooms.split(",")]
                 if var_args.rooms else list(preset["data"]["environment"]))
    var_out = {"band": var_args.band, "users": var_args.users, "per_room": {}}
    var_pooled = []
    for var_room in var_rooms:
        var_frame = load_data_y(preset["path"]["data_y"], var_environment=[var_room],
                                var_wifi_band=[var_args.band],
                                var_num_users=[var_user.strip()
                                               for var_user in var_args.users.split(",")])
        var_counts = var_frame["number_of_users"].to_numpy().astype(int)
        var_pooled.append(var_counts)
        var_out["per_room"][var_room] = constant_counts(var_counts)
        print(f"{var_room:13s} n={len(var_counts):5d}  "
              f"best k by exact {var_out['per_room'][var_room]['best_exact_k']} "
              f"({var_out['per_room'][var_room]['best_exact']:.4f})  "
              f"best k by MAE {var_out['per_room'][var_room]['best_mae_k']} "
              f"({var_out['per_room'][var_room]['best_mae']:.4f})")
    if len(var_rooms) > 1:
        var_out["pooled"] = constant_counts(np.concatenate(var_pooled))
        print(f"{'POOLED':13s} n={len(np.concatenate(var_pooled)):5d}  "
              f"best k by exact {var_out['pooled']['best_exact_k']} "
              f"({var_out['pooled']['best_exact']:.4f})  "
              f"best k by MAE {var_out['pooled']['best_mae_k']} "
              f"({var_out['pooled']['best_mae']:.4f})")
    var_json = var_args.out if var_args.out.endswith(".json") else var_args.out + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(var_json)), exist_ok=True)
    with open(var_json, "w") as var_file:
        json.dump(var_out, var_file, indent=1)
    print(f"\nWrote {var_json}")


#
## -------------------------------------------------------------------------------------------- ##
## ------------------------------------------ CLI ------------------------------------------- ##
## -------------------------------------------------------------------------------------------- ##
#
##
def add_shared(var_parser):
    """
    [description]
    : the flags every subcommand shares: the data selection and the count-decision knobs. They are
      declared here, once, so a dump can never be launched with a different band or a different rule
      than the run it is scoring.
    """
    var_parser.add_argument("--band", default="2.4", help="WiFi band of the annotation rows (default 2.4, "
                                                         "the preset's value; 5 is the other band)")
    var_parser.add_argument("--users", default="0,1,2,3,4,5", help="comma-separated user ids")
    var_parser.add_argument("--count-rule", default="layout_free", choices=("layout_free", "template"),
                            help="the reported count rule the run used (default layout_free)")
    var_parser.add_argument("--staged-count", default="false", type=parse_bool,
                            help="preset density.staged_count: true keeps the empty gate, false disables it "
                                 "(default false, the preset's value)")
    var_parser.add_argument("--eval-threshold", default="0.5", type=parse_optional_float,
                            help="stage-2 occupancy threshold; 'none' calibrates it (default 0.5, the "
                                 "value the comparison cells pin)")
    var_parser.add_argument("--empty-threshold", default="none", type=parse_optional_float,
                            help="stage-1 empty gate; 'none' calibrates it (default none)")
    var_parser.add_argument("--encoder-norm", default="batch", choices=("batch", "group", "layer"),
                            help="encoder channel norm the checkpoint was trained with (default batch)")
    return var_parser


def parse_args():
    """
    [description]
    : subcommand CLI: dump / compare / baseline.
    """
    var_parser = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    var_sub = var_parser.add_subparsers(dest="command", required=True)

    var_dump = add_shared(var_sub.add_parser("dump", help="dump per-frame counts of one checkpoint"))
    var_dump.add_argument("--checkpoint", required=True, type=str)
    var_dump.add_argument("--env", required=True, type=str, help="held-out room to score")
    var_dump.add_argument("--train_envs", required=True, type=str,
                          help="comma-separated training rooms, used to rebuild the calibration split")
    var_dump.add_argument("--backbone", default=None, type=str,
                          help="override nn.backbone (default: the value recorded in the checkpoint)")
    var_dump.add_argument("--out", required=True, type=str)

    var_compare = var_sub.add_parser("compare", help="paired peak-vs-mass comparison over dumps")
    var_compare.add_argument("--npz", nargs="+", required=True, type=str)
    var_compare.add_argument("--boot", default=2000, type=int, help="bootstrap replicates")
    var_compare.add_argument("--out", required=True, type=str)

    var_base = add_shared(var_sub.add_parser("baseline", help="constant-count predictor per room"))
    var_base.add_argument("--rooms", default=None, type=str,
                          help="comma-separated rooms (default: preset data.environment)")
    var_base.add_argument("--out", required=True, type=str)
    return var_parser.parse_args()


def main():
    """
    [description]
    : dispatch the subcommands.
    """
    var_args = parse_args()
    if var_args.command == "dump":
        run_dump(var_args)
    elif var_args.command == "compare":
        run_compare(var_args)
    else:
        run_baseline(var_args)


if __name__ == "__main__":
    main()
