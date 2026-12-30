#!/usr/bin/env python3
"""
[file]          search_cross_domain.py
[description]   Run the nested WiMANS leave-one-room-out hyperparameter search for several model
                variants and rank them by their untouched outer-fold cross-domain scores.

                WHY THIS EXISTS. search.py tunes ONE variant and writes
                output/hyperparameter_search/<variant>/search.json. It has no entrypoint that runs a
                set of variants and no collector that answers "which model transfers best?". This
                script is that entrypoint:

                  --run       run the selected variants through search.run_search (sequential: one
                              subprocess per config, so it is safe to run in tmux / one SLURM job)
                  --collect   read every finished search.json and write the ranking
                  --list      show the variants, their selection metric, and whether their search is
                              complete, so a long run can be inspected without retraining

                The ranking uses the OUTER-FOLD scores, not the inner selection scores: each variant
                selects its config on the real inner rooms and is then evaluated once on the
                untouched outer target. That outer score is the unbiased cross-domain number.

                --test-profile selects the outer target:
                    real      held-out real WiMANS room
                    synth     that room's synthetic counterpart, same layout, simulated source
                    anywhere  the synthetic anywhere room; localizer, coords, density and DEM variants
                    all       run/collect all three, so the real-vs-synth difference is visible

                Metrics are not mixed. Localizer and density/coords variants report position error in
                meters; AMAR_WO_RVQ reports set total error. The report groups them by metric family
                and names the best model inside each group, because a lower total_error is not a
                lower position error.

                Usage:
                    python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --list
                    python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --run \
                        --variants density,density_resnet1d,coords,coords_resnet1d,that,resnet1d
                    python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --run \
                        --no-collect --variants density
                    python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --run \
                        --test-profile synth --variants density,resnet1d
                    python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --collect
                    python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --collect \
                        --test-profile all

                A completed variant is skipped on the next --run unless --force is given. An
                interrupted search.json is treated as incomplete and is restarted from scratch,
                because search.run_search rewrites the report as it goes.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search import (
    ROOMS,
    TEST_PROFILES,
    VARIANTS,
    configurations,
    run_search,
    search_output_dir,
    supports_anywhere,
)

# search.run_search writes and reads paths relative to the repository root, and launches
# scripts/run_cross_domain.py by that relative path.
REPO_ROOT = Path(__file__).resolve().parents[3]
os.chdir(REPO_ROOT)

OUTPUT_ROOT = Path("output", "hyperparameter_search")
PROFILES = tuple(TEST_PROFILES)

# A metric's family decides what may be compared. The search currently selects only error metrics
# (lower is better), so every family uses ascending order; the split exists to stop AMAR's set
# total error from being printed next to a position error in metres as if they were one scale.
METRIC_FAMILY = {
    "avg_mean_error_m": "position_m",
    "avg_position_error_m": "position_m",
    "avg_position_ospa_m": "position_m",
    "avg_total_error": "set_total_error",
    "avg_mae": "count",
}
CONST_KEYS = {
    "avg_mean_error_m": ("avg_const_mean_error_m", "const_mean_error_m"),
    "avg_position_error_m": ("avg_const_position_error_m", "const_position_error_m"),
    "avg_position_ospa_m": ("avg_const_position_ospa_m", "const_position_ospa_m"),
}


def _read_json(var_path):
    try:
        with open(var_path, encoding="utf-8") as var_file:
            return json.load(var_file)
    except (OSError, json.JSONDecodeError):
        return None


def _report_path(var_variant, var_test_profile="real"):
    return search_output_dir(var_variant, var_test_profile) / "search.json"


def _is_complete(var_report):
    """
    [description]
    : a search is complete only when every outer room has its selected config and untouched final
      score AND the global overall_selection record exists. A partially written search.json is what an
      interrupted run leaves behind, and must not be ranked.
    """
    if not isinstance(var_report, dict) or not var_report.get("overall_selection"):
        return False
    var_folds = var_report.get("outer_folds") or {}
    return all(
        var_room in var_folds
        and var_folds[var_room].get("selected_config") is not None
        and var_folds[var_room].get("final_outer_score") is not None
        for var_room in ROOMS)


def _status(var_variant, var_test_profile="real"):
    var_report = _read_json(_report_path(var_variant, var_test_profile))
    if var_report is None:
        return "missing"
    return "complete" if _is_complete(var_report) else "incomplete"


def _selected_variants(var_args):
    var_names = [var_name.strip() for var_name in (var_args.variants or "").split(",")
                 if var_name.strip()]
    if not var_names:
        var_names = list(VARIANTS)
    var_unknown = sorted(set(var_names) - set(VARIANTS))
    if var_unknown:
        raise SystemExit(f"unknown variant(s) {var_unknown}; choose from {tuple(VARIANTS)}")
    var_excluded = {var_name.strip() for var_name in (var_args.exclude or "").split(",")
                    if var_name.strip()}
    var_unknown = sorted(var_excluded - set(VARIANTS))
    if var_unknown:
        raise SystemExit(f"unknown --exclude variant(s) {var_unknown}")
    return [var_name for var_name in var_names if var_name not in var_excluded]


def _pooled(var_values):
    var_n = len(var_values)
    var_mean = sum(var_values) / var_n
    if var_n > 1:
        var_var = sum((var_value - var_mean) ** 2 for var_value in var_values) / (var_n - 1)
        return var_mean, (var_var / var_n) ** 0.5
    return var_mean, 0.0


def _metric_from_result(var_result, var_room, var_metric):
    """
    [description]
    : the same key lookup search._metric uses, kept here so the collector can read a final result the
      search already wrote without importing the private helper.
    """
    var_env = (var_result.get("per_env") or {}).get(var_room) or {}
    var_value = var_env.get(var_metric)
    if var_value is None and var_metric.startswith("avg_"):
        var_value = var_env.get(var_metric[4:])
    try:
        return float(var_value)
    except (TypeError, ValueError):
        return None


def _constant_from_result(var_result, var_room, var_metric):
    """
    [description]
    : the constant-position baseline the runner reports next to its own metric, or None for a metric
      family that has no such baseline (AMAR_WO_RVQ).
    """
    var_env = (var_result.get("per_env") or {}).get(var_room) or {}
    for var_key in CONST_KEYS.get(var_metric, ()):
        if var_env.get(var_key) is not None:
            try:
                return float(var_env[var_key])
            except (TypeError, ValueError):
                return None
    return None


def _row(var_variant, var_spec, var_report, var_test_profile):
    var_metric = var_report.get("selection_metric") or var_spec["metric"]
    var_folds = {}
    for var_room in ROOMS:
        var_fold = (var_report.get("outer_folds") or {}).get(var_room) or {}
        var_score = var_fold.get("final_outer_score")
        if var_score is None:
            continue
        var_test_room = var_fold.get("final_test_room") or var_room
        var_final_path = var_fold.get("final_result_path")
        var_final = _read_json(var_final_path) if var_final_path else None
        var_const = (_constant_from_result(var_final, var_test_room, var_metric)
                     if var_final else None)
        var_count = {}
        if (var_spec["model"] in ("density_map", "density_map_dem", "resnet_count",
                                  "AMAR_WO_RVQ")
                and var_final):
            var_count = {
                "count_mae": _metric_from_result(var_final, var_test_room, "avg_mae"),
                "count_accuracy": _metric_from_result(var_final, var_test_room, "avg_accuracy"),
            }
        var_folds[var_room] = {
            "score": float(var_score),
            "const": var_const,
            "test_room": var_test_room,
            "selected_config": var_fold.get("selected_config"),
            "result_path": var_final_path,
            **var_count,
        }
    if not var_folds:
        return None
    var_scores = [var_fold["score"] for var_fold in var_folds.values()]
    var_mean, var_se = _pooled(var_scores)
    var_consts = [var_fold["const"] for var_fold in var_folds.values()
                  if var_fold["const"] is not None]
    var_const_mean = _pooled(var_consts)[0] if var_consts else None
    var_count_maes = [var_fold["count_mae"] for var_fold in var_folds.values()
                      if var_fold.get("count_mae") is not None]
    var_count_accs = [var_fold["count_accuracy"] for var_fold in var_folds.values()
                      if var_fold.get("count_accuracy") is not None]
    return {
        "variant": var_variant,
        "test_profile": var_test_profile,
        "test_dataset": var_report.get("test_dataset"),
        "model": var_spec["model"],
        "task": var_spec["task"],
        "metric": var_metric,
        "metric_family": METRIC_FAMILY.get(var_metric, var_metric),
        "user_family": var_spec.get("user_family", "unknown"),
        "hp_prefix": var_spec["prefix"],
        "n": len(var_folds),
        "mean": var_mean,
        "se": var_se,
        "constant": var_const_mean,
        "gain_vs_constant": (var_const_mean - var_mean
                             if var_const_mean is not None else None),
        "count_mae": _pooled(var_count_maes)[0] if var_count_maes else None,
        "count_accuracy": _pooled(var_count_accs)[0] if var_count_accs else None,
        "overall_selection": var_report.get("overall_selection", {}).get("config"),
        "overall_selection_score": var_report.get("overall_selection", {}).get(
            "mean_inner_room_score"),
        "folds": var_folds,
    }


def rows(var_names, profiles=("real",)):
    var_rows = []
    for var_test_profile in profiles:
        for var_name in var_names:
            var_report = _read_json(_report_path(var_name, var_test_profile))
            if not _is_complete(var_report):
                continue
            var_row = _row(var_name, VARIANTS[var_name], var_report, var_test_profile)
            if var_row is not None:
                var_rows.append(var_row)
    return var_rows


def _best(var_rows):
    var_best = {}
    for var_row in var_rows:
        var_key = (var_row["test_profile"], var_row["metric_family"],
                   var_row["user_family"])
        if var_key not in var_best or var_row["mean"] < var_best[var_key]["mean"]:
            var_best[var_key] = var_row
    return var_best


def _best_count(var_rows):
    """Best count model per test profile; only count-capable variants report count metrics."""
    var_best = {}
    for var_row in var_rows:
        if var_row.get("count_mae") is None:
            continue
        var_profile = var_row["test_profile"]
        if var_profile not in var_best or var_row["count_mae"] < var_best[var_profile]["count_mae"]:
            var_best[var_profile] = var_row
    return var_best


def _format_config(var_row):
    var_config = var_row.get("overall_selection") or {}
    var_text = (f"lr={var_config.get('lr')} weight_decay={var_config.get('weight_decay')} "
                f"batch_size={var_config.get('batch_size')}")
    if "sigma" in var_config:
        var_text += f" sigma={var_config['sigma']}"
    if "grid_size" in var_config:
        var_text += f" grid_size={var_config['grid_size']}"
    return var_text


def print_ranking(var_rows, var_names, profiles):
    print("=" * 118)
    print("CROSS-DOMAIN HYPERPARAMETER SEARCH - nested WiMANS leave-one-room-out")
    print("=" * 118)
    print("Selection is always on the real inner rooms. Each row is the mean of the untouched")
    print("outer-fold scores under the listed test profile. Lower is better for every search")
    print("metric; metric families and test profiles are not mixed.")
    print()
    print(f"{'profile':10s} {'users':8s} {'variant':20s} {'metric':20s} {'n':>2s} "
          f"{'mean':>9s} {'se':>8s} {'const':>9s} {'gain':>9s} {'cntMAE':>7s} "
          f"{'cntAcc':>7s}  config")
    print("-" * 142)
    for var_row in sorted(var_rows, key=lambda var_row: (var_row["test_profile"],
                                                         var_row["metric_family"],
                                                         var_row["user_family"],
                                                         var_row["mean"])):
        var_const = f"{var_row['constant']:9.4f}" if var_row["constant"] is not None else f"{'-':>9s}"
        var_gain = (f"{var_row['gain_vs_constant']:+9.4f}"
                    if var_row["gain_vs_constant"] is not None else f"{'-':>9s}")
        var_count_mae = (f"{var_row['count_mae']:7.4f}"
                         if var_row.get("count_mae") is not None else f"{'-':>7s}")
        var_count_acc = (f"{var_row['count_accuracy']:7.4f}"
                         if var_row.get("count_accuracy") is not None else f"{'-':>7s}")
        print(f"{var_row['test_profile']:10s} {var_row['user_family']:8s} "
              f"{var_row['variant']:20s} "
              f"{var_row['metric']:20s} {var_row['n']:2d} {var_row['mean']:9.4f} "
              f"{var_row['se']:8.4f} {var_const} {var_gain} {var_count_mae} {var_count_acc}  "
              f"{_format_config(var_row)}")
    print()
    var_best = _best(var_rows)
    if var_best:
        print("BEST WITHIN EACH TEST PROFILE, METRIC FAMILY AND USER FAMILY")
        print("-" * 118)
        for var_key in sorted(var_best):
            var_row = var_best[var_key]
            print(f"{var_row['test_profile']:10s} {var_row['metric_family']:16s} "
                  f"{var_row['user_family']:8s} "
                  f"{var_row['variant']:20s} {var_row['metric']:20s} "
                  f"{var_row['mean']:.4f} +/- {var_row['se']:.4f}")
            var_config = var_row.get("overall_selection") or {}
            if var_config:
                var_apply = (f"apply: --hp {var_row['hp_prefix']}.lr={var_config.get('lr')} "
                             f"--hp {var_row['hp_prefix']}.weight_decay="
                             f"{var_config.get('weight_decay')} "
                             f"--hp {var_row['hp_prefix']}.batch_size="
                             f"{var_config.get('batch_size')}")
                if "sigma" in var_config:
                    var_apply += f" --hp density.sigma={var_config['sigma']}"
                if "grid_size" in var_config:
                    var_apply += f" --hp density.grid_size={var_config['grid_size']}"
                print(f"{'':10s} {'':16s} {'':8s} {var_apply}")
        print()
        for var_profile in profiles:
            var_families = {var_key[1] for var_key in var_best if var_key[0] == var_profile}
            if {"position_m", "set_total_error"} <= var_families:
                print(f"NOTE {var_profile}: position_m is metres; set_total_error counts set")
                print("mistakes. They are different scales, so there is no cross-family winner.")
            var_users = {var_key[2] for var_key in var_best
                         if var_key[0] == var_profile and var_key[1] == "position_m"}
            if {"single", "multi"} <= var_users:
                print(f"NOTE {var_profile}: single-user localizers and multi-user heads are "
                      "ranked separately; they do not use the same test frames.")
        print()
    var_best_count = _best_count(var_rows)
    if var_best_count:
        print("BEST COUNT WITHIN EACH TEST PROFILE (count-capable variants; lower count MAE)")
        print("-" * 118)
        for var_profile in sorted(var_best_count):
            var_row = var_best_count[var_profile]
            print(f"{var_profile:10s} {var_row['variant']:20s} countMAE "
                  f"{var_row['count_mae']:.4f}  countAcc {var_row['count_accuracy']:.4f}  "
                  f"rank metric {var_row['mean']:.4f} {var_row['metric']}")
        print()
    var_missing = [f"{var_profile}:{var_name}" for var_profile in profiles
                   for var_name in var_names if _status(var_name, var_profile) != "complete"]
    if var_missing:
        print(f"NOT RANKED (missing/incomplete): {', '.join(var_missing)}")
        print()


def write_outputs(var_rows, var_names, profiles, var_json, var_md):
    var_best = {f"{var_profile}:{var_family}:{var_users}": var_row["variant"]
                for (var_profile, var_family, var_users), var_row in _best(var_rows).items()}
    var_payload = {
        "protocol": "nested WiMANS leave-one-room-out; inner real-room selection, outer test profile",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "rooms": list(ROOMS),
        "test_profiles": list(profiles),
        "variants_requested": list(var_names),
        "variants_ranked": [f"{var_row['test_profile']}:{var_row['variant']}"
                            for var_row in var_rows],
        "best_by_profile_metric_family_and_user_family": var_best,
        "best_count_by_profile": {var_profile: var_row["variant"]
                                  for var_profile, var_row in _best_count(var_rows).items()},
        "rows": var_rows,
    }
    var_json.parent.mkdir(parents=True, exist_ok=True)
    with open(var_json, "w", encoding="utf-8") as var_file:
        json.dump(var_payload, var_file, indent=2)

    var_lines = [
        "# Cross-domain hyperparameter search",
        "",
        "Selection is on the real inner rooms. Each variant is scored once on the untouched outer ",
        "target under the listed test profile. Lower is better.",
        "",
        "| profile | users | variant | metric | n | mean | se | constant | gain | count MAE | count Acc | selected config |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for var_row in sorted(var_rows, key=lambda var_row: (var_row["test_profile"],
                                                         var_row["metric_family"],
                                                         var_row["user_family"],
                                                         var_row["mean"])):
        var_const = (f"{var_row['constant']:.4f}"
                     if var_row["constant"] is not None else "-")
        var_gain = (f"{var_row['gain_vs_constant']:+.4f}"
                    if var_row["gain_vs_constant"] is not None else "-")
        var_count_mae = (f"{var_row['count_mae']:.4f}"
                         if var_row.get("count_mae") is not None else "-")
        var_count_acc = (f"{var_row['count_accuracy']:.4f}"
                         if var_row.get("count_accuracy") is not None else "-")
        var_lines.append(
            f"| {var_row['test_profile']} | {var_row['user_family']} | "
            f"{var_row['variant']} | {var_row['metric']} | "
            f"{var_row['n']} | {var_row['mean']:.4f} | {var_row['se']:.4f} | {var_const} | "
            f"{var_gain} | {var_count_mae} | {var_count_acc} | {_format_config(var_row)} |")
    var_best = _best(var_rows)
    if var_best:
        var_lines += ["", "# Best within each test profile, metric family and user family", ""]
        for var_key in sorted(var_best):
            var_row = var_best[var_key]
            var_lines.append(f"- **{var_row['test_profile']} / {var_row['metric_family']} / "
                             f"{var_row['user_family']}**: "
                             f"`{var_row['variant']}` ({var_row['metric']} "
                             f"{var_row['mean']:.4f} +/- {var_row['se']:.4f})")
        for var_profile in profiles:
            var_families = {var_key[1] for var_key in var_best if var_key[0] == var_profile}
            if {"position_m", "set_total_error"} <= var_families:
                var_lines += ["", f"`{var_profile}`: `position_m` is metres; `set_total_error` ",
                                  "counts set mistakes. They are different scales, so there is no ",
                                  "cross-family winner."]
            var_users = {var_key[2] for var_key in var_best
                         if var_key[0] == var_profile and var_key[1] == "position_m"}
            if {"single", "multi"} <= var_users:
                var_lines += ["", f"`{var_profile}`: single-user localizers and multi-user heads ",
                                  "are ranked separately; they do not use the same test frames."]
    var_best_count = _best_count(var_rows)
    if var_best_count:
        var_lines += ["", "# Best count within each test profile (count-capable variants)", ""]
        for var_profile in sorted(var_best_count):
            var_row = var_best_count[var_profile]
            var_lines.append(f"- **{var_profile}**: `{var_row['variant']}` "
                             f"(count MAE {var_row['count_mae']:.4f}, count Acc "
                             f"{var_row['count_accuracy']:.4f}; position "
                             f"{var_row['mean']:.4f} {var_row['metric']})")
    var_missing = [f"{var_profile}:{var_name}" for var_profile in profiles
                   for var_name in var_names if _status(var_name, var_profile) != "complete"]
    if var_missing:
        var_lines += ["", f"Not ranked (missing/incomplete): {', '.join(var_missing)}"]
    var_md.parent.mkdir(parents=True, exist_ok=True)
    with open(var_md, "w", encoding="utf-8") as var_file:
        var_file.write("\n".join(var_lines) + "\n")
    print(f"Wrote {var_json}")
    print(f"Wrote {var_md}")


def run_variants(var_names, var_args, profiles):
    var_failed = []
    for var_test_profile in profiles:
        for var_name in var_names:
            var_spec = VARIANTS[var_name]
            if TEST_PROFILES[var_test_profile]["anywhere_capable_only"] and not supports_anywhere(
                    var_name):
                print(f"Skipping {var_test_profile}:{var_name}: that profile supports localizer, "
                      f"coords, density and DEM variants only")
                continue
            if _status(var_name, var_test_profile) == "complete" and not var_args.force:
                print(f"Skipping {var_test_profile}:{var_name}: "
                      f"{_report_path(var_name, var_test_profile)} is complete "
                      f"(use --force to rerun)")
                continue
            print(f"\n=== Searching {var_test_profile}:{var_name}: model={var_spec['model']} "
                  f"task={var_spec['task']} metric={var_spec['metric']}")
            print(f"    {len(configurations(var_name))} configs x {len(ROOMS)} outer rooms x "
                  f"({len(ROOMS) - 1}) inner rooms + {len(ROOMS)} final runs; "
                  f"test profile {var_test_profile}")
            try:
                run_search(var_name, var_args.epochs, var_args.search_repeat,
                           var_args.final_repeat, var_test_profile)
            except Exception as var_exc:  # keep the remaining variants running, report at the end
                print(f"FAILED {var_test_profile}:{var_name}: {var_exc}", file=sys.stderr)
                var_failed.append(f"{var_test_profile}:{var_name}")
    return var_failed


def _default_ranking_paths(var_test_profile):
    var_stem = "cross_domain_ranking" + (
        "" if var_test_profile == "real" else f"_{var_test_profile}")
    return OUTPUT_ROOT / f"{var_stem}.json", OUTPUT_ROOT / f"{var_stem}.md"


def parse_args():
    var_parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[1] if __doc__ else None)
    var_action = var_parser.add_mutually_exclusive_group(required=True)
    var_action.add_argument("--list", action="store_true",
                            help="show variants, selection metrics, and search status")
    var_action.add_argument("--run", action="store_true",
                            help="run the selected variants, then collect")
    var_action.add_argument("--collect", action="store_true",
                            help="rank the completed searches without running anything")
    var_parser.add_argument("--variants", default="",
                            help=f"comma-separated subset of {tuple(VARIANTS)} (default: all)")
    var_parser.add_argument("--exclude", default="",
                            help="comma-separated variants to skip")
    var_parser.add_argument("--epochs", type=int, default=60,
                            help="epochs per config (default 60, matching search.py)")
    var_parser.add_argument("--search-repeat", type=int, default=1,
                            help="repeats per inner config (default 1)")
    var_parser.add_argument("--final-repeat", type=int, default=3,
                            help="repeats for the outer final run (default 3)")
    var_parser.add_argument("--force", action="store_true",
                            help="rerun a variant even when its search.json is complete")
    var_parser.add_argument("--test-profile", choices=PROFILES + ("all",), default="real",
                            help="outer target: real held-out room, its synth counterpart, the "
                                 "anywhere source (localizer, coords, density and DEM variants), or all three")
    var_parser.add_argument("--no-collect", action="store_true",
                            help="with --run, only run; do not write the ranking (use this when "
                                 "several array tasks run variants in parallel)")
    var_parser.add_argument("--json", default=None,
                            help="ranking JSON path (default: profile-specific under output/)")
    var_parser.add_argument("--md", default=None,
                            help="ranking Markdown path (default: profile-specific under output/)")
    return var_parser.parse_args()


def main():
    var_args = parse_args()
    var_names = _selected_variants(var_args)
    var_profiles = list(PROFILES) if var_args.test_profile == "all" else [var_args.test_profile]
    var_default_json, var_default_md = _default_ranking_paths(var_args.test_profile)
    var_json = Path(var_args.json) if var_args.json else var_default_json
    var_md = Path(var_args.md) if var_args.md else var_default_md
    if var_args.list:
        print(f"{'variant':20s} {'model':16s} {'metric':20s} {'configs':7s} "
              f"{'real':10s} {'synth':10s} {'anywhere':10s}")
        print("-" * 110)
        for var_name in var_names:
            var_spec = VARIANTS[var_name]
            var_anywhere = (_status(var_name, "anywhere")
                            if supports_anywhere(var_name) else "n/a")
            print(f"{var_name:20s} {var_spec['model']:16s} {var_spec['metric']:20s} "
                  f"{len(configurations(var_name)):7d} "
                  f"{_status(var_name, 'real'):10s} {_status(var_name, 'synth'):10s} "
                  f"{var_anywhere:10s}")
        print(f"\n{len(ROOMS)} outer folds; density heads search sigma and grid_size on top of the base grid")
        print("anywhere supports localizer, coords, density and DEM variants; n/a means unsupported")
        return
    if var_args.run:
        var_failed = run_variants(var_names, var_args, var_profiles)
        if not var_args.no_collect:
            var_rows = rows(var_names, var_profiles)
            print_ranking(var_rows, var_names, var_profiles)
            write_outputs(var_rows, var_names, var_profiles, var_json, var_md)
        if var_failed:
            raise SystemExit(f"failed variant(s): {', '.join(var_failed)}")
        return
    var_rows = rows(var_names, var_profiles)
    print_ranking(var_rows, var_names, var_profiles)
    write_outputs(var_rows, var_names, var_profiles, var_json, var_md)


if __name__ == "__main__":
    main()
