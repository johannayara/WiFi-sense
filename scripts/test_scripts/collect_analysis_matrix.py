"""
[file]          collect_analysis_matrix.py
[description]   Read every cell written by scripts/analysis_matrix.sh and print one comparable table
                per question, so the report can state which axis moved a number and which did not.

                Pure text/JSON reader: no torch, no dataset, no training. Each cell is a directory the
                matrix script created, and its evidence is whatever the runner wrote there:

                  loc_inroom  seed_<n>.log   the diagnostic's "valid: best X m" line per seed, plus
                                             the room's constant and nearest-centroid baselines
                  loc_fold    run.log        the localization report's per-room "Mean Distance Error"
                                             and "Constant-baseline"
                  cnt_single  single/*.json  avg_balanced_accuracy / avg_mae / per_class_accuracy
                  cnt_fold    cross_domain/*.json   the same keys, per held-out room

                The point of the collector is the pairing: every row is tagged with its family, room,
                preprocessing and (for the counting cells) the two counting knobs, so a difference
                between two rows is one axis. Nothing is aggregated across rooms unless the row says
                so, because a mean over rooms hides the effect this matrix exists to measure.

                A JSON record is preferred over the printed log when both exist: the log is the
                human view, the JSON carries the decision values (thresholds, per-class accuracy).

                Usage:
                    python scripts/test_scripts/collect_analysis_matrix.py
                    python scripts/test_scripts/collect_analysis_matrix.py --root output/matrix
                    python scripts/test_scripts/collect_analysis_matrix.py --section loc
                    python scripts/test_scripts/collect_analysis_matrix.py --csv /tmp/matrix.csv
"""

import argparse
import glob
import json
import math
import os
import re

#
# metric tokens as the runners print them
BEST_RE = re.compile(r"valid:\s*best\s*([0-9.]+)\s*m\s*@\s*step\s*(\d+)")
CONST_RE = re.compile(r"constant baseline\s*:\s*([0-9.]+)\s*m")
CENTROID_RE = re.compile(r"centroid baseline\s*:\s*([0-9.]+)\s*m")
CD_MDE_RE = re.compile(r"Mean Distance Error:\s*([0-9.]+)\s*±\s*([0-9.]+)")
CD_CONST_RE = re.compile(r"Constant-baseline:\s*([0-9.]+)")
CD_OCC_RE = re.compile(r"Occupancy Accuracy:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\(SE\)\s*\|\s*constant\s*([0-9.]+)")
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan|inf)"


def f(var_raw):
    """
    [description]
    : float or None for a non-finite/missing token.
    """
    try:
        var_value = float(var_raw)
    except (TypeError, ValueError):
        return None
    return var_value if math.isfinite(var_value) else None


def parse_args():
    var_args = argparse.ArgumentParser()
    var_args.add_argument("--root", default=os.path.join("output", "matrix"), type=str)
    var_args.add_argument("--section", default=None,
                          choices=("loc", "count", "all"), help="which table to print")
    var_args.add_argument("--csv", default=None, type=str, help="also write the flat rows here")
    return var_args.parse_args()


def cell_tags(var_dir, var_root):
    """
    [description]
    : the tags encoded in a cell path by scripts/analysis_matrix.sh:
      <family>/pp-<preprocess>/<target>[/bb-<backbone>][/anywhere-<with|without>]
      [/bal-<bool>][/gate-<bool>]
    : return: dict or None when the path is not a cell
    """
    var_rel = os.path.relpath(var_dir, var_root).split(os.sep)
    if len(var_rel) < 3 or not var_rel[1].startswith("pp-"):
        return None
    var_tags = {"family": var_rel[0], "preprocess": var_rel[1][len("pp-"):], "target": var_rel[2],
                "backbone": None, "anywhere": None, "balance": None, "gate": None}
    for var_part in var_rel[3:]:
        if var_part.startswith("bb-"):
            var_tags["backbone"] = var_part[len("bb-"):]
        elif var_part.startswith("anywhere-"):
            var_tags["anywhere"] = var_part[len("anywhere-"):]
        elif var_part.startswith("bal-"):
            var_tags["balance"] = var_part[len("bal-"):]
        elif var_part.startswith("gate-"):
            var_tags["gate"] = var_part[len("gate-"):]
    return var_tags


def read_loc_inroom(var_dir):
    """
    [description]
    : one diagnostic cell: its per-seed best validation error and the two baselines the script prints
      next to it. The diagnostic has no repeats, so the seeds ARE the repeats.
    """
    var_bests, var_step, var_const, var_centroid = [], [], None, None
    for var_path in sorted(glob.glob(os.path.join(var_dir, "seed_*.log"))):
        var_text = open(var_path, errors="ignore").read()
        var_best = BEST_RE.search(var_text)
        if var_best is None:
            continue
        var_bests.append(f(var_best.group(1)))
        var_step.append(int(var_best.group(2)))
        var_const = var_const if var_const is not None else f((CONST_RE.search(var_text) or [None, None])[1])
        var_centroid = (var_centroid if var_centroid is not None
                        else f((CENTROID_RE.search(var_text) or [None, None])[1]))
    if not var_bests:
        return None
    var_mean = sum(var_bests) / len(var_bests)
    var_spread = (max(var_bests) - min(var_bests)) if len(var_bests) > 1 else 0.0
    return {"error": var_mean, "n": len(var_bests), "spread": var_spread,
            "const": var_const, "centroid": var_centroid,
            "best_step": var_step[len(var_step) // 2] if var_step else None}


def read_loc_fold(var_dir):
    """
    [description]
    : one cross-domain localizer cell: the held-out room's MDE and constant. The room scored is the
      cell's own target; a cell that also scored other rooms (a fold trained on one room only) keeps
      just its own, so every row is comparable.
    """
    var_logs = sorted(glob.glob(os.path.join(var_dir, "run.log")))
    if not var_logs:
        return None
    var_text = open(var_logs[-1], errors="ignore").read()
    var_rows = {}
    for var_block in re.split(r"\n(?=[a-z][a-z_0-9]*:\n)", var_text):
        var_head = re.match(r"^([a-z][a-z_0-9]*):\n", var_block)
        if var_head is None:
            continue
        var_mde = CD_MDE_RE.search(var_block)
        if var_mde is None:
            continue
        var_const = CD_CONST_RE.search(var_block)
        var_occ = CD_OCC_RE.search(var_block)
        var_rows[var_head.group(1)] = {
            "error": f(var_mde.group(1)), "se": f(var_mde.group(2)),
            "const": f(var_const.group(1)) if var_const else None,
            "occ": f(var_occ.group(1)) if var_occ else None,
            "const_occ": f(var_occ.group(3)) if var_occ else None}
    return var_rows


def read_count_cell(var_dir):
    """
    [description]
    : one counting cell (single or fold): the aggregated JSON the density runner wrote, reduced to the
      columns that answer "did balancing / the gate / the preprocessing change the count".
    : return: {room: metrics} or None
    """
    var_jsons = sorted(glob.glob(os.path.join(var_dir, "**", "*.json"), recursive=True))
    var_jsons = [var_p for var_p in var_jsons if not os.path.basename(var_p).startswith("wandb")]
    if not var_jsons:
        return None
    with open(var_jsons[-1], errors="ignore") as var_file:
        var_data = json.load(var_file)
    # a single-room run is flat, a cross-domain one is {per_env: {room: {...}}}
    var_per_env = var_data.get("per_env")
    if isinstance(var_per_env, dict):
        var_blocks = var_per_env
    else:
        var_blocks = {var_data.get("env", "room"): var_data}
    var_out = {}
    for var_room, var_metrics in var_blocks.items():
        if not isinstance(var_metrics, dict):
            continue
        var_out[var_room] = {
            "exact": var_metrics.get("avg_accuracy"),
            "balanced": var_metrics.get("avg_balanced_accuracy"),
            "mae": var_metrics.get("avg_mae"),
            "occ_f1": var_metrics.get("avg_occupancy_f1"),
            "mass_mae": var_metrics.get("avg_mass_mae"),
            "empty_thr": var_metrics.get("avg_empty_threshold"),
            "peak_thr": var_metrics.get("avg_peak_threshold"),
            "acc0": (var_metrics.get("per_class_accuracy") or {}).get("0"),
            "acc1": (var_metrics.get("per_class_accuracy") or {}).get("1"),
        }
    return var_out or None


def collect(var_root):
    """
    [description]
    : every cell under var_root as a flat list of records, one per (cell, room) where a cell covers
      several rooms.
    """
    var_dirs = [var_dir.rstrip(os.sep) for var_dir in
                sorted(glob.glob(os.path.join(var_root, "**", ""), recursive=True))]
    var_cells = [var_dir for var_dir in var_dirs if cell_tags(var_dir, var_root) is not None]
    # A cell directory's evidence is read recursively (a runner writes single/*.json or
    # cross_domain/*.json one level down), so a parent that merely contains a cell would report the
    # same rows again. Keep only the deepest directory of each chain.
    var_cells = [var_dir for var_dir in var_cells
                 if not any(var_other != var_dir and
                            os.path.commonpath([var_dir, var_other]) == var_dir
                            for var_other in var_cells)]
    var_records = []
    for var_dir in var_cells:
        var_tags = cell_tags(var_dir, var_root)
        var_family = var_tags["family"]
        if var_family == "loc_inroom":
            var_metrics = read_loc_inroom(var_dir)
            if var_metrics:
                var_records.append({**var_tags, "room": var_tags["target"], **var_metrics})
        elif var_family == "loc_fold":
            var_rows = read_loc_fold(var_dir)
            for var_room, var_metrics in (var_rows or {}).items():
                var_records.append({**var_tags, "room": var_room, **var_metrics})
        elif var_family in ("cnt_single", "cnt_fold"):
            var_rows = read_count_cell(var_dir)
            for var_room, var_metrics in (var_rows or {}).items():
                var_records.append({**var_tags, "room": var_room, **var_metrics})
    return var_records


def _cell(var_value, var_spec=".3f", var_width=9):
    """
    [description]
    : format a possibly-None number for a fixed-width table column.
    """
    return f"{'-' if var_value is None else format(var_value, var_spec):>{var_width}}"


def format_loc(var_records):
    """
    [description]
    : the localization tables: the in-room ceiling per room/preprocessing, then the cross-room fold
      results with and without the anywhere source, each next to its constant baseline.
    """
    var_lines = ["", "# Localization", ""]
    var_inroom = [var_r for var_r in var_records if var_r["family"] == "loc_inroom"]
    if var_inroom:
        var_lines.append("In-room ceiling (train/valid frame split, no transfer). "
                         "seeds give the spread; the gap to constant is the headroom actually used.")
        var_lines.append(f"{'room':13s} {'backbone':9s} {'preprocess':11s} {'MDE':>8s} {'spread':>7s} "
                         f"{'n':>3s} {'constant':>9s} {'centroid':>9s} {'vs const':>9s}")
        var_lines.append("-" * 93)
        for var_r in sorted(var_inroom, key=lambda var_r: (var_r["room"], str(var_r.get("backbone")),
                                                           var_r["preprocess"])):
            var_ratio = (var_r["error"] / var_r["const"]
                         if var_r.get("error") and var_r.get("const") else None)
            var_lines.append(f"{var_r['room']:13s} {str(var_r.get('backbone') or '-'):9s} "
                             f"{var_r['preprocess']:11s} "
                             f"{_cell(var_r['error'])} {_cell(var_r.get('spread'), '.3f', 7)} "
                             f"{_cell(var_r.get('n'), 'd', 3)} {_cell(var_r.get('const'))} "
                             f"{_cell(var_r.get('centroid'))} "
                             f"{_cell(var_ratio, '.2f')}")
        var_lines.append("")
    var_fold = [var_r for var_r in var_records if var_r["family"] == "loc_fold"
                and var_r["room"] == var_r["target"]]
    if var_fold:
        var_lines.append("Cross-room fold (held-out room; other real rooms train it). "
                         "'anywhere' adds the simulated anywhere source to TRAINING only.")
        var_lines.append(f"{'held-out':13s} {'backbone':9s} {'preprocess':11s} {'anywhere':9s} "
                         f"{'MDE':>8s} {'se':>6s} {'constant':>9s} {'vs const':>9s} {'occ':>6s} "
                         f"{'constOcc':>8s}")
        var_lines.append("-" * 107)
        for var_r in sorted(var_fold, key=lambda var_r: (var_r["room"], str(var_r.get("backbone")),
                                                         var_r["preprocess"],
                                                         str(var_r["anywhere"]))):
            var_ratio = (var_r["error"] / var_r["const"]
                         if var_r.get("error") and var_r.get("const") else None)
            var_lines.append(f"{var_r['room']:13s} {str(var_r.get('backbone') or '-'):9s} "
                             f"{var_r['preprocess']:11s} "
                             f"{var_r['anywhere']!s:9s} {_cell(var_r['error'])} "
                             f"{_cell(var_r.get('se'), '.3f', 6)} {_cell(var_r.get('const'))} "
                             f"{_cell(var_ratio, '.2f')} {_cell(var_r.get('occ'), '.3f', 6)} "
                             f"{_cell(var_r.get('const_occ'), '.3f', 8)}")
        var_lines.append("")
    return var_lines


def format_count(var_records):
    """
    [description]
    : the counting tables: exact/balanced count accuracy and MAE with the two knobs crossed, so the
      effect of balancing and of the gate is read as a difference between adjacent rows.
    """
    var_lines = ["", "# Counting", ""]
    for var_family, var_title in (("cnt_single", "In-room (layout_free count rule)"),
                                  ("cnt_fold", "Cross-room (layout_free count rule); held-out room only")):
        var_rows = [var_r for var_r in var_records
                    if var_r["family"] == var_family and var_r["room"] == var_r["target"]]
        if not var_rows:
            continue
        var_lines.append(var_title)
        var_lines.append(f"{'room':13s} {'preprocess':11s} {'balance':7s} {'gate':6s} "
                         f"{'exact':>7s} {'balanced':>9s} {'MAE':>7s} {'occF1':>7s} "
                         f"{'acc@0':>7s} {'acc@1':>7s} {'EmptyThr':>9s}")
        var_lines.append("-" * 100)
        for var_r in sorted(var_rows, key=lambda var_r: (var_r["target"], var_r["preprocess"],
                                                         str(var_r["balance"]), str(var_r["gate"]))):
            var_lines.append(f"{var_r['target']:13s} {var_r['preprocess']:11s} "
                             f"{var_r['balance']!s:7s} {var_r['gate']!s:6s} "
                             f"{_cell(var_r.get('exact'), '.3f', 7)} "
                             f"{_cell(var_r.get('balanced'), '.3f', 9)} "
                             f"{_cell(var_r.get('mae'), '.3f', 7)} "
                             f"{_cell(var_r.get('occ_f1'), '.3f', 7)} "
                             f"{_cell(var_r.get('acc0'), '.3f', 7)} "
                             f"{_cell(var_r.get('acc1'), '.3f', 7)} "
                             f"{_cell(var_r.get('empty_thr'), '.3f', 9)}")
        var_lines.append("")
    var_lines += ["Reference: always predicting count 1 gives exact 0.316 / MAE 1.632 / balanced 0.167",
                  "on every WiMANS room (198 empty, 1188 x1, 594 each of 2..5, n=3762).", ""]
    return var_lines


def main():
    var_args = parse_args()
    var_records = collect(var_args.root)
    var_lines = ["=" * 96,
                 f"ANALYSIS MATRIX - {len(var_records)} (cell, room) records under {var_args.root}",
                 "=" * 96]
    if not var_records:
        var_lines += ["", f"  no cells found under {var_args.root}.",
                      "  Run scripts/analysis_matrix.sh first (see `--list` for the array range)."]
    else:
        if var_args.section in (None, "all", "loc"):
            var_lines += format_loc(var_records)
        if var_args.section in (None, "all", "count"):
            var_lines += format_count(var_records)
    print("\n".join(var_lines))
    if var_args.csv:
        var_keys = ("family", "preprocess", "target", "anywhere", "balance", "gate", "room",
                    "backbone", "error", "se", "const", "centroid", "occ", "const_occ",
                    "exact", "balanced", "mae", "occ_f1", "acc0", "acc1", "empty_thr")
        os.makedirs(os.path.dirname(os.path.abspath(var_args.csv)), exist_ok=True)
        with open(var_args.csv, "w") as var_file:
            var_file.write(",".join(var_keys) + "\n")
            var_file.writelines(",".join(
                    "" if var_r.get(var_key) is None else str(var_r.get(var_key))
                    for var_key in var_keys) + "\n" for var_r in var_records)
        print(f"\nrows written to {var_args.csv}")


if __name__ == "__main__":
    main()
