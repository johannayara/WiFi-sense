"""
[file]          questions_plan.py
[description]   The single source of truth for the runs that answer the report's questions, and the
                collector that turns their artifacts into answer tables.

                WHY A PLANNER AND NOT A PILE OF SHELL. Every question turns a specific preset knob on or
                off, and several of them are only meaningful with other knobs held fixed:

                  - empty-class balancing (density.balance_empty_class) can only be priced by retraining:
                    it changes which frames the sampler draws. The rest of the count decision is
                    therefore pinned (layout_free, staged_count=false, eval_threshold=0.5) so the two
                    cells differ in exactly one thing. Under layout_free the reported count is the
                    calibrated PEAK count, which does not read eval_threshold at all -- so the pinned
                    threshold cannot absorb the effect being measured.
                  - the empty gate (density.staged_count / empty_threshold) is priced on a FROZEN
                    checkpoint, and its gate grid must sit ABOVE the calibrated peak threshold: a gate
                    below peakThr is a mathematical no-op (a peak already needs to clear peakThr to be
                    counted), which is why the old 0.04..0.24 sweep produced a flat table.
                  - the coord head (density.head=coords) is a different model class with a different
                    gate statistic (max objectness, not map max); sweep_gate_checkpoint dispatches on
                    the checkpoint's model_name and scores it with the same gate grid.
                  - the four report families are resnet (resnet_count for Q6, resnet1d for Q5),
                    density_map (BCE), density_map_dem (smooth-L1) and density_map_coords. `--list`
                    prints a coverage matrix: every applicable (family, question) pair must have a
                    cell; pairs that are structurally undefined (resnet Q1/Q2) print n/a.
                  - nn.backbone is honoured by DensityMapNet and SetLocalizer for the supported THAT,
                    THATV, CNN and ResNet1D encoders. Unknown strings still fall back to THAT, so
                    preflight() builds the module and checks the class rather than trusting the flag.

                Every cell therefore records its exact command, the knob it isolates, the artifact it
                writes and the questions it answers. `--run` executes one cell (that is what the SLURM
                array does), `--collect` reads whatever finished and prints the answer tables.

                Usage:
                    python scripts/test_scripts/questions_plan.py --list
                    python scripts/test_scripts/questions_plan.py --preflight
                    python scripts/test_scripts/questions_plan.py --run 7
                    python scripts/test_scripts/questions_plan.py --run-all
                    python scripts/test_scripts/questions_plan.py --question Q1 --run-all
                    python scripts/test_scripts/questions_plan.py --collect

                `scripts/run_questions.sh` is the SLURM wrapper and calls this planner directly.
"""

import argparse
import glob
import json
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# the artifact readers are the repo's own, so the collector cannot drift from the report parser
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from localization_matrix_utils import TRANSFER_PAIRS, localization_folds

from configs.preset import preset
from src.utils import viz_path_for_output

#
# -------------------------------------------------------------------------------------------- #
# --------------------------------------- experiment axes ---------------------------------- #
# -------------------------------------------------------------------------------------------- #
#
#
ROOMS = ("empty_room", "meeting_room", "classroom")
HWILD_ROOMS = ("Conference", "Laboratory", "Office", "Lounge")
# the backbone axis shared by DensityMapNet and SetLocalizer. "cnn" is the AMAR CNN Backbone
# (0.19M params, no channel-norm axis), kept because it is the cheapest cross-room reference;
# ResNet1D is included for every cross-room head comparison.
BACKBONES = ("default", "thatv", "thatv-nostats", "thatv-nopool", "thatv-notokens", "cnn",
             "resnet1d")
HEADS = ("density", "coords")
# The four model families the report compares. The "resnet" family is the WiMANS ResNet1D baseline:
# resnet_count for counting (Q6) and resnet1d for localization (Q5); its backbone also appears in the
# q3 matrix. density_map_coords is the density-map runner with density.head=coords.
MODELS = ("resnet", "density_map", "density_map_dem", "density_map_coords")
DENSITY_MODELS = ("density_map", "density_map_dem", "density_map_coords")
# Which questions each family can structurally answer. A question outside this map is not a missing
# run: the scalar count head has no empty gate and no sampler knob to A/B, and the coordinate head has
# no map, so "mass vs peak" is undefined for it (its count is the only rule).
MODEL_QUESTIONS = {
    "resnet": {"Q1", "Q2", "Q3", "Q4", "Q5", "Q6"},
    "density_map": {"Q1", "Q2", "Q3", "Q4", "Q5", "Q6"},
    "density_map_dem": {"Q1", "Q2", "Q3", "Q4", "Q5", "Q6"},
    "density_map_coords": {"Q1", "Q2", "Q3", "Q4", "Q5", "Q6"},
}
# The runner invocation that selects each density family. density_map_coords shares the density_map
# module and differs only by the head; DEM is a separate module so its raw map head is rebuilt.
MODEL_RUNNER = {
    "density_map": ("--model", "density_map", "--hp", "density.head=density"),
    "density_map_dem": ("--model", "density_map_dem", "--hp", "density.head=density"),
    "density_map_coords": ("--model", "density_map", "--hp", "density.head=coords"),
}
# the gate grid, anchored ABOVE peakThr: a gate at or below the calibrated peak threshold cannot
# change a layout_free count (see the module docstring), so those values waste a whole run each
GATE_TOKENS = "off,calibrated,peakThr,q50,q60,q70,q75,q80,q85,q90,q95,q99"

OUT_ROOT = os.path.join("output", "questions")
MANIFEST = os.path.join(OUT_ROOT, "manifest.jsonl")


def fold_of(var_room):
    """
    [description]
    : the leave-one-room-out training rooms of a held-out WiMANS room.
    """
    return [var_other for var_other in ROOMS if var_other != var_room]


#
# -------------------------------------------------------------------------------------------- #
# ------------------------------------------- cells ---------------------------------------- #
# -------------------------------------------------------------------------------------------- #
#
#
def cell(var_name, var_questions, var_kind, var_knob, var_cmd, var_outputs=(), var_notes="",
         var_models=(), var_model="", var_room=""):
    """
    [description]
    : one runnable unit. var_knob is the single preset knob the cell isolates ("" for the cells that
      only report a baseline or a pooled run), so `--list` reads as an ablation table. var_models is
      the set of report families the artifact answers for; var_model/var_room let a dependent cell
      resolve its own checkpoint without parsing its name.
    """
    return {"name": var_name, "questions": list(var_questions), "kind": var_kind,
            "knob": var_knob, "cmd": list(var_cmd), "outputs": list(var_outputs),
            "notes": var_notes, "models": list(var_models), "model": var_model,
            "room": var_room}


def build_cells(var_repeat=5, var_epochs=100, var_matrix_repeat=3, var_matrix_epochs=70,
                var_lor_epochs=20, var_lor_repeat=2, var_lor_max=200, var_hwild_epochs=60,
                var_hwild_repeat=3):
    """
    [description]
    : the full cell list. Order matters: it is the SLURM array index, and the cells that need a
      checkpoint (gate sweep, frame dump) come AFTER the cell that trains it, with a `dep` recorded so
      `--run` can refuse to start without it.
    : return: list of cells
    """
    var_cells = []

    #
    ## ---- Q2: does balancing the empty class help in cross-domain room holdout? ---------------------
    ## The sampler knob exists for the density map, its DEM objective (same train_density loop) and
    ## the coordinate head (train_coord); the scalar ResNet count head has no sampler A/B.
    for var_model in DENSITY_MODELS:
        for var_room in ROOMS:
            var_train = fold_of(var_room)
            for var_balance in (True, False):
                var_tag = f"{var_room}-{'balanced' if var_balance else 'plain'}"
                var_out = os.path.join(OUT_ROOT, "q2_balance", var_model, var_tag)
                var_cells.append(cell(
                    f"q2_balance_{var_model}_{var_tag}", ["Q2"],
                    "run_cross_domain",
                    f"{var_model} + density.balance_empty_class={str(var_balance).lower()}",
                    [sys.executable, "scripts/run_cross_domain.py",
                     *MODEL_RUNNER[var_model], "--task", "localization",
                     "--train_envs", ",".join(var_train), "--test_envs", var_room,
                     "--repeat", str(var_repeat), "--epochs", str(var_epochs),
                     "--hp", "density.count_rule=layout_free",
                     "--hp", "density.staged_count=false",
                     "--hp", "density.eval_threshold=0.5",
                     "--hp", f"density.balance_empty_class={str(var_balance).lower()}",
                     "--hp", f"path.save_dir={var_out}"],
                    var_outputs=[var_out], var_models=[var_model], var_model=var_model,
                    var_room=var_room,
                    var_notes=f"cross-domain fold: train on {','.join(var_train)}, test on {var_room}; "
                              "sampler-only A/B with all other count settings pinned"))

    ## resnet_count is a scalar head, but it now honours the same sampler knob: the count class is the
    ## rounded scalar label, weighted inversely by frequency exactly as in the density/set heads.
    for var_room in ROOMS:
        var_train = fold_of(var_room)
        for var_balance in (True, False):
            var_tag = f"{var_room}-{'balanced' if var_balance else 'plain'}"
            var_out = os.path.join(OUT_ROOT, "q2_balance", "resnet", var_tag)
            var_cells.append(cell(
                f"q2_balance_resnet_{var_tag}", ["Q2"], "run_cross_domain",
                f"resnet_count + density.balance_empty_class={str(var_balance).lower()}",
                [sys.executable, "scripts/run_cross_domain.py",
                 "--model", "resnet_count", "--task", "count",
                 "--train_envs", ",".join(var_train), "--test_envs", var_room,
                 "--repeat", str(var_repeat), "--epochs", str(var_epochs),
                 "--hp", "density.staged_count=false",
                 "--hp", f"density.balance_empty_class={str(var_balance).lower()}",
                 "--hp", f"path.save_dir={var_out}"],
                var_outputs=[var_out], var_models=["resnet"], var_model="resnet",
                var_room=var_room,
                var_notes="scalar count head: sampler-only A/B, gate off so the pairs differ in one knob"))

    #
    # ---- Q1: does the empty gate help? ------------------------------------------------------------
    # One cell per held-out room and density family: train with the gate OFF and every other knob
    # pinned, then sweep the gate on the frozen checkpoint. The grid starts above the stage-2
    # threshold, so the tokens are structural (stage2, percentiles), not fixed small numbers. The
    # coordinate head has its own gate statistic (max objectness), which sweep_gate_checkpoint reads
    # from the checkpoint's model_name.
    for var_model in DENSITY_MODELS:
        for var_room in ROOMS:
            var_train = fold_of(var_room)
            var_out = os.path.join(OUT_ROOT, "q1_gate", var_model, var_room)
            var_cells.append(cell(
                f"q1_gate_{var_model}_{var_room}", ["Q1"],
                "train_then_gate",
                f"{var_model} + density.staged_count / density.empty_threshold",
                [sys.executable, "scripts/run_cross_domain.py",
                 *MODEL_RUNNER[var_model], "--task", "localization",
                 "--train_envs", ",".join(var_train), "--repeat", "1", "--epochs", str(var_epochs),
                 "--hp", "density.count_rule=layout_free",
                 "--hp", "density.staged_count=false",
                 "--hp", "density.eval_threshold=0.5",
                 "--hp", f"path.save_dir={var_out}"],
                var_outputs=[var_out], var_models=[var_model], var_model=var_model,
                var_room=var_room,
                var_notes=f"train on {','.join(var_train)} -> gate sweep on {var_room} with "
                          f"--gates {GATE_TOKENS}; gate values at or below stage2 are no-ops"))

    # The scalar count head now has its own gate: a predicted count below the calibrated threshold is
    # zeroed. The sweep's stage-2 boundary is 0.5 because predictions below it already round to 0.
    for var_room in ROOMS:
        var_train = fold_of(var_room)
        var_out = os.path.join(OUT_ROOT, "q1_gate", "resnet", var_room)
        var_cells.append(cell(
            f"q1_gate_resnet_{var_room}", ["Q1"], "train_then_gate",
            "resnet_count + density.staged_count / density.empty_threshold",
            [sys.executable, "scripts/run_cross_domain.py",
             "--model", "resnet_count", "--task", "count",
             "--train_envs", ",".join(var_train), "--repeat", "1", "--epochs", str(var_epochs),
             "--hp", "density.staged_count=false",
             "--hp", f"path.save_dir={var_out}"],
            var_outputs=[var_out], var_models=["resnet"], var_model="resnet",
            var_room=var_room,
            var_notes=f"train on {','.join(var_train)} -> scalar gate sweep on {var_room}; "
                      "gate values at or below 0.5 are structural no-ops"))

    #
    # ---- Q3/Q4: backbones and the coord head, cross-room ------------------------------------------
    # The full leave-one-room-out matrix. The encoder axis is dropped to "batch": the repo's own
    # ablation_report documents that nn.encoder_norm is a no-op in these runs, so its three values
    # were one measurement repeated three times. Every row also reports position error, so it is the
    # cross-room localization result for that family (Q5); the coords rows also carry the count (Q6).
    for var_room in ROOMS:
        var_train = fold_of(var_room)
        for var_backbone in BACKBONES:
            for var_head in HEADS:
                var_model = "density_map_coords" if var_head == "coords" else "density_map"
                var_tag = f"{var_room}-{var_head}-{var_backbone}"
                var_out = os.path.join(OUT_ROOT, "q3_matrix", var_tag)
                var_questions = ["Q3", "Q4", "Q5"] + (["Q6"] if var_head == "coords" else [])
                var_models = [var_model] + (["resnet"] if var_backbone == "resnet1d" else [])
                var_cells.append(cell(
                    f"q3_{var_tag}", var_questions,
                    "run_cross_domain",
                    f"nn.backbone={var_backbone} + density.head={var_head}",
                    [sys.executable, "scripts/run_cross_domain.py",
                     "--model", "density_map", "--task", "localization",
                     "--train_envs", ",".join(var_train),
                     "--repeat", str(var_matrix_repeat), "--epochs", str(var_matrix_epochs),
                     "--hp", "density.count_rule=layout_free",
                     "--hp", "density.staged_count=false",
                     "--hp", "density.eval_threshold=0.5",
                     "--hp", f"density.head={var_head}",
                     "--hp", f"nn.backbone={var_backbone}",
                     "--hp", "nn.encoder_norm=batch",
                     "--hp", f"path.save_dir={var_out}"],
                    var_outputs=[var_out], var_models=var_models, var_model=var_model,
                    var_room=var_room,
                    var_notes="thatv-* variants isolate one localization feature each; the coords head "
                              "reads nn.backbone through SetLocalizer"))
    #
    # The DEM objective is a separate module, so it needs its own backbone axis. Matched on the same
    # folds and backbones, Q3/Q4 can then compare DEM against the BCE density map and the coords head.
    for var_room in ROOMS:
        var_train = fold_of(var_room)
        for var_backbone in BACKBONES:
            var_tag = f"dem_{var_room}-{var_backbone}"
            var_out = os.path.join(OUT_ROOT, "q3_matrix", "dem", f"{var_room}-{var_backbone}")
            var_models = ["density_map_dem"] + (["resnet"] if var_backbone == "resnet1d" else [])
            var_cells.append(cell(
                f"q3_dem_{var_room}-{var_backbone}", ["Q3", "Q4", "Q5", "Q6"],
                "run_cross_domain",
                f"density_map_dem + nn.backbone={var_backbone}",
                [sys.executable, "scripts/run_cross_domain.py",
                 "--model", "density_map_dem", "--task", "localization",
                 "--train_envs", ",".join(var_train),
                 "--repeat", str(var_matrix_repeat), "--epochs", str(var_matrix_epochs),
                 "--hp", "density.count_rule=layout_free",
                 "--hp", "density.staged_count=false",
                 "--hp", "density.eval_threshold=0.5",
                 "--hp", "density.head=density",
                 "--hp", f"nn.backbone={var_backbone}",
                 "--hp", "nn.encoder_norm=batch",
                 "--hp", f"path.save_dir={var_out}"],
                var_outputs=[var_out], var_models=var_models, var_model="density_map_dem",
                var_room=var_room,
                var_notes="DEM (smooth-L1) density map; same folds/backbones as the BCE matrix"))

    #
    # ---- Q6: can the model count, and is mass or peak more useful? -------------------------------
    # The reports only carry means over repeats, and peak/mass are two decisions on the SAME map, so
    # the comparison is paired per frame. A dump reuses the q3 checkpoint of its family/backbone when
    # that cell already ran; otherwise it trains one per fold. The coordinate head has no map, so its
    # dump carries its single objectness count. resnet_count is a scalar head, so its Q6 evidence is
    # the per-room aggregate next to the same constant reference.
    var_cells.append(cell(
        "q6_baseline", ["Q6"], "count_baseline", "",
        [sys.executable, "scripts/test_scripts/count_frame_analysis.py", "baseline",
         "--band", "2.4", "--out", os.path.join(OUT_ROOT, "q6_count", "constant_baseline.json")],
        var_outputs=[os.path.join(OUT_ROOT, "q6_count", "constant_baseline.json")],
        var_notes="constant-count predictor per room: the reference a count metric must beat"))

    for var_model in DENSITY_MODELS:
        for var_room in ROOMS:
            var_train = fold_of(var_room)
            var_out = os.path.join(OUT_ROOT, "q6_count", var_model, f"frames_{var_room}")
            var_rule = "objectness" if var_model == "density_map_coords" else "layout_free"
            var_cells.append(cell(
                f"q6_dump_{var_model}_{var_room}", ["Q6"], "count_dump",
                f"{var_model} + count_rule={var_rule}",
                [sys.executable, "scripts/test_scripts/count_frame_analysis.py", "dump",
                 "--checkpoint", "AUTO", "--env", var_room,
                 "--train_envs", ",".join(var_train),
                 "--band", "2.4", "--count-rule", "layout_free",
                 "--staged-count", "false", "--eval-threshold", "0.5",
                 "--out", var_out + ".npz"],
                var_outputs=[var_out + ".npz", var_out + ".json"],
                var_models=[var_model], var_model=var_model, var_room=var_room,
                var_notes="AUTO: the q3 checkpoint of this family/default backbone, else a fresh "
                          "1-repeat train_cross_domain is trained first (the cell owns that step)"))

    for var_model in ("density_map", "density_map_dem"):
        var_cells.append(cell(
            f"q6_compare_{var_model}", ["Q6"], "count_compare", "",
            [sys.executable, "scripts/test_scripts/count_frame_analysis.py", "compare",
             "--npz"] + [os.path.join(OUT_ROOT, "q6_count", var_model, f"frames_{var_room}.npz")
                         for var_room in ROOMS]
            + ["--out", os.path.join(OUT_ROOT, "q6_count", var_model, "compare.json")],
            var_outputs=[os.path.join(OUT_ROOT, "q6_count", var_model, "compare.json")],
            var_models=[var_model], var_model=var_model,
            var_notes="paired McNemar on exact count + paired bootstrap on MAE, per fold and pooled"))

    for var_room in ROOMS:
        var_train = fold_of(var_room)
        var_out = os.path.join(OUT_ROOT, "q6_count", "resnet", var_room)
        var_cells.append(cell(
            f"q6_count_resnet_{var_room}", ["Q6"], "run_cross_domain",
            "resnet_count scalar head",
            [sys.executable, "scripts/run_cross_domain.py",
             "--model", "resnet_count", "--task", "count",
             "--train_envs", ",".join(var_train), "--test_envs", var_room,
             "--repeat", str(var_matrix_repeat), "--epochs", str(var_matrix_epochs),
             "--hp", f"path.save_dir={var_out}"],
            var_outputs=[var_out], var_models=["resnet"], var_model="resnet", var_room=var_room,
            var_notes="scalar ResNet1D count head; per-room exact/MAE against the constant reference"))

    #
    # ---- Q5: multi-user localization with the set head -------------------------------------------
    # run_lor_all pools the 7 rooms of both datasets and links count and position by construction.
    # max_per_room caps memory; --folds all is one cell per head because the runner loops the folds.
    for var_head in ("set", "density"):
        for var_backbone in ("default", "resnet1d"):
            var_tag = f"{var_head}-{var_backbone}"
            var_models = ["density_map"] if var_head == "density" else []
            var_cells.append(cell(
                f"q5_lor_all_{var_tag}", ["Q5", "Q6"], "lor_all",
                f"head={var_head} + backbone={var_backbone}",
                [sys.executable, "scripts/test_scripts/run_lor_all.py",
                 "--model", var_head, "--backbone", var_backbone, "--folds", "all",
                 "--max_per_room", str(var_lor_max), "--epochs", str(var_lor_epochs),
                 "--repeat", str(var_lor_repeat)],
                var_outputs=[os.path.join("output", "lor_all")],
                var_models=var_models,
                var_notes="multi-user: set error, matched MDE, count MAE, exact count, detection P/R/F1 "
                          "and the constant-position baseline per room"))

    #
    # ---- Q5: H-WILD, THAT vs ResNet1D ------------------------------------------------------------
    for var_holdout in HWILD_ROOMS:
        for var_backbone in ("that", "resnet1d"):
            var_cells.append(cell(
                f"q5_hwild_{var_holdout}_{var_backbone}", ["Q5"], "run_hwild",
                f"--backbone {var_backbone}",
                [sys.executable, "scripts/run_hwild.py", "--holdout", var_holdout,
                 "--backbone", var_backbone, "--repeat", str(var_hwild_repeat),
                 "--epochs", str(var_hwild_epochs)],
                var_outputs=[os.path.join("output", "hwild")],
                var_models=["resnet"] if var_backbone == "resnet1d" else [],
                var_notes="leave-one-room-out with the constant-position baseline printed per room"))

    #
    ## ---- Q5: single-target localization across every requested profile pair ---------------------
    for var_train_profile, var_test_profile in TRANSFER_PAIRS:
        for var_test_room, var_train_rooms, var_test_rooms in localization_folds(
                var_train_profile, var_test_profile):
            for var_backbone in ("that", "resnet1d"):
                var_name = (f"q5_{var_train_profile}_to_{var_test_profile}_"
                            f"{var_test_room}_{var_backbone}")
                var_out = os.path.join(OUT_ROOT, "q5_localizer", var_name)
                var_cells.append(cell(
                    var_name, ["Q5"], "run_localizer",
                    f"{var_train_profile}->{var_test_profile} --backbone {var_backbone}",
                    [sys.executable, "scripts/run_cross_domain.py",
                     "--model", "localizer", "--task", "localization",
                     "--train_dataset", var_train_profile, "--test_dataset", var_test_profile,
                     "--train_envs", ",".join(var_train_rooms),
                     "--test_envs", ",".join(var_test_rooms),
                     "--backbone", var_backbone, "--features", "avg",
                     "--standardize", "window", "--repeat", str(var_hwild_repeat),
                     "--epochs", str(var_hwild_epochs),
                     "--hp", f"path.save_dir={var_out}"],
                    var_outputs=[var_out],
                    var_models=["resnet"] if var_backbone == "resnet1d" else [],
                    var_notes=f"target room {var_test_room}; shared fixed coordinate frame"))

    ## ---- Q5: is the localizer learning at all? ---------------------------------------------------
    ## Same-room diagnostic: the trained error against the nearest-centroid and constant baselines.
    ## This is the cheap test of "is the CSI informative or is the model stuck at the mean".
    for var_backbone in ("resnet1d", "that"):
        for var_room in ("meeting_room", "empty_room_synth"):
            var_cells.append(cell(
                f"q5_diag_{var_room}_{var_backbone}", ["Q5"], "diagnose_fit",
                f"--backbone {var_backbone}",
                [sys.executable, "scripts/test_scripts/diagnose_localizer_fit.py",
                 "--room", var_room, "--backbone", var_backbone, "--steps", "1000",
                 "--out", os.path.join(OUT_ROOT, "q5_localizer_diagnostics",
                                       f"{var_room}_{var_backbone}.json")],
                var_outputs=[os.path.join(OUT_ROOT, "q5_localizer_diagnostics")],
                var_models=["resnet"] if var_backbone == "resnet1d" else [],
                var_notes="constant / centroid / trained error and per-position confusion in one room"))
    return var_cells


#
# -------------------------------------------------------------------------------------------- #
# --------------------------------------- preflight ---------------------------------------- #
# -------------------------------------------------------------------------------------------- #
#
#
def backbone_actually_built(var_backbone, var_head):
    """
    [description]
    : build the module a cell would train and return the class name of its CSI encoder. This is the
      only reliable check: density_map's DensityMapNet and set_localization's SetLocalizer both read
      nn.backbone from the preset, and both fall back to THAT for a string they do not recognise
      instead of raising, so asking the string is not the same as asking the module.
    : var_head: "density" -> DensityMapNet, "coords" -> SetLocalizer
    : return: str, the encoder class name (or an exception message)
    """
    import torch  # noqa: F401  (imported for the module construction below)
    var_previous = preset["nn"].get("backbone", "default")
    preset["nn"]["backbone"] = var_backbone
    try:
        if var_head == "coords":
            from src.models.set_localization import SetLocalizer
            var_model = SetLocalizer((3000, 270), embedding_dim=100, num_queries=6)
        else:
            from src.models.density_map import DensityMapNet
            var_model = DensityMapNet((3000, 270), preset["layouts"]["classroom"],
                                      embedding_dim=100, grid_size=32)
        var_encoder = var_model.backbone if hasattr(var_model, "backbone") else var_model.feature_extractor
        return type(var_encoder).__name__
    finally:
        preset["nn"]["backbone"] = var_previous


EXPECTED_ENCODER = {"default": "THAT", "thatv": "THATV", "thatv-nostats": "THATV",
                    "thatv-nopool": "THATV", "thatv-notokens": "THATV", "cnn": "Backbone",
                    "resnet1d": "ResNet1D"}


def backbone_table():
    """
    [description]
    : {head: {backbone: (built, expected, ok)}} -- what the model class actually builds for each
      nn.backbone string. Built by constructing the module, because both heads fall back to THAT for a
      string they do not recognise instead of raising.
    """
    var_table = {}
    for var_head in HEADS:
        var_table[var_head] = {}
        for var_backbone in BACKBONES:
            var_expected = EXPECTED_ENCODER[var_backbone]
            try:
                var_built = backbone_actually_built(var_backbone, var_head)
            except Exception as var_error:            # noqa: BLE001 - report, do not crash
                var_built = f"ERR {type(var_error).__name__}"
            var_table[var_head][var_backbone] = (var_built, var_expected, var_built == var_expected)
    return var_table


def blocked_cells(var_cells, var_table=None):
    """
    [description]
    : the cells whose requested encoder is not the encoder that would be built. Silent, so --run can
      use it without printing the whole table; --preflight prints the table and then this list.
    """
    var_table = var_table or backbone_table()
    var_blocked = set()
    for var_cell in var_cells:
        # the knob string is "<nn.backbone=X> + <density.head=Y>"; split it so "thatv" cannot match
        # inside "thatv-nostats" (a substring test would block the wrong cells)
        # "density.head=coords (BLOCKED)" -> "coords": drop any trailing annotation
        var_tokens = [var_token.strip().replace("(BLOCKED)", "").strip()
                      for var_token in var_cell["knob"].split("+")]
        var_head = next((var_token.split("=", 1)[1].strip() for var_token in var_tokens
                         if var_token.startswith("density.head=")), None)
        var_backbone = next((var_token.split("=", 1)[1].strip() for var_token in var_tokens
                             if var_token.startswith("nn.backbone=")), None)
        if var_head is None or var_backbone is None:
            continue
        var_entry = var_table.get(var_head, {}).get(var_backbone)
        if var_entry and not var_entry[2]:
            var_blocked.add(var_cell["name"])
    return var_blocked


def preflight(var_cells):
    """
    [description]
    : print the encoder table and the blocked cell list; return the blocked names.
    """
    var_table = backbone_table()
    print("preflight: does nn.backbone reach the encoder?\n")
    print(f"  {'head':7s} {'backbone':15s} {'built':10s} {'expected':10s} verdict")
    for var_head, var_by_backbone in var_table.items():
        for var_backbone, (var_built, var_expected, var_ok) in var_by_backbone.items():
            print(f"  {var_head:7s} {var_backbone:15s} {var_built:10s} {var_expected:10s} "
                  f"{'ok' if var_ok else 'IGNORED -> would train ' + var_built}")
    print()
    var_blocked = blocked_cells(var_cells, var_table)
    if var_blocked:
        print("BLOCKED cells (the encoder the cell names is not the encoder that would be built):")
        for var_name in sorted(var_blocked):
            print(f"  - {var_name}")
        print("  Fix: add an explicit branch for the requested encoder and verify its output shape")
        print("  matches the head; pooled vector encoders must not be summed as token sequences.")
        print()
    else:
        print("no blocked cells: every requested encoder is the encoder that would be built\n")
    return var_blocked


#
# -------------------------------------------------------------------------------------------- #
# ------------------------------------------ running --------------------------------------- #
# -------------------------------------------------------------------------------------------- #
#
#
def append_manifest(var_record):
    """
    [description]
    : append one JSON line per attempt. Append-only, so a resubmitted array keeps the history and
      `--collect` can pick the newest successful record per cell.
    """
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(MANIFEST, "a") as var_file:
        var_file.write(json.dumps(var_record) + "\n")


def read_manifest():
    """
    [description]
    : newest record per cell name.
    """
    var_out = {}
    if not os.path.exists(MANIFEST):
        return var_out
    with open(MANIFEST) as var_file:
        for var_line in var_file:
            try:
                var_record = json.loads(var_line)
            except json.JSONDecodeError:
                continue
            var_out[var_record["name"]] = var_record
    return var_out


def newest_checkpoint(var_path_root, var_before):
    """
    [description]
    : the checkpoint a just-finished training cell wrote. The runners claim the numeric leaf
      atomically, so the new leaf is the set difference against a snapshot taken before the run.
    """
    var_candidates = []
    for var_path in glob.glob(os.path.join(var_path_root, "*", "model.pth")):
        if var_path not in var_before:
            var_candidates.append(var_path)
    if not var_candidates:
        return None
    return max(var_candidates, key=os.path.getmtime)


def _cell_output_jsons(var_cell):
    """
    [description]
    : finished result JSONs a cell wrote (the runners save <save_dir>/<protocol>/<stem>.json).
    """
    var_out = []
    for var_root in var_cell["outputs"]:
        if os.path.isdir(var_root):
            var_out.extend(glob.glob(os.path.join(var_root, "**", "*.json"), recursive=True))
    return sorted(var_out, key=os.path.getmtime)


def _train_density_checkpoint(var_model, var_room):
    """
    [description]
    : a 1-repeat checkpoint of var_model on the fold of var_room, used only when the dump cell cannot
      reuse a q3 checkpoint. Same knobs as q3 so the dump scores the rule the matrix scored.
    """
    var_train = fold_of(var_room)
    var_out = os.path.join(OUT_ROOT, "q6_count", "checkpoints", var_model, var_room)
    var_cmd = [sys.executable, "scripts/run_cross_domain.py",
               *MODEL_RUNNER[var_model], "--task", "localization",
               "--train_envs", ",".join(var_train), "--repeat", "1", "--epochs", "70",
               "--hp", "density.count_rule=layout_free",
               "--hp", "density.staged_count=false",
               "--hp", "density.eval_threshold=0.5",
               "--hp", "nn.backbone=default",
               "--hp", "nn.encoder_norm=batch",
               "--hp", f"path.save_dir={var_out}"]
    var_viz_root = os.path.join("visualizations",
                                viz_path_for_output(var_out, "cross_domain"))
    var_before = set(glob.glob(os.path.join(var_viz_root, "*", "*", "model.pth")))
    print("    no reusable checkpoint; training one")
    print("    " + " ".join(shlex.quote(var_p) for var_p in var_cmd))
    if subprocess.call(var_cmd) != 0:
        return None
    return newest_checkpoint(os.path.join(var_viz_root, "_".join(var_train)), var_before)


def _q3_cell_name(var_model, var_room):
    """
    [description]
    : the q3 matrix cell that trains the default-backbone checkpoint of var_model on this fold.
    """
    if var_model == "density_map_dem":
        return f"q3_dem_{var_room}-default"
    if var_model == "density_map_coords":
        return f"q3_{var_room}-coords-default"
    return f"q3_{var_room}-density-default"


def _checkpoint_for_dump(var_model, var_room):
    """
    [description]
    : the default-backbone checkpoint of var_model's fold: from the q3 matrix when that cell already
      ran (its own manifest record names it), else freshly trained.
    """
    var_manifest = read_manifest()
    var_record = var_manifest.get(_q3_cell_name(var_model, var_room), {})
    if var_record.get("ok") and var_record.get("checkpoint"):
        return var_record["checkpoint"]
    return _train_density_checkpoint(var_model, var_room)


def _run_gate_sweep(var_model, var_room, var_checkpoint):
    """
    [description]
    : the gate sweep on a frozen checkpoint, with the grid anchored above the stage-2 threshold.
      Written to its own log so a failure is readable. The model's family decides the gate statistic.
    """
    var_out_dir = os.path.join(OUT_ROOT, "q1_gate", var_model, var_room, "sweep")
    os.makedirs(var_out_dir, exist_ok=True)
    var_cmd = [sys.executable, "scripts/test_scripts/sweep_gate_checkpoint.py",
               "--checkpoint", var_checkpoint, "--env", var_room,
               "--train_envs", ",".join(fold_of(var_room)),
               "--gates", GATE_TOKENS,
               "--out", os.path.join(var_out_dir, "gate_sweep.json")]
    print("    " + " ".join(shlex.quote(var_p) for var_p in var_cmd))
    with open(os.path.join(var_out_dir, "run.log"), "w") as var_log:
        return subprocess.call(var_cmd, stdout=var_log, stderr=subprocess.STDOUT)


def run_cell(var_cell):
    """
    [description]
    : execute one cell and record it in the manifest. The three kinds differ in what they chain:

        run_main / run_cross_domain / run_localizer / run_hwild / lor_all / diagnose_fit /
        count_baseline / count_compare
            -> one command, as listed
        train_then_gate -> train, resolve the new checkpoint, then sweep the gate on it
        count_dump      -> resolve a reusable checkpoint (or train one), then dump per-frame counts
    """
    var_blocked = blocked_cells([var_cell])
    if var_cell["name"] in var_blocked:
        print(f"REFUSING {var_cell['name']}: requested encoder would not be built (see --preflight)")
        append_manifest({"name": var_cell["name"], "ok": False, "reason": "preflight-blocked",
                         "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
        return 1
    os.makedirs(OUT_ROOT, exist_ok=True)
    var_record = {"name": var_cell["name"], "questions": var_cell["questions"],
                  "knob": var_cell["knob"], "cmd": var_cell["cmd"],
                  "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(f"=== {var_cell['name']}  [{var_cell['knob']}]")

    var_viz_root = os.path.join(
        "visualizations",
        viz_path_for_output(var_cell["outputs"][0], "cross_domain")) \
        if var_cell.get("outputs") else os.path.join("visualizations", "cross_domain")
    var_before = (set(glob.glob(os.path.join(var_viz_root, "*", "*", "model.pth")))
                  if var_viz_root else set())
    if var_cell["kind"] in ("count_dump",):
        var_room = var_cell.get("room") or var_cell["name"].rsplit("_", 1)[-1]
        var_model = var_cell.get("model") or "density_map"
        var_ckpt = _checkpoint_for_dump(var_model, var_room)
        if not var_ckpt:
            var_record.update({"ok": False, "returncode": 1, "reason": "no checkpoint"})
            append_manifest(var_record)
            return 1
        var_cmd = [var_ckpt if var_p == "AUTO" else var_p for var_p in var_cell["cmd"]]
        print(f"    checkpoint: {var_ckpt}")
        print("    " + " ".join(shlex.quote(var_p) for var_p in var_cmd))
        var_rc = subprocess.call(var_cmd)
        var_record.update({"returncode": var_rc, "ok": var_rc == 0, "checkpoint": var_ckpt})
    else:
        print("    " + " ".join(shlex.quote(var_p) for var_p in var_cell["cmd"]))
        var_rc = subprocess.call(var_cell["cmd"])
        var_record.update({"returncode": var_rc, "ok": var_rc == 0})

    if var_record.get("ok") and var_cell["kind"] in ("train_then_gate", "run_cross_domain"):
        var_envs = _cell_train_envs(var_cell)
        var_ckpt = newest_checkpoint(os.path.join(var_viz_root, "_".join(var_envs)),
                                     var_before)
        var_record["checkpoint"] = var_ckpt
        if var_cell["kind"] == "train_then_gate":
            var_room = var_cell.get("room") or var_cell["name"].rsplit("_", 1)[-1]
            var_model = var_cell.get("model") or "density_map"
            if not var_ckpt:
                print("ERROR: the gate sweep needs a checkpoint and none was produced")
                var_record["ok"] = False
            else:
                var_rc = _run_gate_sweep(var_model, var_room, var_ckpt)
                var_record.update({"returncode": var_rc, "ok": var_rc == 0,
                                   "gate_sweep": os.path.join(OUT_ROOT, "q1_gate", var_model,
                                                              var_room, "sweep",
                                                              "gate_sweep.json")})
    var_record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    var_record["artifacts"] = _cell_output_jsons(var_cell)
    append_manifest(var_record)
    return 0 if var_record.get("ok") else 1


def _cell_train_envs(var_cell):
    """
    [description]
    : the training rooms a cell names, read back from its own command line so nothing is duplicated.
    """
    var_cmd = var_cell["cmd"]
    if "--train_envs" in var_cmd:
        var_value = var_cmd[var_cmd.index("--train_envs") + 1]
        return [var_env.strip() for var_env in var_value.split(",")]
    if "--env" in var_cmd:
        return [var_cmd[var_cmd.index("--env") + 1]]
    return []


#
# -------------------------------------------------------------------------------------------- #
# ------------------------------------------ collect --------------------------------------- #
# -------------------------------------------------------------------------------------------- #
#
#
def _json_files(var_dir):
    """
    [description]
    : every JSON under a directory, newest first (a cell may have been re-run).
    """
    var_paths = glob.glob(os.path.join(var_dir, "**", "*.json"), recursive=True)
    return sorted(var_paths, key=os.path.getmtime, reverse=True)


def _run_jsons(var_root, var_protocol=None):
    """
    [description]
    : every result JSON under var_root (newest last). The runners write one JSON per invocation under
      <save_dir>/<protocol>/, and it carries the resolved `hp_overrides` plus every metric, so it is the
      authoritative record of what a cell actually ran -- the directory name is not.
    : var_protocol: "single" | "cross_domain" | None for both
    """
    var_paths = glob.glob(os.path.join(var_root, "**", "*.json"), recursive=True)
    if var_protocol:
        var_paths = [var_p for var_p in var_paths
                     if os.path.join(os.sep, var_protocol) in var_p]
    return sorted(var_paths, key=os.path.getmtime)


def _load(var_path):
    """
    [description]
    : JSON dict, or None when the file is not a completed run record.
    """
    try:
        with open(var_path) as var_file:
            var_data = json.load(var_file)
    except (OSError, json.JSONDecodeError):
        return None
    return var_data if isinstance(var_data, dict) else None


def _hp(var_data, var_key):
    """
    [description]
    : a recorded --hp override, or None when the cell did not override it.
    """
    return (var_data.get("hp_overrides") or {}).get(var_key)


def _num(var_value):
    """
    [description]
    : float or nan, so a missing metric prints as nan instead of raising.
    """
    try:
        return float(var_value)
    except (TypeError, ValueError):
        return float("nan")


def _metric(var_metrics, var_key):
    """
    [description]
    : a metric from a runner's per_env block. The cross-domain runners store the repeat aggregate as
      "avg_<key>"; the single-run blocks store "<key>". Both are accepted so a reader never silently
      prints nan because it guessed the wrong prefix.
    """
    var_value = var_metrics.get(var_key)
    if var_value is None:
        var_value = var_metrics.get("avg_" + var_key)
    return var_value


def _position_metric(var_metrics, var_constant=False):
    """
    [description]
    : the primary OSPA position metric, falling back to the legacy Hungarian key only for old
      artifacts that predate the OSPA migration.
    """
    var_key = "const_position_ospa_m" if var_constant else "position_ospa_m"
    var_fallback = "const_position_error_m" if var_constant else "position_error_m"
    var_value = _metric(var_metrics, var_key)
    if var_value is None or _num(var_value) != _num(var_value):
        var_value = _metric(var_metrics, var_fallback)
    return var_value


def _model_of(var_data):
    """
    [description]
    : the report family a run JSON belongs to, from its recorded model and head override. This is the
      same information the cell tags carry, but read from the artifact so a stale directory name
      cannot make a row claim the wrong family.
    """
    var_model = var_data.get("model") or ""
    var_head = _hp(var_data, "density.head") or "density"
    if var_model == "density_map_dem":
        return "density_map_dem"
    if var_model == "resnet_count":
        return "resnet"
    if var_model == "density_map" and var_head == "coords":
        return "density_map_coords"
    if var_model == "density_map":
        return "density_map"
    return var_model


def question_coverage(var_cells):
    """
    [description]
    : one row per model family and one column per question. A cell covers a pair when its questions
      and models intersect, so the matrix cannot be satisfied by an untagged run. Pairs outside
      MODEL_QUESTIONS print n/a with the reason, and any expected pair with no cell is flagged.
    """
    var_questions = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")
    var_count = {(var_model, var_question): 0
                 for var_model in MODELS for var_question in var_questions}
    for var_cell in var_cells:
        for var_model in var_cell.get("models", ()):
            for var_question in var_cell["questions"]:
                if (var_model, var_question) in var_count:
                    var_count[(var_model, var_question)] += 1
    var_out = ["Coverage - cells per model family and question (n/a = structurally undefined):", ""]
    var_out.append(f"{'model':20s}" + "".join(f"{var_question:>7s}" for var_question in var_questions))
    var_out.append("-" * (20 + 7 * len(var_questions)))
    var_missing = []
    for var_model in MODELS:
        var_cells_text = ""
        for var_question in var_questions:
            if var_question not in MODEL_QUESTIONS[var_model]:
                var_cells_text += f"{'n/a':>7s}"
            else:
                var_n = var_count[(var_model, var_question)]
                var_cells_text += f"{var_n:>7d}"
                if var_n == 0:
                    var_missing.append((var_model, var_question))
        var_out.append(f"{var_model:20s}{var_cells_text}")
    var_out.append("")
    if var_missing:
        var_out.append("MISSING: " + ", ".join(f"{var_model}/{var_question}"
                                                for var_model, var_question in var_missing))
    else:
        var_out.append("complete: every applicable (model, question) pair has at least one cell")
    var_out.append("  resnet Q1/Q2 use the scalar count head's own gate (prediction below the")
    var_out.append("  calibrated threshold -> 0) and its count-class sampler A/B. Q5 uses resnet1d.")
    var_out.append("")
    return var_out


def collect_balance(var_out):
    """
    [description]
    Q2: balanced vs plain, per room, on the metrics the sampler can move. The arm is read from the
    recorded override, not from the directory, so a mistyped path cannot silently compare a cell to
    itself.
    """
    var_out.append("=" * 104)
    var_out.append("Q2 - did balancing the empty class help?")
    var_out.append("=" * 104)
    var_out.append("Each pair trains on two WiMANS rooms and tests on the held-out room. Only")
    var_out.append("density.balance_empty_class differs; count rule and gate settings are pinned.")
    var_out.append("")
    var_out.append(f"{'model':19s} {'room':13s} {'bal':6s} {'balanced':>9s} {'MAE':>9s} "
                   f"{'testAcc0':>9s} {'testExact':>10s} {'testMAE':>8s} {'runs':>5s}")
    var_out.append("-" * 112)
    var_rows = {}
    for var_path in _run_jsons(os.path.join(OUT_ROOT, "q2_balance"), "cross_domain"):
        var_data = _load(var_path)
        if not var_data:
            continue
        var_model = _model_of(var_data)
        if var_model not in (*DENSITY_MODELS, "resnet"):
            continue
        var_per_env = var_data.get("per_env") or {}
        var_balance = _hp(var_data, "density.balance_empty_class")
        if var_balance is None:
            continue
        for var_room, var_metrics in var_per_env.items():
            var_rows[(var_model, var_room, bool(var_balance))] = (var_metrics,
                                                                  var_data.get("repeat"))
    for var_model in (*DENSITY_MODELS, "resnet"):
        for var_room in ROOMS:
            for var_balance in (True, False):
                var_row = var_rows.get((var_model, var_room, var_balance))
                if not var_row:
                    var_out.append(f"{var_model:19s} {var_room:13s} {str(var_balance):6s} "
                                   f"{'(missing)':>9s}")
                    continue
                var_metrics, var_repeat = var_row
                var_acc0 = _num((var_metrics.get("per_class_accuracy") or {}).get("0"))
                var_out.append(f"{var_model:19s} {var_room:13s} {str(var_balance):6s} "
                               f"{_num(_metric(var_metrics, 'balanced_accuracy')):9.4f} "
                               f"{_num(_metric(var_metrics, 'mae')):9.4f} "
                               f"{var_acc0:9.3f} "
                               f"{_num(_metric(var_metrics, 'accuracy')):10.4f} "
                               f"{_num(_metric(var_metrics, 'mae')):8.4f} "
                               f"{_num(var_repeat):5.0f}")
    var_out.append("")
    var_out.append("  testAcc0 is the held-out true-empty class accuracy; balanced and MAE are")
    var_out.append("  reported on the held-out room. Interpret these across the three room folds.")
    var_out.append("")


def collect_gate(var_out):
    """
    [description]
    Q1: what each gate value does on one frozen checkpoint. gated% is printed next to every row because
    a gate at or below the calibrated peak threshold is a structural no-op, and a flat table of no-ops
    is not evidence against the gate.
    """
    var_out.append("=" * 104)
    var_out.append("Q1 - did the empty threshold help?")
    var_out.append("=" * 104)
    var_out.append("Swept on a frozen checkpoint (last repeat's weights). gated% = share of frames the")
    var_out.append("gate forces to count 0. A row with gated% = 0 is a no-op, not a negative result.")
    var_out.append("")
    var_found = False
    for var_model in (*DENSITY_MODELS, "resnet"):
        for var_room in ROOMS:
            var_path = os.path.join(OUT_ROOT, "q1_gate", var_model, var_room, "sweep",
                                    "gate_sweep.json")
            if not os.path.exists(var_path):
                continue
            var_found = True
            var_data = _load(var_path) or {}
            var_out.append(f"{var_model} / {var_room}:")
            var_out.append(f"  calibrated gate: {var_data.get('calibrated_empty_threshold')} "
                           f"(balanced empty/non-empty {var_data.get('calibrated_empty_score')})")
            var_out.append(f"  stage2 {_num(var_data.get('peak_threshold')):.4f} - mass/person "
                           f"{_num(var_data.get('per_person_mass')):.3f}")
            var_out.append(f"  {'gate':20s} {'gated%':>7s} {'acc@0':>6s} {'exact':>7s} "
                           f"{'balanced':>9s} {'MAE':>7s} {'posErr':>7s}")
            for var_label, var_row in (var_data.get("rows") or {}).items():
                var_out.append(f"  {var_label:20s} {100 * _num(var_row.get('gated_fraction')):7.1f} "
                               f"{_num((var_row.get('per_class_accuracy') or {}).get(0)):6.3f} "
                               f"{_num(var_row.get('accuracy')):7.4f} "
                               f"{_num(var_row.get('balanced_accuracy')):9.4f} "
                               f"{_num(var_row.get('mae')):7.4f} "
                               f"{_num(_position_metric(var_row)):7.3f}")
            var_out.append("")
    if not var_found:
        var_out.append("  (no gate sweep yet: run the q1_gate cells)")
    var_out.append("")


def collect_matrix(var_out):
    """
    [description]
    Q3/Q4: backbone x head x fold from the recorded run JSONs. The head/backbone come from each run's
    hp_overrides, and each fold's metrics from its `per_env` block, so nothing is inferred from a path.
    """
    var_out.append("=" * 104)
    var_out.append("Q3/Q4 - did the backbones / the coord head help?")
    var_out.append("=" * 104)
    var_rows = {}
    for var_path in _run_jsons(os.path.join(OUT_ROOT, "q3_matrix"), "cross_domain"):
        var_data = _load(var_path)
        if not var_data:
            continue
        var_model = _model_of(var_data)
        var_backbone = _hp(var_data, "nn.backbone") or "default"
        var_per_env = var_data.get("per_env") or {}
        for var_room, var_metrics in var_per_env.items():
            if isinstance(var_metrics, dict):
                var_rows.setdefault((var_model, var_backbone), {})[var_room] = var_metrics
    if not var_rows:
        var_out.append("  (no matrix artifacts yet: run the q3 cells)")
        var_out.append("")
        return
    var_metrics = ("accuracy", "balanced_accuracy", "mae", "occupancy_f1")
    var_out.append(f"{'model':19s} {'backbone':15s} {'folds':>5s} {'posOSPA':>8s} {'const':>8s} "
                   f"{'exact':>7s} {'balanced':>9s} {'MAE':>7s} {'occF1':>7s}  per-fold posOSPA")
    var_out.append("-" * 116)
    for (var_model, var_backbone), var_by_room in sorted(var_rows.items()):
        var_mean = {}
        for var_key in var_metrics:
            var_values = [_num(_metric(var_by_room[var_room], var_key))
                          for var_room in var_by_room]
            var_values = [var_value for var_value in var_values if var_value == var_value]
            var_mean[var_key] = sum(var_values) / len(var_values) if var_values else float("nan")
        var_pos_values = [_num(_position_metric(var_by_room[var_room]))
                          for var_room in var_by_room]
        var_pos_values = [var_value for var_value in var_pos_values if var_value == var_value]
        var_mean['position_ospa_m'] = (sum(var_pos_values) / len(var_pos_values)
                                       if var_pos_values else float("nan"))
        var_const_values = [_num(_position_metric(var_by_room[var_room], var_constant=True))
                            for var_room in var_by_room]
        var_const_values = [var_value for var_value in var_const_values if var_value == var_value]
        var_mean['const_position_ospa_m'] = (sum(var_const_values) / len(var_const_values)
                                             if var_const_values else float("nan"))
        var_folds = " ".join(
            f"{var_room[:5]}:{_num(_position_metric(var_by_room[var_room])):.2f}"
            for var_room in ROOMS if var_room in var_by_room)
        var_out.append(f"{var_model:19s} {var_backbone:15s} {len(var_by_room):5d} "
                       f"{var_mean['position_ospa_m']:8.3f} {var_mean['const_position_ospa_m']:8.3f} "
                       f"{var_mean['accuracy']:7.4f} {var_mean['balanced_accuracy']:9.4f} "
                       f"{var_mean['mae']:7.4f} {var_mean['occupancy_f1']:7.4f}  {var_folds}")
    var_out.append("")
    var_out.append("  posOSPA vs const: a family/backbone that does not beat the constant baseline has")
    var_out.append("  not learned a transferable mapping, whatever its count metric says. The coords")
    var_out.append("  head reports no per-location readout, so its exact/balanced/MAE come from its")
    var_out.append("  query objectness and its occF1 is nan by construction. DEM differs from")
    var_out.append("  density_map only by its objective, so its Q4 row is the density-side reference")
    var_out.append("  against the coords head on the same fold/backbone.")
    var_out.append("")


def collect_count(var_out):
    """
    [description]
    Q6: the constant-count reference, the per-frame rule comparison, and the paired tests.
    """
    var_out.append("=" * 104)
    var_out.append("Q6 - can the model count, and is mass or peak more useful?")
    var_out.append("=" * 104)
    var_base_path = os.path.join(OUT_ROOT, "q6_count", "constant_baseline.json")
    var_base = {}
    if os.path.exists(var_base_path):
        var_base = _load(var_base_path) or {}
        var_out.append("Constant-count reference (no model, same frames):")
        var_out.append(f"  {'room':13s} {'n':>6s} {'k* (exact)':>11s} {'exact':>7s} "
                       f"{'k* (MAE)':>10s} {'MAE':>7s}")
        for var_room, var_row in (var_base.get("per_room") or {}).items():
            var_out.append(f"  {var_room:13s} {sum(var_row['true_frequency'].values()):6d} "
                           f"{var_row['best_exact_k']:>11d} {var_row['best_exact']:7.4f} "
                           f"{var_row['best_mae_k']:>10d} {var_row['best_mae']:7.4f}")
        var_pooled = var_base.get("pooled")
        if var_pooled:
            var_out.append(f"  {'POOLED':13s} {sum(var_pooled['true_frequency'].values()):6d} "
                           f"{var_pooled['best_exact_k']:>11d} {var_pooled['best_exact']:7.4f} "
                           f"{var_pooled['best_mae_k']:>10d} {var_pooled['best_mae']:7.4f}")
        var_out.append("")
    else:
        var_out.append("  (no constant-count reference yet: run the q6_baseline cell)")
        var_out.append("")

    var_printed = False
    for var_model in ("density_map", "density_map_dem"):
        var_cmp_path = os.path.join(OUT_ROOT, "q6_count", var_model, "compare.json")
        if not os.path.exists(var_cmp_path):
            var_out.append(f"  {var_model}: (no per-frame comparison yet: run q6_dump_"
                           f"{var_model}_* then q6_compare_{var_model})")
            var_out.append("")
            continue
        var_printed = True
        var_cmp = _load(var_cmp_path) or {}
        for var_entry in var_cmp.get("per_file") or []:
            var_out.append(f"{var_model} / {os.path.basename(var_entry['npz'])} "
                           f"({var_entry['frames']} frames)")
            var_out.append(f"  {'rule':9s} {'exact':>7s} {'balanced':>9s} {'MAE':>7s}")
            for var_rule, var_score in (var_entry.get("scores") or {}).items():
                var_out.append(f"  {var_rule:9s} {_num(var_score.get('exact')):7.4f} "
                               f"{_num(var_score.get('balanced')):9.4f} "
                               f"{_num(var_score.get('mae')):7.4f}")
            var_const = var_entry.get("constant") or {}
            var_out.append(f"  {'constant':9s} {_num(var_const.get('best_exact')):7.4f} {'':9s} "
                           f"{_num(var_const.get('best_mae')):7.4f}")
            for var_name, var_test in (var_entry.get("tests") or {}).items():
                var_out.append(f"  {var_name}: exact p="
                               f"{_num((var_test.get('exact') or {}).get('p_value')):.4g} "
                               f"(discordant {_num((var_test.get('exact') or {}).get('discordant')):.0f}) | "
                               f"dMAE {_num((var_test.get('mae') or {}).get('delta_mae')):+.4f} "
                               f"[{_num((var_test.get('mae') or {}).get('ci_low')):+.4f}, "
                               f"{_num((var_test.get('mae') or {}).get('ci_high')):+.4f}]")
            var_out.append("")
        var_pooled = var_cmp.get("pooled")
        if var_pooled:
            var_out.append(f"{var_model} POOLED ({var_pooled['frames']} frames)")
            var_out.append(f"  {'rule':9s} {'exact':>7s} {'balanced':>9s} {'MAE':>7s}")
            for var_rule, var_score in (var_pooled.get("scores") or {}).items():
                var_out.append(f"  {var_rule:9s} {_num(var_score.get('exact')):7.4f} "
                               f"{_num(var_score.get('balanced')):9.4f} "
                               f"{_num(var_score.get('mae')):7.4f}")
            var_const = var_pooled.get("constant") or {}
            var_out.append(f"  {'constant':9s} {_num(var_const.get('best_exact')):7.4f} {'':9s} "
                           f"{_num(var_const.get('best_mae')):7.4f}")
            for var_name, var_test in (var_pooled.get("tests") or {}).items():
                var_out.append(f"  {var_name}: exact p="
                               f"{_num((var_test.get('exact') or {}).get('p_value')):.4g} | "
                               f"dMAE {_num((var_test.get('mae') or {}).get('delta_mae')):+.4f} "
                               f"[{_num((var_test.get('mae') or {}).get('ci_low')):+.4f}, "
                               f"{_num((var_test.get('mae') or {}).get('ci_high')):+.4f}]")
            var_out.append("")

    var_out.append("density_map_coords - objectness count per frame (no mass/peak pair: it emits a "
                   "point set):")
    var_coords_found = False
    for var_room in ROOMS:
        var_path = os.path.join(OUT_ROOT, "q6_count", "density_map_coords",
                                f"frames_{var_room}.json")
        if not os.path.exists(var_path):
            continue
        var_coords_found = True
        var_meta = _load(var_path) or {}
        var_score = (var_meta.get("scores") or {}).get("peak") or {}
        var_const = var_meta.get("constant") or {}
        var_out.append(f"  {var_room:13s} count exact {_num(var_score.get('exact')):7.4f} "
                       f"balanced {_num(var_score.get('balanced')):7.4f} "
                       f"MAE {_num(var_score.get('mae')):7.4f} | constant exact "
                       f"{_num(var_const.get('best_exact')):7.4f} MAE "
                       f"{_num(var_const.get('best_mae')):7.4f}")
    if not var_coords_found:
        var_out.append("  (missing: run q6_dump_density_map_coords_*)")
    var_out.append("")

    var_out.append("resnet - scalar count head (resnet_count) per held-out room:")
    var_resnet_found = False
    for var_path in _run_jsons(os.path.join(OUT_ROOT, "q6_count", "resnet"), "cross_domain"):
        var_data = _load(var_path)
        if not var_data or var_data.get("model") != "resnet_count":
            continue
        var_resnet_found = True
        var_per_env = var_data.get("per_env") or {}
        for var_room, var_metrics in var_per_env.items():
            if not isinstance(var_metrics, dict):
                continue
            var_base_row = ((var_base.get("per_room") or {}).get(var_room) or {})
            var_out.append(f"  {var_room:13s} count exact "
                           f"{_num(_metric(var_metrics, 'accuracy')):7.4f} "
                           f"balanced {_num(_metric(var_metrics, 'balanced_accuracy')):7.4f} "
                           f"MAE {_num(_metric(var_metrics, 'mae')):7.4f} | constant exact "
                           f"{_num(var_base_row.get('best_exact')):7.4f} MAE "
                           f"{_num(var_base_row.get('best_mae')):7.4f}")
    if not var_resnet_found:
        var_out.append("  (missing: run q6_count_resnet_* cells)")
    var_out.append("")
    if not var_printed and not var_coords_found and not var_resnet_found:
        var_out.append("  (no Q6 artifacts yet)")

    var_out.append("mass vs peak is defined only for the density maps (density_map, density_map_dem):")
    var_out.append("the coords head's count is its query count and resnet_count emits one scalar.")
    var_out.append("")


def collect_localization(var_out):
    """
    [description]
    Q5: cross-domain single-/multi-user localization, diagnostics, and H-WILD holdouts.
    """
    var_out.append("=" * 104)
    var_out.append("Q5 - localization")
    var_out.append("=" * 104)
    for var_model in ("set", "density"):
        for var_backbone in ("default", "resnet1d"):
            var_candidates = []
            for var_path in glob.glob(os.path.join("output", "lor_all", "*.json")):
                var_data = _load(var_path) or {}
                if (var_data.get("model") == var_model
                        and var_data.get("backbone", "default") == var_backbone):
                    var_candidates.append((var_path, var_data))
            if not var_candidates:
                var_out.append(f"lor_all {var_model}/{var_backbone}: "
                               f"(missing: run q5_lor_all_{var_model}-{var_backbone})")
                continue
            _, var_data = max(var_candidates, key=lambda var_item: os.path.getmtime(var_item[0]))
            var_out.append(f"lor_all {var_model}/{var_backbone}: "
                           f"model {_num(var_data.get('avg_model_mean_error_m')):.3f} m "
                           f"vs constant {_num(var_data.get('avg_const_mean_error_m')):.3f} m")
            for var_fold, var_fold_data in (var_data.get("per_fold") or {}).items():
                var_out.append(f"  {str(var_fold):20s} "
                               f"setErr {_num(var_fold_data.get('avg_mean_error_m')):7.3f} "
                               f"const {_num(var_fold_data.get('avg_const_mean_error_m')):7.3f} "
                               f"countMAE {_num(var_fold_data.get('avg_count_mae')):6.3f} "
                               f"exactCnt {_num(var_fold_data.get('avg_exact_count_acc')):6.3f}")
    var_out.append("")
    var_out.append("Density-family cross-room localization (q3 matrix; the same folds Q3 scores):")
    var_density_rows = {}
    for var_path in _run_jsons(os.path.join(OUT_ROOT, "q3_matrix"), "cross_domain"):
        var_data = _load(var_path) or {}
        var_model = _model_of(var_data)
        if var_model not in DENSITY_MODELS:
            continue
        var_backbone = _hp(var_data, "nn.backbone") or "default"
        for var_room, var_metrics in (var_data.get("per_env") or {}).items():
            if isinstance(var_metrics, dict):
                var_density_rows[(var_model, var_backbone, var_room)] = var_metrics
    if not var_density_rows:
        var_out.append("  (missing: run the q3 density/DEM/coords cells)")
    for var_key in sorted(var_density_rows):
        var_metrics = var_density_rows[var_key]
        var_out.append(f"  {var_key[0]:19s} {var_key[1]:14s} {var_key[2]:13s} "
                       f"ospa {_num(_position_metric(var_metrics)):7.3f} m "
                       f"const {_num(_position_metric(var_metrics, var_constant=True)):7.3f} m "
                       f"count exact {_num(_metric(var_metrics, 'accuracy')):6.3f} "
                       f"MAE {_num(_metric(var_metrics, 'mae')):6.3f}")
    var_out.append("  H-WILD/anywhere are localizer-only: the density families need a room occupancy")
    var_out.append("  layout, so their Q5 evidence is the WiMANS leave-one-room-out matrix.")
    var_out.append("")
    var_localizer_by_pair = {}
    for var_path in _run_jsons(os.path.join(OUT_ROOT, "q5_localizer"), "cross_domain"):
        var_data = _load(var_path) or {}
        var_key = (var_data.get("train_profile") or var_data.get("train_dataset"),
                   var_data.get("test_profile") or var_data.get("test_dataset"),
                   var_data.get("backbone"), tuple(var_data.get("test_envs") or ()))
        var_localizer_by_pair[var_key] = var_data
    var_out.append("Single-target cross-domain pairs:")
    if not var_localizer_by_pair:
        var_out.append("  (missing: run q5_localizer_* cells)")
    for var_key in sorted(var_localizer_by_pair):
        var_data = var_localizer_by_pair[var_key]
        var_per_env = var_data.get("per_env") or {}
        var_errors = [_num(var_result.get("avg_mean_error_m"))
                      for var_result in var_per_env.values() if isinstance(var_result, dict)]
        var_constants = [_num(var_result.get("avg_const_mean_error_m"))
                         for var_result in var_per_env.values() if isinstance(var_result, dict)]
        var_errors = [var_value for var_value in var_errors if var_value == var_value]
        var_constants = [var_value for var_value in var_constants if var_value == var_value]
        var_mean_error = sum(var_errors) / len(var_errors) if var_errors else float("nan")
        var_mean_constant = (sum(var_constants) / len(var_constants)
                             if var_constants else float("nan"))
        var_out.append(f"  {var_key[0]} -> {var_key[1]} "
                       f"{','.join(var_key[3])} {var_data.get('backbone')}: {var_mean_error:.3f} m "
                       f"vs constant {var_mean_constant:.3f} m "
                       f"({len(var_errors)} target rooms)")
    var_out.append("")
    var_diag_files = _json_files(os.path.join(OUT_ROOT, "q5_localizer_diagnostics"))
    var_out.append("Single-room fit diagnostics:")
    if not var_diag_files:
        var_out.append("  (missing: run q5_diag_* cells)")
    for var_path in var_diag_files:
        var_data = _load(var_path) or {}
        var_confusion = var_data.get("position_confusion") or {}
        var_out.append(f"  {var_data.get('room')} {var_data.get('backbone')}: "
                       f"constant {_num(var_data.get('constant_mean_error_m')):.3f} m, "
                       f"centroid {_num(var_data.get('centroid_mean_error_m')):.3f} m, "
                       f"trained {_num(var_data.get('best_valid_mean_error_m')):.3f} m; "
                       f"untrained std {_num(var_data.get('untrained_output_std')):.5f}; "
                       f"centroid/trained position acc "
                       f"{_num(var_confusion.get('centroid_accuracy')):.3f}/"
                       f"{_num(var_confusion.get('trained_accuracy')):.3f}")
    var_out.append("")
    var_hwild_results = {}
    for var_path in glob.glob(os.path.join("output", "hwild", "*.json")):
        var_data = _load(var_path) or {}
        var_test_rooms = var_data.get("test_rooms") or []
        if len(var_test_rooms) == 1 and var_data.get("backbone") in ("that", "resnet1d"):
            var_hwild_results[(var_test_rooms[0], var_data["backbone"])] = (var_path, var_data)
    var_out.append(f"H-WILD reports: {len(var_hwild_results)}")
    for (var_room, var_backbone), (_, var_data) in sorted(var_hwild_results.items()):
        var_per_env = var_data.get("per_env") or {}
        var_mde = [_num(var_row.get("avg_mean_error_m")) for var_row in var_per_env.values()
                   if isinstance(var_row, dict)]
        var_const = [_num(var_row.get("avg_const_mean_error_m")) for var_row in var_per_env.values()
                     if isinstance(var_row, dict)]
        var_mde = [var_value for var_value in var_mde if var_value == var_value]
        var_const = [var_value for var_value in var_const if var_value == var_value]
        if not var_mde:
            continue
        var_out.append(f"  {var_room:12s} backbone {var_backbone:9s} "
                       f"MDE {sum(var_mde) / len(var_mde):.3f} m "
                       f"vs const {(sum(var_const) / len(var_const)) if var_const else float('nan'):.3f} m")
    var_out.append("")


def collect(var_args):
    """
    [description]
    : print every answer table and write them next to the manifest.
    """
    var_out = []
    var_manifest = read_manifest()
    var_ok = sum(1 for var_record in var_manifest.values() if var_record.get("ok"))
    var_out.append(f"manifest: {len(var_manifest)} cells attempted, {var_ok} ok  ({MANIFEST})")
    var_out.append("")
    var_out.extend(question_coverage(build_cells()))
    var_question = var_args.question
    if var_question in (None, "Q2"):
        collect_balance(var_out)
    if var_question in (None, "Q1"):
        collect_gate(var_out)
    if var_question in (None, "Q3/Q4"):
        collect_matrix(var_out)
    if var_question in (None, "Q6"):
        collect_count(var_out)
    if var_question in (None, "Q5"):
        collect_localization(var_out)
    var_text = "\n".join(var_out)
    print(var_text)
    os.makedirs(OUT_ROOT, exist_ok=True)
    var_name = ("answers.txt" if not var_question
                else f"answers_{var_question.replace('/', '_')}.txt")
    var_path = os.path.join(OUT_ROOT, var_name)
    with open(var_path, "w") as var_file:
        var_file.write(var_text + "\n")
    print(f"\nWrote {var_path}")


# -------------------------------------------------------------------------------------------- #
# ------------------------------------------- listing -------------------------------------- #
# -------------------------------------------------------------------------------------------- #

def list_cells(var_cells):
    """
    [description]
    : the array index, the cell, the knob it isolates and the questions it answers.
    """
    print(f"{'idx':>3s} {'cell':52s} {'questions':16s} {'knob':52s}")
    print("-" * 126)
    for var_idx, var_cell in enumerate(var_cells):
        print(f"{var_idx:3d} {var_cell['name']:52s} {','.join(var_cell['questions']):16s} "
              f"{var_cell['knob'][:52]:52s}")
    print(f"\n{len(var_cells)} cells -> sbatch --array=0-{len(var_cells) - 1} "
          f"scripts/run_questions.sh [Q1|Q2|Q3/Q4|Q5|Q6]")
    var_counts = {}
    for var_cell in var_cells:
        var_counts[var_cell["kind"]] = var_counts.get(var_cell["kind"], 0) + 1
    print("kinds: " + ", ".join(f"{var_kind}={var_count}" for var_kind, var_count in sorted(var_counts.items())))
    print("")
    for var_line in question_coverage(build_cells()):
        print(var_line)


def parse_args():
    """
    [description]
    : CLI. The axes that change cost are explicit so a smoke test and a full run use the same code.
    """
    var_parser = argparse.ArgumentParser(description=__doc__.splitlines()[1] if __doc__ else None)
    var_group = var_parser.add_mutually_exclusive_group()
    var_group.add_argument("--list", action="store_true")
    var_group.add_argument("--preflight", action="store_true")
    var_group.add_argument("--run", type=int, metavar="IDX")
    var_group.add_argument("--run-all", action="store_true", help="run every selected cell in order")
    var_group.add_argument("--collect", action="store_true")
    var_group.add_argument("--status", action="store_true")
    var_parser.add_argument("--question", choices=("Q1", "Q2", "Q3/Q4", "Q5", "Q6"),
                            default=None,
                            help="limit this operation to one question (Q3/Q4 are paired)")
    var_parser.add_argument("--repeat", default=5, type=int, help="Q2 repeats per arm (default 5)")
    var_parser.add_argument("--epochs", default=100, type=int, help="Q1/Q2 epochs (default 100)")
    var_parser.add_argument("--matrix_repeat", default=3, type=int, help="Q3/Q4 repeats (default 3)")
    var_parser.add_argument("--matrix_epochs", default=70, type=int, help="Q3/Q4 epochs (default 70)")
    var_parser.add_argument("--lor_epochs", default=20, type=int, help="Q5 pooled epochs (default 20)")
    var_parser.add_argument("--lor_repeat", default=2, type=int, help="Q5 pooled repeats (default 2)")
    var_parser.add_argument("--lor_max_per_room", default=200, type=int)
    var_parser.add_argument("--hwild_epochs", default=60, type=int)
    var_parser.add_argument("--hwild_repeat", default=3, type=int)
    var_args = var_parser.parse_args()
    var_has_action = (var_args.list or var_args.preflight or var_args.run is not None
                      or var_args.run_all or var_args.collect or var_args.status)
    if not var_has_action:
        var_parser.error("one of --list, --preflight, --run, --run-all, --collect, --status "
                         "is required")
    return var_args


def main():
    """
    [description]
    : dispatch.
    """
    var_args = parse_args()
    var_cells = build_cells(var_repeat=var_args.repeat, var_epochs=var_args.epochs,
                            var_matrix_repeat=var_args.matrix_repeat,
                            var_matrix_epochs=var_args.matrix_epochs,
                            var_lor_epochs=var_args.lor_epochs, var_lor_repeat=var_args.lor_repeat,
                            var_lor_max=var_args.lor_max_per_room,
                            var_hwild_epochs=var_args.hwild_epochs,
                            var_hwild_repeat=var_args.hwild_repeat)
    if var_args.question:
        var_tags = {"Q3/Q4": {"Q3", "Q4"}}
        var_accepted = var_tags.get(var_args.question, {var_args.question})
        var_cells = [var_cell for var_cell in var_cells
                     if var_accepted.intersection(var_cell["questions"])]
    if var_args.list:
        list_cells(var_cells)
        return
    if var_args.preflight:
        preflight(var_cells)
        return
    if var_args.status:
        var_manifest = read_manifest()
        print(f"{'cell':34s} {'ok':5s} {'finished':20s} checkpoint")
        print("-" * 100)
        for var_cell in var_cells:
            var_record = var_manifest.get(var_cell["name"], {})
            print(f"{var_cell['name']:34s} {var_record.get('ok', '-')!s:5s} "
                  f"{var_record.get('finished', '-')!s:20s} "
                  f"{var_record.get('checkpoint') or '-'}")
        return
    if var_args.collect:
        collect(var_args)
        return
    if not var_cells:
        raise SystemExit("no cells selected" + (f" for question {var_args.question}"
                                                if var_args.question else ""))
    if var_args.run_all:
        var_failed = 0
        for var_cell in var_cells:
            var_failed += int(run_cell(var_cell) != 0)
        sys.exit(1 if var_failed else 0)
    if 0 <= var_args.run < len(var_cells):
        sys.exit(run_cell(var_cells[var_args.run]))
    raise SystemExit(f"--run {var_args.run} is out of range (0..{len(var_cells) - 1})")


if __name__ == "__main__":
    main()
