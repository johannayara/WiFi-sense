"""
[file]          diagnose_count_fit.py
[description]   Answer "is the count head failing to learn, or is the CSI uninformative about how
                many people are in the room?" for one room, without a full count run.

                Loads the room with the same loader the count runners use, splits it once with a
                fixed seed, and prints the count MAE of:

                  constant mean    always predict the training mean count
                  best fixed       the best single integer count on the training split
                  centroid         nearest per-count centroid of the per-window mean CSI (the
                                   trivial signal baseline a network must beat)
                  <model>          the actual scalar count head, briefly trained end to end

                It also prints the standard deviation of the untrained head's output across
                windows: if that is ~0 the backbone is input-invariant before any training, and
                training can then only learn a constant.

                The final table breaks the held-out frames down by true count, so a model that gets
                the empty room right but cannot count the occupied ones is visible immediately.

                A "<room><suffix>" room name (e.g. meeting_room_synth) turns the simulated source on
                by itself, so nothing else is needed to diagnose the synthetic set.

                Example:
                    python scripts/test_scripts/diagnose_count_fit.py \
                        --room meeting_room --model resnet_count --steps 600
                    python scripts/test_scripts/diagnose_count_fit.py \
                        --room meeting_room --model amar_count --steps 600
"""
#
##

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from configs.preset import preset
from src.data.csi_preprocess import fit_room_stats, preprocess_csi, resolve_preprocess_config
from src.data.unified_rooms import load_wimans_room, wimans_room_names
from src.models.AMAR_WO_RVQ import AMARCountRegressor
from src.models.resnet_count import ResNet1DCountRegressor
from src.train import get_cosine_schedule_with_warmup
from src.utils import select_device
from src.utils_density import count_metrics

#
##


def parse_args():
    """
    [description]
    : command line arguments for the count fit diagnostic
    """
    var_args = argparse.ArgumentParser()
    var_args.add_argument("--room", default="meeting_room", type=str,
                          help="a key of wimans_room_names()")
    var_args.add_argument("--model", default="resnet_count",
                          choices=("resnet_count", "amar_count"),
                          help="scalar count head to train")
    var_args.add_argument("--features", default="avg", choices=("avg", "full"),
                          help="loader antenna layout: 'avg' is 90 features (H-WILD compatible), "
                               "'full' is 270 (WiMANS-only)")
    var_args.add_argument("--synth", action="store_true",
                          help="force preset['data']['synth_wimans'] on. A '<room><suffix>' --room "
                               "enables it by itself, so this is normally unnecessary")
    var_args.add_argument("--max_samples", default=None, type=int)
    var_args.add_argument("--steps", default=400, type=int, help="gradient steps")
    var_args.add_argument("--lr", default=1e-3, type=float)
    var_args.add_argument("--batch_size", default=32, type=int)
    var_args.add_argument("--valid_frac", default=0.2, type=float)
    var_args.add_argument("--seed", default=39, type=int)
    var_args.add_argument("--grad_clip", default=1.0, type=float,
                          help="clip the global gradient norm each step (0 = off)")
    var_args.add_argument("--ema_decay", default=0.999, type=float,
                          help="decay of the weight EMA evaluated alongside the raw weights (0 = off)")
    var_args.add_argument("--schedule", default="cosine", choices=("cosine", "none"),
                          help="'cosine' mirrors the count runner's warmup+cosine LR; 'none' keeps "
                               "the LR flat")
    var_args.add_argument("--warmup_frac", default=0.05, type=float,
                          help="fraction of --steps spent warming the LR up under 'cosine'")
    var_args.add_argument("--eval_every", default=None, type=int,
                          help="steps between validation evaluations (default: steps // 10)")
    var_args.add_argument("--out", default=None, type=str, help="optional JSON report path")
    #
    return var_args.parse_args()


def enable_synth_for_room(var_room):
    """
    [description]
    : the loader selects the source from the room name; a '<base><suffix>' name also turns the
      simulated source on in the preset, as the other diagnostics do.
    """
    var_synth = preset["data"]["synth_wimans"]
    if var_room.endswith(var_synth.get("suffix", "_synth")):
        var_synth["enabled"] = True


def load_count_room(var_args):
    """
    [description]
    : load one room as (X, integer count). Unlike the localizer loader this keeps every frame,
      including empty rooms and multi-user frames, because count is defined for all of them.
    : return: (X raw (N, length, features) float32, count (N,) int64, lengths (N,) int64)
    """
    var_x, _, var_mask, var_lengths = load_wimans_room(
        var_args.room, var_max_samples=var_args.max_samples,
        var_length=preset["hwild"]["window"], var_antennas=var_args.features,
        var_skip_preprocess=True, var_return_lengths=True)
    var_count = np.rint(np.asarray(var_mask, dtype=np.float64).sum(axis=1)).astype(np.int64)
    return var_x, var_count, var_lengths


def fixed_baselines(var_train_count):
    """
    [description]
    : two trivial count predictors: the training mean (continuous) and the single integer count with
      the lowest training MAE.
    : return: (mean_count, best_fixed_count)
    """
    var_train_count = np.asarray(var_train_count, dtype=np.float64)
    var_candidates = range(int(var_train_count.max()) + 1)
    var_best = min(var_candidates,
                   key=lambda var_k: float(np.abs(var_train_count - var_k).mean()))
    return float(var_train_count.mean()), int(var_best)


def centroid_predict(var_x, var_count, var_train, var_index):
    """
    [description]
    : predicted counts of a nearest-per-count-centroid rule. Each training sample votes on the
      centroid of its count in the per-window z-scored time-mean CSI; a query sample takes the count
      of its nearest centroid.
    : return: (len(var_index),) int64 predicted counts
    """
    var_feat = var_x.mean(axis=1).astype(np.float64)
    var_feat = ((var_feat - var_feat.mean(axis=1, keepdims=True))
                / (var_feat.std(axis=1, keepdims=True) + 1e-6))
    var_centroids, var_counts = [], []
    for var_label in sorted(set(var_count[var_train].tolist())):
        var_mask = var_count[var_train] == var_label
        var_centroids.append(var_feat[var_train][var_mask].mean(axis=0))
        var_counts.append(var_label)
    var_centroids = np.stack(var_centroids)
    var_counts = np.asarray(var_counts, dtype=np.int64)
    var_dist = ((var_feat[var_index][:, None, :] - var_centroids[None]) ** 2).sum(axis=2)
    return var_counts[var_dist.argmin(axis=1)]


def build_model(var_model_name, var_x_shape):
    """Build the selected scalar count head with the runner's own architecture settings."""
    if var_model_name == "resnet_count":
        return ResNet1DCountRegressor(var_x_shape)
    return AMARCountRegressor(
        var_x_shape, features_dim=preset["nn"]["d_embedding"],
        embedding_time_dim=preset["nn"]["token_length"],
        num_decoder_layers=preset["nn"]["num_decoder_layers"],
        temp_cross=preset["nn"]["cross_attention_temp"],
        n_attention_heads=preset["nn"]["n_attention_heads"],
        query_dropout_rate=preset["nn"]["query_dropout_rate"])


def predict(model, var_x, var_index):
    """Run the head on the selected rows and return continuous predictions."""
    model.eval()
    with torch.no_grad():
        return model(var_x[var_index]).detach().cpu().numpy().reshape(-1)


def evaluate(model, var_x, var_y, var_index):
    """Mean absolute count error on the selected rows."""
    var_pred = predict(model, var_x, var_index)
    return float(np.abs(var_pred - var_y[var_index].detach().cpu().numpy()).mean())


def print_count_table(var_true, var_pred, var_num_classes):
    """
    [description]
    : per-true-count breakdown: support, mean prediction, MAE and exact-count accuracy. This is the
      count analogue of the localizer's per-position confusion table.
    """
    print(f"  {'true':>5s} {'n':>5s} {'mean pred':>10s} {'MAE':>8s} {'exact':>8s}")
    for var_class in range(var_num_classes):
        var_sel = var_true == var_class
        if not np.any(var_sel):
            continue
        var_pred_class = var_pred[var_sel]
        print(f"  {var_class:5d} {int(var_sel.sum()):5d} {var_pred_class.mean():10.3f} "
              f"{np.abs(var_pred_class - var_class).mean():8.3f} "
              f"{(np.rint(var_pred_class) == var_class).mean():8.3f}")


def run():
    """
    [description]
    : run the count fit diagnostic
    """
    var_args = parse_args()
    if var_args.synth:
        preset["data"]["synth_wimans"]["enabled"] = True
    enable_synth_for_room(var_args.room)
    if var_args.room not in wimans_room_names():
        raise ValueError(f"unknown room {var_args.room!r}; expected one of {wimans_room_names()}")

    var_x, var_count, var_lengths = load_count_room(var_args)
    var_num_classes = max(6, int(var_count.max()) + 1)
    print(f"{var_args.room}: X {tuple(var_x.shape)} | "
          f"counts {int(var_count.min())}..{int(var_count.max())} | "
          f"mean {var_count.mean():.2f} | empty {np.mean(var_count == 0):.3f}")

    var_order = np.random.RandomState(var_args.seed).permutation(len(var_x))
    var_nvalid = max(1, int(round(var_args.valid_frac * len(var_x))))
    var_valid, var_train = np.sort(var_order[:var_nvalid]), np.sort(var_order[var_nvalid:])

    # Preprocess only after the split. per_room_zscore fits its statistic on the training rows and
    # applies that statistic to every split; fitting on the whole room would leak validation rows.
    var_room_stats = None
    if resolve_preprocess_config()["per_room_zscore"]:
        var_room_stats = fit_room_stats(var_x[var_train], var_lengths[var_train])
    var_x = preprocess_csi(var_x, var_lengths, var_room_stats=var_room_stats)

    var_mean_count, var_best_fixed = fixed_baselines(var_count[var_train])
    var_mean_mae = float(np.abs(var_count[var_valid] - var_mean_count).mean())
    var_fixed_mae = float(np.abs(var_count[var_valid] - var_best_fixed).mean())
    var_centroid_pred = centroid_predict(var_x, var_count, var_train, var_valid)
    var_centroid_mae = float(np.abs(var_count[var_valid] - var_centroid_pred).mean())
    print(f"constant mean baseline : {var_mean_mae:.3f} (mean {var_mean_count:.2f})")
    print(f"best fixed baseline    : {var_fixed_mae:.3f} (count {var_best_fixed})")
    print(f"centroid baseline      : {var_centroid_mae:.3f}")

    var_device = select_device()
    torch.manual_seed(var_args.seed)
    var_model = build_model(var_args.model, var_x.shape[1:]).to(var_device)

    var_xt = torch.from_numpy(var_x).to(var_device)
    var_yt = torch.from_numpy(var_count.astype(np.float32)).to(var_device)
    var_train_t = torch.from_numpy(var_train.astype(np.int64)).to(var_device)
    var_valid_t = torch.from_numpy(var_valid.astype(np.int64)).to(var_device)

    var_model.eval()
    with torch.no_grad():
        var_out = var_model(var_xt[:var_nvalid]).cpu().numpy().reshape(-1)
    var_spread = float(var_out.std())
    var_input_dependence = bool(var_spread > 1e-4)
    print(f"untrained output std   : {var_spread:.5f}  (input dependence: "
          f"{'present' if var_input_dependence else 'NONE - backbone is input-invariant'})")

    var_model.train()
    var_opt = torch.optim.Adam(var_model.parameters(), lr=var_args.lr)
    var_batch = min(var_args.batch_size, len(var_train))
    var_eval_every = var_args.eval_every or max(1, var_args.steps // 10)
    var_scheduler = None
    if var_args.schedule == "cosine":
        var_scheduler = get_cosine_schedule_with_warmup(
            var_opt, num_warmup_steps=max(1, int(var_args.warmup_frac * var_args.steps)),
            num_training_steps=var_args.steps,
            min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"])
    var_ema_model = None
    if var_args.ema_decay and var_args.ema_decay > 0:
        var_ema_model = copy.deepcopy(var_model)
        for var_p in var_ema_model.parameters():
            var_p.requires_grad_(False)
    var_best_valid, var_best_step, var_best_state = float("inf"), 0, None
    var_start = time.time()
    for var_step in range(var_args.steps):
        var_idx = torch.randint(len(var_train), (var_batch,), device=var_device)
        var_loss = torch.nn.functional.smooth_l1_loss(var_model(var_xt[var_train_t][var_idx]),
                                                      var_yt[var_train_t][var_idx])
        var_opt.zero_grad()
        var_loss.backward()
        if var_args.grad_clip and var_args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(var_model.parameters(), var_args.grad_clip)
        var_opt.step()
        if var_scheduler is not None:
            var_scheduler.step()
        if var_ema_model is not None:
            with torch.no_grad():
                for var_ema_p, var_p in zip(var_ema_model.parameters(), var_model.parameters()):
                    var_ema_p.mul_(var_args.ema_decay).add_(var_p, alpha=1.0 - var_args.ema_decay)
                for var_ema_b, var_b in zip(var_ema_model.buffers(), var_model.buffers()):
                    var_ema_b.copy_(var_b)
        if var_step % var_eval_every == 0 or var_step == var_args.steps - 1:
            var_train_mae = evaluate(var_model, var_xt, var_yt, var_train_t)
            var_valid_mae = evaluate(var_model, var_xt, var_yt, var_valid_t)
            if var_valid_mae < var_best_valid:
                var_best_valid, var_best_step = var_valid_mae, var_step
                var_best_state = copy.deepcopy(var_model.state_dict())
            var_ema_note = ""
            if var_ema_model is not None:
                var_ema_note = f"  ema {evaluate(var_ema_model, var_xt, var_yt, var_valid_t):.3f}"
            print(f"  step {var_step:4d}  loss {var_loss.item():.4f}  "
                  f"train {var_train_mae:.3f}  valid {var_valid_mae:.3f}{var_ema_note}")
            var_model.train()
    var_last_valid = evaluate(var_model, var_xt, var_yt, var_valid_t)
    var_ema_valid = (evaluate(var_ema_model, var_xt, var_yt, var_valid_t)
                     if var_ema_model is not None else None)
    if var_best_state is not None:
        var_model.load_state_dict(var_best_state)
    print(f"trained {var_args.model} for {var_args.steps} steps ({time.time() - var_start:.1f}s) "
          f"on {len(var_train)} train / {len(var_valid)} valid windows")
    print(f"valid: best {var_best_valid:.3f} @ step {var_best_step} | last {var_last_valid:.3f}"
          + (f" | weight-EMA {var_ema_valid:.3f}" if var_ema_valid is not None else ""))

    var_valid_pred = predict(var_model, var_xt, var_valid_t)
    var_valid_true = var_count[var_valid].astype(np.float64)
    print(f"\nper-count breakdown on {len(var_valid)} held-out windows "
          f"(continuous MAE, rounded exact):")
    print_count_table(var_valid_true.astype(np.int64), var_valid_pred, var_num_classes)
    var_scores = count_metrics(
        np.rint(var_valid_true).astype(int), np.rint(var_valid_pred).astype(int),
        var_num_classes=var_num_classes)
    ## count_metrics computes MAE on rounded counts; keep the continuous MAE as the diagnostic
    ## criterion so the number matches the validation curve above.
    var_scores["mae"] = var_best_valid
    print(f"\ntrained count           : exact {var_scores['accuracy']:.3f}  "
          f"balanced {var_scores['balanced_accuracy']:.3f}  MAE {var_best_valid:.3f}")
    var_feasible = bool(var_best_valid < min(var_mean_mae, var_fixed_mae, var_centroid_mae)
                        and var_input_dependence)
    print(f"feasible                : {'PASS' if var_feasible else 'FAIL'} "
          f"(trained beats every trivial baseline and the head reads the input)")
    if not var_feasible:
        print("  the head is not beating the trivial count predictors; do not spend a search on it")

    var_out_path = (var_args.out or os.path.join(
        "output", "count_diagnostics", f"{var_args.room}_{var_args.model}.json"))
    os.makedirs(os.path.dirname(var_out_path) or ".", exist_ok=True)
    var_result = {
        "room": var_args.room,
        "model": var_args.model,
        "features": var_args.features,
        "train_samples": int(len(var_train)),
        "valid_samples": int(len(var_valid)),
        "count_min": int(var_count.min()),
        "count_max": int(var_count.max()),
        "count_mean": float(var_count.mean()),
        "empty_fraction": float(np.mean(var_count == 0)),
        "constant_mean": var_mean_count,
        "constant_mean_mae": var_mean_mae,
        "best_fixed_count": var_best_fixed,
        "best_fixed_mae": var_fixed_mae,
        "centroid_mae": var_centroid_mae,
        "untrained_output_std": var_spread,
        "input_dependence": var_input_dependence,
        "best_valid_mae": float(var_best_valid),
        "best_step": int(var_best_step),
        "last_valid_mae": float(var_last_valid),
        "ema_valid_mae": (float(var_ema_valid) if var_ema_valid is not None else None),
        "exact_accuracy": var_scores["accuracy"],
        "balanced_accuracy": var_scores["balanced_accuracy"],
        "per_class_accuracy": var_scores["per_class_accuracy"],
        "feasible": var_feasible,
    }
    with open(var_out_path, "w") as var_file:
        json.dump(var_result, var_file, indent=2)
    print(f"diagnostic JSON        : {var_out_path}")


if __name__ == "__main__":
    #
    var_start = time.time()
    run()
    print("Total time: %s seconds" % (time.time() - var_start))
