"""
[file]          room_localization.py
[description]   Room-agnostic single-target (x, y) localization from CSI, over any set of rooms.

                The CSI backbone (THAT, the encoder the WiMANS models use) feeds a small regression
                head that outputs one normalized position per window. Every room is expressed in the
                one centered shared TX frame ([-16, 16] m on both axes) so one model trained on some
                rooms predicts normalized coordinates that denormalize to metres from the transmitter
                in any room.

                A direct regression head is used rather than the WiMANS density head: reusing
                DensityMapNet for continuous single-target localization collapses to the marginal map
                (the predicted position barely moves across windows, and the model does not beat a
                constant-position baseline even on a room it was trained on). Regressing the position
                directly uses the CSI and beats that baseline.

                The leave-one-room-out runner trains on N rooms and evaluates on a held-out room. Its
                model selection and the reported error are in meters, using each room's physical span,
                so rooms of different sizes are compared on equal footing. Every report also carries a
                constant-position baseline (the mean training-room position), the reference a
                room-agnostic model must beat to show a transferable CSI-to-position mapping.
"""

import copy
import gc
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import wandb
from configs.preset import preset
from src.models.bce_that import THAT
from src.models.resnet1d import ResNet1DLocalizer
from src.train import augment_csi, get_cosine_schedule_with_warmup
from src.utils import (
    join_envs,
    select_device,
    visualize_location_position_scatter,
    visualize_room_grid_performance,
)


class RoomLocalizer(nn.Module):
    """
    [description]
    : CSI THAT backbone + a regression head that predicts the normalized (x, y) position of the target
      person from one CSI window. The backbone is THAT, shared with the WiMANS models; the head is a
      small MLP. The output is in the centered shared TX [0, 1]^2 frame.
    """
    def __init__(self, var_x_shape, embedding_dim=100, hidden_dim=None, dropout=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = preset["hwild"].get("head_hidden", 128)
        if dropout is None:
            dropout = preset["hwild"].get("head_dropout", 0.2)
        self.backbone = THAT(var_x_shape, [embedding_dim])
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        """
        [return]
        : xy: (batch, 2) predicted normalized position in the centered shared TX [0, 1]^2 frame
        """
        return self.head(self.backbone(x))

LOCALIZERS = {"that": RoomLocalizer, "resnet1d": ResNet1DLocalizer}


def localizer_class(var_backbone):
    """
    [description]
    : the localizer a --backbone value selects. Both classes are complete models (a CSI backbone plus
      its own regression head) that share only the (batch, time, features) -> (batch, 2) contract, so
      nothing in a runner changes with the choice.
    : var_backbone: "that" | "resnet1d", or the class name a checkpoint records
    : return: the nn.Module class to build
    """
    
    var_found = LOCALIZERS.get(var_backbone)
    if var_found is None:
        var_found = next((var_cls for var_cls in LOCALIZERS.values()
                          if var_cls.__name__ == var_backbone), None)
    if var_found is None:
        raise ValueError(f"unknown backbone {var_backbone!r}; choose from {sorted(LOCALIZERS)}")
    return var_found


def _grid_cell_index(var_xy, var_grid):
    """
    [description]
    : index of the var_grid x var_grid cell each normalized (x, y) falls in, using the same cell
      convention as visualize_room_grid_performance (row from y, column from x, clipped to the frame),
      so the occupancy metric and the per-location figures read the same grid.
    : var_xy: (N, 2) normalized positions in a [0, 1]^2 frame
    : return: (N,) int cell index in [0, var_grid ** 2)
    """
    var_xy = np.asarray(var_xy, dtype=np.float64).reshape(-1, 2)
    var_row = np.clip((var_xy[:, 1] * var_grid).astype(int), 0, var_grid - 1)
    var_col = np.clip((var_xy[:, 0] * var_grid).astype(int), 0, var_grid - 1)
    return var_row * var_grid + var_col


def localization_metrics(var_pred_xy, var_true_xy, var_span, var_grid=None):
    """
    [description]
    : Euclidean localization error between predicted and true normalized positions, in meters, plus a
      coarse occupancy accuracy. The centered shared TX [0, 1]^2 frame is split into var_grid x
      var_grid cells
      (the same cells the per-location figures use) and occupancy_accuracy is the fraction of frames
      whose predicted position lands in the same cell as the ground truth. On this single-target task
      every frame has exactly one occupied cell, so the per-location occupancy F1 coincides with the
      accuracy and is not reported separately.
    : var_pred_xy / var_true_xy: (N, 2) normalized positions
    : var_span: (x_span, y_span) in meters, or an (N, 2) per-sample array when the set mixes rooms
    : var_grid: grid resolution; defaults to preset["viz"]["grid"]
    : return: dict of mean / RMSE / median error in meters, the mean normalized error and the
      grid-cell occupancy accuracy
    """
    var_delta = (np.asarray(var_pred_xy, dtype=np.float64) - np.asarray(var_true_xy, dtype=np.float64))
    var_span = np.asarray(var_span, dtype=np.float64)
    var_delta_m = var_delta * var_span
    var_dist = np.sqrt((var_delta_m ** 2).sum(axis=1))
    if var_grid is None:
        var_grid = preset["viz"]["grid"]
    var_occ_acc = float(np.mean(_grid_cell_index(var_pred_xy, var_grid)
                                == _grid_cell_index(var_true_xy, var_grid)))
    return {
        "mean_error_m": float(var_dist.mean()),
        "ospa_m": float(var_dist.mean()),
        "rmse_m": float(np.sqrt((var_dist ** 2).mean())),
        "median_error_m": float(np.median(var_dist)),
        "mean_error_norm": float(np.sqrt((var_delta ** 2).sum(axis=1)).mean()),
        "occupancy_accuracy": var_occ_acc,
    }


def _resolve_spans(var_rooms, var_spans):
    """
    [description]
    : (x_span, y_span) in meters used to decode centered [0,1]^2 positions. Defaults to the shared
      centered TX frame span.
    """
    if var_spans is not None:
        return var_spans
    from src.data.localization_frame import TX_FRAME_SPAN_M
    return {var_room: TX_FRAME_SPAN_M for var_room in var_rooms}


def _resolve_bounds(var_rooms, var_bounds):
    """
    [description]
    : (x_min, x_max, y_min, y_max) in meters used to decode centered [0,1]^2 positions. Defaults to
      the shared centered TX frame bounds.
    """
    if var_bounds is not None:
        return var_bounds
    from src.data.localization_frame import TX_FRAME_BOUNDS_M
    return {var_room: TX_FRAME_BOUNDS_M for var_room in var_rooms}


def _plot_curves(var_history, var_save_dir, var_tag="training"):
    """
    [description]
    : rewrite the training/validation loss and validation localization-error curves after an epoch.
    """
    matplotlib.use("Agg")
    
    os.makedirs(str(var_save_dir), exist_ok=True)
    var_fig, var_axes = plt.subplots(1, 2, figsize=(11, 4))
    var_axes[0].plot(var_history["epoch"], var_history["train_loss"], label="train")
    var_axes[0].plot(var_history["epoch"], var_history["valid_loss"], label="valid")
    var_axes[0].set_xlabel("epoch"); var_axes[0].set_ylabel("Huber loss"); var_axes[0].legend()
    var_axes[1].plot(var_history["epoch"], var_history["valid_error_m"], label="valid mean error (m)")
    var_axes[1].plot(var_history["epoch"], var_history["valid_error_m_smoothed"], label="smoothed")
    var_axes[1].set_xlabel("epoch"); var_axes[1].set_ylabel("error (m)"); var_axes[1].legend()
    var_fig.suptitle(f"{var_tag} - room localization")
    var_fig.tight_layout(rect=[0, 0, 1, 0.95])
    var_path = os.path.join(str(var_save_dir), f"{var_tag}_curves.png")
    var_fig.savefig(var_path, dpi=110)
    plt.close(var_fig)
    return var_path


def train_room_localizer(model, optimizer, data_train_set, data_valid_set, var_batch_size, var_epochs,
                         device, var_span_bank, patience=60, var_save_dir=None, var_tag="training"):
    """
    [description]
    : train the localizer. The objective is the Huber loss between the predicted and true normalized
      positions; model selection tracks the EMA-smoothed validation mean error in meters, so the
      checkpoint is the best localizer, not the best fit to the training rooms.
    : data_train_set / data_valid_set: TensorDataset of (CSI window, normalized xy, room index). The
      room index selects the sample's physical span from var_span_bank for the validation error.
    : var_span_bank: tensor (num_rooms, 2) of (x_span, y_span) in meters, one row per training room
    : return: (best state dict, history dict)
    """
    var_train_loader = DataLoader(data_train_set, var_batch_size, shuffle=True, pin_memory=True)
    var_valid_loader = DataLoader(data_valid_set, len(data_valid_set))
    var_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=preset["nn"]["scheduler"]["num_warmup_epochs"] * len(var_train_loader),
        num_training_steps=var_epochs * len(var_train_loader),
        min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"])
    
    # stabilisation (see preset["hwild"]): clip the step, and optionally keep a weight EMA that is
    # used when it scores better on the validation split than the best raw checkpoint
    var_grad_clip = float(preset["hwild"].get("grad_clip", 0.0) or 0.0)
    var_ema_decay = float(preset["hwild"].get("ema_decay", 0.0) or 0.0)
    var_ema_model = copy.deepcopy(model).eval() if var_ema_decay > 0 else None
    if var_ema_model is not None:
        for var_ema_p in var_ema_model.parameters():
            var_ema_p.requires_grad_(False)
    var_history = {var_key: [] for var_key in (
        "epoch", "train_loss", "valid_loss", "valid_error_m", "valid_error_m_smoothed",
        "valid_ospa_m", "valid_ospa_m_smoothed", "learning_rate")}
    var_best_score, var_best_weight, var_epoch_saved, var_counter = np.inf, None, 0, 0
    var_ema_error, var_ema_ospa, var_ema_decay_metric = None, None, 0.3
    for var_epoch in range(var_epochs):
        var_time = time.time()
        model.train()
        var_loss_sum, var_batches = 0.0, 0
        for var_batch in var_train_loader:
            var_x, var_xy = var_batch[0].to(device), var_batch[1].to(device)
            var_x = augment_csi(var_x)
            var_loss = F.smooth_l1_loss(model(var_x), var_xy)
            optimizer.zero_grad()
            var_loss.backward()
            if var_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), var_grad_clip)
            optimizer.step()
            var_scheduler.step()
            if var_ema_model is not None:
                with torch.no_grad():
                    for var_ema_p, var_p in zip(var_ema_model.parameters(), model.parameters()):
                        var_ema_p.mul_(var_ema_decay).add_(var_p, alpha=1.0 - var_ema_decay)
                    for var_ema_b, var_b in zip(var_ema_model.buffers(), model.buffers()):
                        var_ema_b.copy_(var_b)
            var_loss_sum += float(var_loss.detach())
            var_batches += 1
        var_train_loss = var_loss_sum / max(1, var_batches)
        model.eval()
        with torch.no_grad():
            var_valid_batch = next(iter(var_valid_loader))
            var_valid_x, var_valid_xy = var_valid_batch[0].to(device), var_valid_batch[1].to(device)
            var_valid_loss = float(F.smooth_l1_loss(model(var_valid_x), var_valid_xy).detach())
            var_pred_xy = model(var_valid_x).cpu().numpy()
        var_span = var_span_bank[var_valid_batch[2]].numpy()
        var_metrics = localization_metrics(var_pred_xy, var_valid_xy.cpu().numpy(), var_span)
        var_ema_error = (var_metrics["mean_error_m"] if var_ema_error is None
                         else var_ema_decay_metric * var_metrics["mean_error_m"]
                         + (1 - var_ema_decay_metric) * var_ema_error)
        var_ema_ospa = (var_metrics["ospa_m"] if var_ema_ospa is None
                        else var_ema_decay_metric * var_metrics["ospa_m"]
                        + (1 - var_ema_decay_metric) * var_ema_ospa)
        wandb.log({"epoch": var_epoch, "train_loss": var_train_loss, "valid_loss": var_valid_loss,
                   "valid_error_m": var_metrics["mean_error_m"],
                   "valid_error_m_smoothed": var_ema_error,
                   "valid_ospa_m": var_metrics["ospa_m"],
                   "valid_ospa_m_smoothed": var_ema_ospa,
                   "learning_rate": optimizer.param_groups[0]["lr"]})
        print(f"Epoch {var_epoch}/{var_epochs} - {time.time() - var_time:.2f}s",
              f"- Loss {var_train_loss:.6f}", 
              f"- ValidLoss {var_valid_loss:.6f}",
              "- ValidErr {:.4f} m".format(var_metrics["mean_error_m"]), 
              f"- Smooth {var_ema_error:.4f} m")
        for var_key, var_value in (("epoch", var_epoch), ("train_loss", var_train_loss),
                                   ("valid_loss", var_valid_loss),
                                   ("valid_error_m", var_metrics["mean_error_m"]),
                                   ("valid_error_m_smoothed", var_ema_error),
                                   ("valid_ospa_m", var_metrics["ospa_m"]),
                                   ("valid_ospa_m_smoothed", var_ema_ospa),
                                   ("learning_rate", optimizer.param_groups[0]["lr"])):
            var_history[var_key].append(var_value)
        if var_save_dir is not None:
            _plot_curves(var_history, var_save_dir, var_tag)
        if var_ema_ospa < var_best_score:
            var_best_score, var_best_weight, var_epoch_saved, var_counter = \
                var_ema_ospa, copy.deepcopy(model.state_dict()), var_epoch, 0
        else:
            var_counter += 1
        if var_counter >= patience:
            print(f"Early stopping triggered at epoch {var_epoch}")
            break
    
    # the weight EMA is a different point in weight space than the best raw epoch's weights; keep
    # whichever scores better on the validation split
    if var_ema_model is not None and var_best_weight is not None:
        var_ema_model.eval()
        with torch.no_grad():
            var_pred_ema = var_ema_model(var_valid_x).cpu().numpy()
        var_ema_metrics = localization_metrics(var_pred_ema, var_valid_xy.cpu().numpy(), var_span)
        print(f"Weight-EMA validation OSPA {var_ema_metrics['ospa_m']:.4f} m "
              f"(best raw smoothed {var_best_score:.4f} m)")
        if var_ema_metrics["ospa_m"] < var_best_score:
            var_best_weight = copy.deepcopy(var_ema_model.state_dict())
            var_best_score = var_ema_metrics["ospa_m"]
    if var_best_weight is None:
        var_best_weight = copy.deepcopy(model.state_dict())
    print(f"Epoch that the model was saved {var_epoch_saved} - best smoothed OSPA {var_best_score:.4f} m")
    return var_best_weight, var_history


def positions_to_meters(var_xy, var_bounds):
    """
    [description]
    : map normalized positions of a room's frame back to meters, the frame the position scatters draw
      in (the inverse of src.data.unified_rooms.normalize_xy_meters for a room's own frame).
    : var_xy: (M, 2) normalized positions
    : var_bounds: (x_min, x_max, y_min, y_max) in meters of the room's frame
    : return: (M, 2) positions in meters
    """
    var_x0, var_x1, var_y0, var_y1 = var_bounds
    var_xy = np.asarray(var_xy, dtype=np.float64).reshape(-1, 2)
    return np.stack([var_x0 + var_xy[:, 0] * (var_x1 - var_x0),
                     var_y0 + var_xy[:, 1] * (var_y1 - var_y0)], axis=1)


def visualize_sample_predictions(var_room_data, save_dir, var_bounds, var_num_samples=5):
    """
    [description]
    : per-sample ground-truth-vs-prediction panels for every query room in one figure: one row per
      query sample, two columns per room (ground truth | predicted), both in raw meters on the shared
      frame. The aggregate scatter (visualize_location_position_scatter, drawn by the runner next to the
      constant baseline) shows the error distribution;
      this shows what one prediction actually looks like, which is what separates "close but the wrong
      side of the room" from "lands on the neighbouring location". Saves
      <save_dir>/samples_all_rooms.png.
    : var_room_data: list of (room_name, true_xy (N, 2) normalized, pred_xy (N, 2) normalized), one
      entry per room, in the order the column groups should appear
    : var_bounds: (x_min, x_max, y_min, y_max) in meters of the shared frame
    : var_num_samples: rows to show, spread evenly across each room's query set
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    var_room_data = [(var_room, np.asarray(var_true), np.asarray(var_pred))
                     for var_room, var_true, var_pred in var_room_data]
    if not var_room_data:
        return None
    os.makedirs(save_dir, exist_ok=True)
    var_x0, var_x1, var_y0, var_y1 = var_bounds
    # a small margin outside the walls, so a position on the boundary is not clipped by the axes
    var_pad_x, var_pad_y = 0.08 * (var_x1 - var_x0), 0.08 * (var_y1 - var_y0)
    var_num_rooms = len(var_room_data)
    # one row per sampled query frame; a room with fewer frames than requested caps the row count
    var_num = min([var_num_samples] + [len(var_true) for _, var_true, _ in var_room_data])
    var_fig, var_axes = plt.subplots(var_num, 2 * var_num_rooms,
                                     figsize=(1.9 * 2 * var_num_rooms, 3.1 * var_num), squeeze=False)
    for var_room_idx, (var_room, var_true_xy, var_pred_xy) in enumerate(var_room_data):
        # an even spread over the room's query set, so the panels sample the run, not its first frames
        var_pick = np.linspace(0, len(var_true_xy) - 1, var_num).astype(int)
        # normalized -> meters, the same mapping the scatter figure uses
        var_true_m = np.stack([var_x0 + var_true_xy[:, 0] * (var_x1 - var_x0),
                               var_y0 + var_true_xy[:, 1] * (var_y1 - var_y0)], axis=1)
        var_pred_m = np.stack([var_x0 + var_pred_xy[:, 0] * (var_x1 - var_x0),
                               var_y0 + var_pred_xy[:, 1] * (var_y1 - var_y0)], axis=1)
        var_err = np.linalg.norm(var_true_m - var_pred_m, axis=1)
        for var_row, var_idx in enumerate(var_pick):
            for var_sub, var_is_pred in enumerate((False, True)):
                var_ax = var_axes[var_row][2 * var_room_idx + var_sub]
                # the room frame as a box, so a position reads against the walls
                var_ax.plot([var_x0, var_x1, var_x1, var_x0, var_x0],
                            [var_y0, var_y0, var_y1, var_y1, var_y0], color="0.7", lw=1)
                if var_is_pred:
                    # the true position, faint, so the miss direction is visible inside one panel
                    var_ax.scatter([var_true_m[var_idx, 0]], [var_true_m[var_idx, 1]],
                                   s=40, facecolors="none", edgecolors="0.55", lw=1.2)
                    # below the axes, so it cannot overlap the marker
                    var_ax.set_xlabel(f"#{var_idx}  {var_err[var_idx]:.2f} m", fontsize=8)
                    var_ax.scatter([var_pred_m[var_idx, 0]], [var_pred_m[var_idx, 1]],
                                   s=110, marker="x", c="tab:blue", lw=2.5)
                else:
                    var_ax.scatter([var_true_m[var_idx, 0]], [var_true_m[var_idx, 1]],
                                   s=110, marker="x", c="tab:pink", lw=2.5)
                var_ax.set_xlim(var_x0 - var_pad_x, var_x1 + var_pad_x)
                var_ax.set_ylim(var_y0 - var_pad_y, var_y1 + var_pad_y)
                var_ax.set_aspect("equal")
                var_ax.set_xticks([]); var_ax.set_yticks([])
                if var_row == 0:
                    # the room name heads its two-column group, over the ground-truth column
                    var_ax.set_title(f"{var_room}\nground truth" if not var_is_pred else "predicted",
                                     fontsize=9)
    var_fig.suptitle("per-sample ground truth vs prediction")
    var_path = os.path.join(save_dir, "samples_all_rooms.png")
    var_fig.tight_layout(rect=(0, 0, 1, 0.97)); var_fig.savefig(var_path, dpi=120); plt.close(var_fig)
    return var_path


def run_localization_cross_domain(train_sets_by_room, test_sets_by_room, var_repeat=3,
                                  save_path="./visualizations/room_localization",
                                  var_spans=None, var_bounds=None, var_model_factory=None):
    """
    [description]
    : leave-one-room-out localization over an arbitrary room set (possibly mixing datasets). Trains on
      every room in train_sets_by_room and evaluates on every room in test_sets_by_room. Each training
      room keeps a 90/10 split so model selection and the reported error are anchored on a validation
      set that covers every training room; the test rooms contribute no labels. The error is the
      Euclidean distance between the predicted and the ground-truth position in meters.
    : train_sets_by_room / test_sets_by_room: dict room name -> (X (N, window, features), XY (N, 2) normalized)
    : var_spans: dict room -> (x_span, y_span) in meters (defaults to H-WILD geometry)
    : var_bounds: dict room -> (x_min, x_max, y_min, y_max) in meters (defaults to H-WILD geometry)
    : var_model_factory: callable taking the CSI window shape (time, features) and returning the
      localizer to train; the default is RoomLocalizer. src.models.room_localization.localizer_class
      resolves a --backbone name to one, and what the checkpoint records is that class's name.
    : return: dict, room name -> averaged localization metrics with SE
    """
    device = select_device()
    var_build_model = var_model_factory if var_model_factory is not None else RoomLocalizer
    print(f"Using device: {device} | localizer {var_build_model.__name__}")
    var_all_rooms = list(train_sets_by_room) + list(test_sets_by_room)
    var_spans = _resolve_spans(var_all_rooms, var_spans)
    var_bounds = _resolve_bounds(var_all_rooms, var_bounds)
    var_train_rooms = list(train_sets_by_room)
    var_room_index = {var_room: var_idx for var_idx, var_room in enumerate(var_train_rooms)}
    var_span_bank = torch.tensor([var_spans[var_room] for var_room in var_train_rooms], dtype=torch.float32)
    #
    # ------------------------------------------ data prep -------------------------------------------
    var_train_datasets, var_valid_datasets = [], []
    var_train_y_all = []
    for var_room in var_train_rooms:
        var_x_room, var_y_room = train_sets_by_room[var_room]
        var_x_room = np.asarray(var_x_room, dtype=np.float32).reshape(len(var_x_room), var_x_room.shape[1], -1)
        var_y_room = np.asarray(var_y_room, dtype=np.float32)
        var_train_y_all.append(var_y_room)
        var_idx_room = np.full(len(var_x_room), var_room_index[var_room], dtype=np.int64)
        var_dataset = TensorDataset(torch.from_numpy(var_x_room), torch.from_numpy(var_y_room),
                                    torch.from_numpy(var_idx_room))
        var_perm = np.random.RandomState(39).permutation(len(var_dataset))
        var_num_valid = max(1, round(0.1 * len(var_dataset)))
        var_valid_idx = np.sort(var_perm[:var_num_valid])
        var_train_idx = np.sort(var_perm[var_num_valid:])
        var_train_datasets.append(torch.utils.data.Subset(var_dataset, var_train_idx.tolist()))
        var_valid_datasets.append(torch.utils.data.Subset(var_dataset, var_valid_idx.tolist()))
    data_train_set = torch.utils.data.ConcatDataset(var_train_datasets)
    data_valid_set = torch.utils.data.ConcatDataset(var_valid_datasets)
    var_x_shape = tuple(var_train_datasets[0].dataset.tensors[0].shape[1:])
    # The mean training-room position is a trivial "no-information" localizer. It is reported next
    # to every test-room error: a model that does not beat it has not learned a transferable mapping
    # from CSI to position, however low the raw error looks. The pooled positions are kept as well, so
    # each per-room figure can draw the prior the model was trained on under its own predictions.
    from src.models.dummy_model import DUMMY
    var_train_xy = np.concatenate(var_train_y_all)
    var_const_model = DUMMY.from_labels(var_train_xy).to(device)
    print(f"Training rooms: {var_train_rooms} ({len(data_train_set)} train / "
          f"{len(data_valid_set)} valid) | Test rooms: {list(test_sets_by_room)}")
    print(f"Constant-position baseline (mean training position): "
          f"{var_const_model.constant_np().round(3)}")
    #
    # --------------------------------------- train & evaluate ---------------------------------------
    var_env_rep_metrics, var_env_last_xy = {}, {}
    for var_r in range(var_repeat):
        print("Repeat", var_r)
        wandb.init(project="room_localization", name=f"RoomLoc{var_r}_" + "_".join(var_train_rooms),
                   config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        model = var_build_model(var_x_shape).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=preset["hwild"]["lr"],
                                     weight_decay=preset["hwild"]["weight_decay"])
        var_best_weight, _ = train_room_localizer(
            model=model, optimizer=optimizer, data_train_set=data_train_set, data_valid_set=data_valid_set,
            var_batch_size=preset["hwild"]["batch_size"], var_epochs=preset["hwild"]["epoch"],
            device=device, var_span_bank=var_span_bank, patience=preset["hwild"]["patience"],
            var_save_dir=save_path, var_tag=f"train_r{var_r}")
        model.load_state_dict(var_best_weight)
        model.eval()
        for var_room, (var_x_room, var_y_room) in test_sets_by_room.items():
            var_x_room = np.asarray(var_x_room, dtype=np.float32).reshape(
                len(var_x_room), var_x_room.shape[1], -1)
            var_y_room = np.asarray(var_y_room, dtype=np.float32)
            var_loader = DataLoader(TensorDataset(torch.from_numpy(var_x_room)),
                                    batch_size=preset["hwild"]["batch_size"], shuffle=False)
            var_pred_list = []
            with torch.no_grad():
                for (var_x,) in var_loader:
                    var_pred_list.append(model(var_x.to(device)).cpu())
            var_pred_xy = torch.cat(var_pred_list, dim=0).numpy()
            var_metrics = localization_metrics(var_pred_xy, var_y_room, var_spans[var_room])
            var_const_metrics = localization_metrics(
                var_const_model(torch.from_numpy(var_x_room)).cpu().numpy(), var_y_room,
                var_spans[var_room])
            var_metrics["const_mean_error_m"] = var_const_metrics["mean_error_m"]
            var_metrics["const_ospa_m"] = var_const_metrics["ospa_m"]
            var_metrics["const_occupancy_accuracy"] = var_const_metrics["occupancy_accuracy"]
            var_env_rep_metrics.setdefault(var_room, []).append(var_metrics)
            var_env_last_xy[var_room] = (var_y_room, var_pred_xy)
            wandb.log({f"test_results_per_env/{var_room}/mean_error_m": var_metrics["mean_error_m"],
                       f"test_results_per_env/{var_room}/rmse_m": var_metrics["rmse_m"],
                       f"test_results_per_env/{var_room}/median_error_m": var_metrics["median_error_m"],
                       f"test_results_per_env/{var_room}/occupancy_accuracy":
                           var_metrics["occupancy_accuracy"]},
                      step=var_r + 100000)
            print(f"  [{var_room}] MDE {var_metrics['mean_error_m']:.4f} m - "
                  f"RMSE {var_metrics['rmse_m']:.4f} m - Median {var_metrics['median_error_m']:.4f} m - "
                  f"OccAcc {var_metrics['occupancy_accuracy']:.4f} - "
                  f"const {var_metrics['const_mean_error_m']:.4f} m")
        if var_r != var_repeat - 1:
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        else:
            from src.data.localization_frame import tx_frame_metadata
            var_ckpt = {"state_dict": model.state_dict(), "x_shape": var_x_shape,
                        "backbone": var_build_model.__name__, "train_rooms": var_train_rooms,
                        "coordinate_frame": tx_frame_metadata()}
            torch.save(var_ckpt, os.path.join(save_path, "model.pth"))
    wandb.finish()
    #
    # ---------------------------------------- aggregate ---------------------------------------------
    var_metric_names = ("mean_error_m", "ospa_m", "rmse_m", "median_error_m", "mean_error_norm",
                        "occupancy_accuracy")
    results = {}
    for var_room, var_rep_list in var_env_rep_metrics.items():
        var_env_result = {}
        for var_name in var_metric_names:
            var_arr = np.array([var_rep[var_name] for var_rep in var_rep_list])
            var_std = float(var_arr.std(ddof=1)) if len(var_arr) > 1 else 0.0
            var_env_result[f"avg_{var_name}"] = float(var_arr.mean())
            var_env_result[f"std_{var_name}"] = var_std
            var_env_result[f"se_{var_name}"] = var_std / np.sqrt(len(var_arr)) if len(var_arr) > 1 else 0.0
        var_env_result["avg_const_mean_error_m"] = float(
            np.mean([var_rep["const_mean_error_m"] for var_rep in var_rep_list]))
        var_env_result["avg_const_ospa_m"] = float(
            np.mean([var_rep.get("const_ospa_m", float("nan")) for var_rep in var_rep_list]))
        var_env_result["avg_const_occupancy_accuracy"] = float(
            np.mean([var_rep["const_occupancy_accuracy"] for var_rep in var_rep_list]))
        results[var_room] = var_env_result
        var_true_xy, var_pred_xy = var_env_last_xy[var_room]
        # true, predicted and the constant baseline (the mean training position) in one scatter: the
        # visual counterpart of the const_mean_error_m the report prints for this room
        visualize_location_position_scatter(
            positions_to_meters(var_true_xy, var_bounds[var_room]),
            positions_to_meters(var_pred_xy, var_bounds[var_room]),
            var_room, os.path.join(save_path, var_room), var_bounds[var_room],
            var_const_pos=positions_to_meters(var_const_model.constant_np()[None, :],
                                              var_bounds[var_room]),
            var_const_label="constant (mean training position)",
            var_prior_pos=positions_to_meters(var_train_xy, var_bounds[var_room]),
            var_prior_label="training prior (training rooms)")
        # the standard per-location figures, with the room's grid cells as locations
        visualize_room_grid_performance([[var_t] for var_t in var_true_xy],
                                        [[var_p] for var_p in var_pred_xy],
                                        os.path.join(save_path, var_room),
                                        var_grid=preset["viz"]["grid"])
        print(f"\n[{var_room}] avg over {var_repeat} repeats: "
              f"MDE {var_env_result['avg_mean_error_m']:.4f} ± {var_env_result['se_mean_error_m']:.4f} m | "
              f"RMSE {var_env_result['avg_rmse_m']:.4f} ± {var_env_result['se_rmse_m']:.4f} m | "
              f"OccAcc {var_env_result['avg_occupancy_accuracy']:.4f} ± "
              f"{var_env_result['se_occupancy_accuracy']:.4f} | "
              f"constant-baseline MDE {var_env_result['avg_const_mean_error_m']:.4f} m")
    return results


# ---------------------------------- few-shot distillation ------------------------------------- #
#
# H-WILD -> WiMANS few-shot: a teacher RoomLocalizer is trained on H-WILD, frozen, and regularises a
# student that is fine-tuned on a small fraction of the WiMANS frames. The student is then scored on
# the WiMANS frames neither the support set nor its own validation slice saw. This mirrors the repo's
# few-shot harness (run_AMAR_WO_RVQ_few_shot, run_density_map_few_shot); the structural difference is
# that RoomLocalizer is a single-target regressor, so the distillation term is a plain smooth-L1 match
# of the two outputs -- there is no query order to resolve, unlike SetDistillationLoss.
#

def train_student_localizer(model, teacher, optimizer, data_train_set, data_valid_set, var_batch_size,
                            var_epochs, device, var_span, var_kd_weight=1.0, patience=60,
                            var_save_dir=None, var_tag="student"):
    """
    [description]
    : fine-tune a RoomLocalizer student on a few-shot support set. The objective is the supervised
      smooth-L1 position loss on the support plus var_kd_weight times a smooth-L1 match to the frozen
      teacher's output on the same support windows. Model selection tracks the EMA-smoothed validation
      mean error in meters, exactly as train_room_localizer does.
    : model / teacher: RoomLocalizer; teacher must be in eval() and is used under no_grad
    : data_train_set / data_valid_set: TensorDataset of (CSI window, normalized position)
    : var_span: (x_span, y_span) of the shared frame in meters, used for the reported error
    : var_kd_weight: 0 disables distillation (the pure few-shot ablation)
    : return: (best state dict, history dict)
    """
    var_train_loader = DataLoader(data_train_set, var_batch_size, shuffle=True, pin_memory=True)
    var_valid_loader = DataLoader(data_valid_set, len(data_valid_set))
    var_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=preset["nn"]["scheduler"]["num_warmup_epochs"] * len(var_train_loader),
        num_training_steps=var_epochs * len(var_train_loader),
        min_lr_ratio=preset["nn"]["scheduler"]["min_lr_ratio"])
    var_grad_clip = float(preset["hwild"].get("grad_clip", 0.0) or 0.0)
    var_history = {var_key: [] for var_key in ("epoch", "train_loss", "valid_loss", "supervised_loss",
                                               "kd_loss", "valid_error_m", "valid_error_m_smoothed",
                                               "valid_ospa_m", "valid_ospa_m_smoothed")}
    var_best_score, var_best_weight, var_epoch_saved, var_counter = np.inf, None, 0, 0
    var_ema_error, var_ema_ospa, var_ema_decay = None, None, 0.3
    for var_epoch in range(var_epochs):
        model.train()
        var_loss_sum, var_sup_sum, var_kd_sum, var_batches = 0.0, 0.0, 0.0, 0
        for var_batch in var_train_loader:
            var_x, var_xy = var_batch[0].to(device), var_batch[1].to(device)
            var_x = augment_csi(var_x)
            var_pred = model(var_x)
            var_sup = F.smooth_l1_loss(var_pred, var_xy)
            var_kd = var_pred.new_zeros(())
            if var_kd_weight > 0:
                with torch.no_grad():
                    var_teacher_pred = teacher(var_x)
                var_kd = F.smooth_l1_loss(var_pred, var_teacher_pred)
            var_loss = var_sup + var_kd_weight * var_kd
            optimizer.zero_grad()
            var_loss.backward()
            if var_grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), var_grad_clip)
            optimizer.step()
            var_scheduler.step()
            var_loss_sum += float(var_loss.detach())
            var_sup_sum += float(var_sup.detach())
            var_kd_sum += float(var_kd.detach())
            var_batches += 1
        model.eval()
        with torch.no_grad():
            var_valid_batch = next(iter(var_valid_loader))
            var_valid_x, var_valid_xy = var_valid_batch[0].to(device), var_valid_batch[1].to(device)
            var_valid_loss = float(F.smooth_l1_loss(model(var_valid_x), var_valid_xy).detach())
            var_pred_xy = model(var_valid_x).cpu().numpy()
        var_metrics = localization_metrics(var_pred_xy, var_valid_xy.cpu().numpy(), var_span)
        var_ema_error = (var_metrics["mean_error_m"] if var_ema_error is None
                         else var_ema_decay * var_metrics["mean_error_m"] + (1 - var_ema_decay) * var_ema_error)
        var_ema_ospa = (var_metrics["ospa_m"] if var_ema_ospa is None
                        else var_ema_decay * var_metrics["ospa_m"] + (1 - var_ema_decay) * var_ema_ospa)
        for var_key, var_value in (("epoch", var_epoch),
                                   ("train_loss", var_loss_sum / max(1, var_batches)),
                                   ("valid_loss", var_valid_loss),
                                   ("supervised_loss", var_sup_sum / max(1, var_batches)),
                                   ("kd_loss", var_kd_sum / max(1, var_batches)),
                                   ("valid_error_m", var_metrics["mean_error_m"]),
                                   ("valid_error_m_smoothed", var_ema_error),
                                   ("valid_ospa_m", var_metrics["ospa_m"]),
                                   ("valid_ospa_m_smoothed", var_ema_ospa)):
            var_history[var_key].append(var_value)
        print(f"Epoch {var_epoch}/{var_epochs} - Loss %.6f (sup %.6f, kd %.6f) - ValidErr %.4f m - "
              "Smooth %.4f m" % (var_history["train_loss"][-1], var_history["supervised_loss"][-1],
                                 var_history["kd_loss"][-1], var_metrics["mean_error_m"], var_ema_error))
        if var_save_dir is not None:
            _plot_curves(var_history, var_save_dir, var_tag)
        if var_ema_ospa < var_best_score:
            var_best_score, var_best_weight, var_epoch_saved, var_counter = \
                var_ema_ospa, copy.deepcopy(model.state_dict()), var_epoch, 0
        else:
            var_counter += 1
        if var_counter >= patience:
            print(f"Early stopping triggered at epoch {var_epoch}")
            break
    if var_best_weight is None:
        var_best_weight = copy.deepcopy(model.state_dict())
    print(f"Epoch that the student was saved {var_epoch_saved} - best smoothed OSPA {var_best_score:.4f} m")
    return var_best_weight, var_history


def run_few_shot_localization(hwild_sets_by_room, wimans_sets_by_room, var_few_shot_ratio=0.05,
                              var_kd_weight=1.0, var_repeat=3, var_teacher_epochs=None,
                              var_student_epochs=None, var_init_from_teacher=True, var_bounds=None,
                              save_path="./visualizations/few_shot_localization",
                              var_support_rooms=None, var_query_rooms=None, var_model_factory=None):
    """
    [description]
    : H-WILD -> WiMANS few-shot localization by knowledge distillation.
        teacher  -- RoomLocalizer trained on every H-WILD room, then frozen.
        student  -- RoomLocalizer initialised from the teacher and fine-tuned on var_few_shot_ratio of
                    the WiMANS pool with supervised Huber + var_kd_weight * a smooth-L1 match to the
                    frozen teacher on the same support windows.
        test     -- the WiMANS frames held out of both the support set and the student's validation
                    slice, so the reported error is on frames neither model was tuned on.
      The teacher is reported on the same query frames, next to the constant-position baseline, so the
      few-shot gain over the teacher and over a trivial predictor is visible.
      Note the teacher's own WiMANS error is worse than the constant baseline (H-WILD's device-link
      channel does not transfer to WiMANS passive scattering), so the distillation term pulls the
      student toward weak targets; var_kd_weight=0 gives the pure few-shot ablation and is the honest
      reference. See the report for both.
    : hwild_sets_by_room: dict room -> (X, Y) normalized in the shared frame; the teacher's data
    : wimans_sets_by_room: dict room -> (X, Y) normalized in the shared frame; every loaded room.
      Rooms not named in var_query_rooms are used only as support data.
    : var_support_rooms: room names the few-shot support set is drawn from. None (default) draws it
      from the query rooms, so the support is spread over every scored room; naming rooms fine-tunes
      the student on those only. A named room may be outside var_query_rooms, which is the "give the
      student a slice of one room, score it on the others" protocol; a named room that is also
      scored on has its support frames removed from the query set.
    : var_query_rooms: room names the validation and query splits are drawn from. None (default)
      uses every loaded room.
    : var_few_shot_ratio: fraction of the support rooms' frames used to fine-tune the student
    : var_kd_weight: weight of the distillation term (0 = supervised few-shot only)
    : var_teacher_epochs / var_student_epochs: default preset["hwild"]["teacher_epochs"] (None => the
      "epoch" key) and preset["hwild"]["epoch"]. The teacher's lr / batch size / epochs come from
      hwild.teacher_lr / hwild.teacher_batch_size / hwild.teacher_epochs, NOT from the student's
      "lr" / "batch_size" / "epoch", so a student sweep does not retrain the reference per cell.
    : var_init_from_teacher: warm-start the student from the teacher's weights (standard KD init)
    : var_bounds: (x0, x1, y0, y1) of the shared frame in meters
    : var_model_factory: callable taking the CSI window shape (time, features) and returning the
      localizer module. None (default) builds RoomLocalizer. This is what lets a caller swap the
      backbone (e.g. src.models.resnet1d.ResNet1DLocalizer) without touching the training or metric
      code; localizer_class resolves a --backbone name to one.
    : return: dict with per-room student/teacher/baseline metrics
    """
    device = select_device()
    var_build_model = var_model_factory if var_model_factory is not None else RoomLocalizer
    print(f"Using device: {device}")
    # The teacher is the frozen reference, so it reads its OWN keys: a sweep that overrides the
    # student's "lr" / "batch_size" / "epoch" must not train a different teacher per cell. Falling
    # back on the student key keeps every pre-existing recipe reproducible when the teacher key is
    # absent, but the preset sets them explicitly (see configs/preset.py -> hwild.teacher_*).
    var_teacher_lr = preset["hwild"].get("teacher_lr")
    if var_teacher_lr is None:
        var_teacher_lr = preset["hwild"]["lr"]
    var_teacher_batch = preset["hwild"].get("teacher_batch_size")
    if var_teacher_batch is None:
        var_teacher_batch = preset["hwild"]["batch_size"]
    if var_teacher_epochs is None:
        var_teacher_epochs = preset["hwild"].get("teacher_epochs")
    if var_teacher_epochs is None:
        var_teacher_epochs = preset["hwild"]["epoch"]
    if var_student_epochs is None:
        var_student_epochs = preset["hwild"]["epoch"]
    if var_bounds is None:
        raise ValueError("run_few_shot_localization needs var_bounds (the shared frame rectangle)")
    var_span = (var_bounds[1] - var_bounds[0], var_bounds[3] - var_bounds[2])
    var_span_bank = torch.tensor([var_span], dtype=torch.float32)
    var_wimans_rooms = list(wimans_sets_by_room)
    
    # ------------------------------------ teacher data (H-WILD) ------------------------------------
    var_teacher_x = np.concatenate([np.asarray(hwild_sets_by_room[var_room][0], dtype=np.float32)
                                    for var_room in hwild_sets_by_room])
    var_teacher_y = np.concatenate([np.asarray(hwild_sets_by_room[var_room][1], dtype=np.float32)
                                    for var_room in hwild_sets_by_room])
    var_teacher_x = var_teacher_x.reshape(len(var_teacher_x), var_teacher_x.shape[1], -1)
    var_x_shape = tuple(var_teacher_x.shape[1:])
    var_t_perm = np.random.RandomState(39).permutation(len(var_teacher_x))
    var_t_nvalid = max(1, round(0.1 * len(var_teacher_x)))
    var_t_valid = np.sort(var_t_perm[:var_t_nvalid])
    var_t_train = np.sort(var_t_perm[var_t_nvalid:])
    var_t_idx = np.zeros(len(var_teacher_x), dtype=np.int64)
    var_teacher_train_set = TensorDataset(torch.from_numpy(var_teacher_x[var_t_train]),
                                          torch.from_numpy(var_teacher_y[var_t_train]),
                                          torch.from_numpy(var_t_idx[var_t_train]))
    var_teacher_valid_set = TensorDataset(torch.from_numpy(var_teacher_x[var_t_valid]),
                                          torch.from_numpy(var_teacher_y[var_t_valid]),
                                          torch.from_numpy(var_t_idx[var_t_valid]))
    
    # ------------------------- WiMANS pool: support / validation / query ---------------------------
    var_w_x = np.concatenate([np.asarray(wimans_sets_by_room[var_room][0], dtype=np.float32)
                              for var_room in var_wimans_rooms])
    var_w_y = np.concatenate([np.asarray(wimans_sets_by_room[var_room][1], dtype=np.float32)
                              for var_room in var_wimans_rooms])
    var_w_room = np.concatenate([np.full(len(wimans_sets_by_room[var_room][0]), var_idx, dtype=np.int64)
                                 for var_idx, var_room in enumerate(var_wimans_rooms)])
    var_w_x = var_w_x.reshape(len(var_w_x), var_w_x.shape[1], -1)
    var_num = len(var_w_x)
    # Which pool rows are scored on (var_query_rooms, default every loaded room) and which may
    # supply the few-shot support set (var_support_rooms, default the query rooms). A support room
    # that is not a query room is loaded but never scored, so the student can be given a slice of
    # one room and scored on the others; a support room that is also a query room has its support
    # frames removed from the query set, so no query frame is one the student was fine-tuned on.
    var_query_room_idx = ([var_idx for var_idx, var_room in enumerate(var_wimans_rooms)
                           if var_room in var_query_rooms]
                          if var_query_rooms is not None else list(range(len(var_wimans_rooms))))
    var_support_room_idx = ([var_idx for var_idx, var_room in enumerate(var_wimans_rooms)
                             if var_room in var_support_rooms]
                            if var_support_rooms is not None else var_query_room_idx)
    if not var_query_room_idx:
        raise ValueError(f"var_query_rooms={var_query_rooms} matches none of {var_wimans_rooms}")
    if not var_support_room_idx:
        raise ValueError(f"var_support_rooms={var_support_rooms} matches none of {var_wimans_rooms}")
    var_is_query_row = np.isin(var_w_room, var_query_room_idx)
    var_support_rows = np.where(np.isin(var_w_room, var_support_room_idx))[0]
    var_num_query = int(var_is_query_row.sum())
    var_num_few = max(1, round(var_few_shot_ratio * len(var_support_rows)))
    if var_num_few >= var_num_query - 1:
        raise ValueError(f"var_few_shot_ratio={var_few_shot_ratio} leaves no query data "
                         f"({var_num_few}/{var_num_query}). Lower the ratio or provide more frames.")
    var_few_idx = np.sort(np.random.RandomState(39).permutation(var_support_rows)[:var_num_few])
    var_is_support = np.zeros(var_num, dtype=bool)
    var_is_support[var_few_idx] = True
    var_rest_idx = np.where(var_is_query_row & ~var_is_support)[0]
    var_num_valid = max(1, round(0.1 * len(var_rest_idx)))
    # The validation slice is drawn from a permutation of the remainder, not from its lowest pool
    # indices: np.where returns ascending indices, and the pool is concatenated room by room, so
    # taking the first num_valid would make the student's validation set the start of the first query
    # room -- selecting the checkpoint on one room -- and leave the per-room query counts unequal.
    var_rest_perm = np.random.RandomState(39).permutation(var_rest_idx)
    var_valid_idx = np.sort(var_rest_perm[:var_num_valid])
    var_query_idx = np.sort(var_rest_perm[var_num_valid:])
    var_student_train_set = TensorDataset(torch.from_numpy(var_w_x[var_few_idx]),
                                          torch.from_numpy(var_w_y[var_few_idx]))
    var_student_valid_set = TensorDataset(torch.from_numpy(var_w_x[var_valid_idx]),
                                          torch.from_numpy(var_w_y[var_valid_idx]))
    var_teacher_rooms = list(hwild_sets_by_room)
    print(f"Teacher: {len(var_teacher_x)} windows from {join_envs(var_teacher_rooms)} "
          f"({len(var_t_train)} train / {len(var_teacher_valid_set)} valid)")
    var_support_label = (",".join(var_wimans_rooms[var_idx] for var_idx in var_support_room_idx)
                         if var_support_rooms is not None
                         else f"query pool ({len(var_wimans_rooms)} rooms)")
    print(f"WiMANS query pool: {var_num_query} frames | support {var_num_few} "
          f"({var_few_shot_ratio:.2%}) from {var_support_label} | student validation "
          f"{var_num_valid} | query {len(var_query_idx)}")
    print(f"kd_weight {var_kd_weight} | init_from_teacher {var_init_from_teacher}")
    
    # ------------------------------------------ teacher --------------------------------------------
    print(f"\n--- teacher ({join_envs(var_teacher_rooms)}) ---")
    wandb.init(project="few_shot_localization", name=f"teacher_kd{var_kd_weight}", config=preset,
               reinit=True)
    torch.random.manual_seed(39)
    var_teacher = var_build_model(var_x_shape).to(device)
    var_teacher_opt = torch.optim.Adam(var_teacher.parameters(), lr=var_teacher_lr,
                                       weight_decay=preset["hwild"]["weight_decay"])
    print(f"teacher lr {var_teacher_lr} | batch {var_teacher_batch} | epochs {var_teacher_epochs}")
    var_teacher_weight, _ = train_room_localizer(
        model=var_teacher, optimizer=var_teacher_opt, data_train_set=var_teacher_train_set,
        data_valid_set=var_teacher_valid_set, var_batch_size=var_teacher_batch,
        var_epochs=var_teacher_epochs, device=device, var_span_bank=var_span_bank,
        patience=preset["hwild"]["patience"], var_save_dir=save_path, var_tag="teacher")
    var_teacher.load_state_dict(var_teacher_weight)
    var_teacher.eval()
    for var_param in var_teacher.parameters():
        var_param.requires_grad_(False)
    wandb.finish()
    
    # --------------------------------------- student & test ----------------------------------------
    var_student_query_metrics, var_teacher_query_metrics = {}, {}
    # last repeat's query predictions per room, kept for the prediction figures, as in
    # run_localization_cross_domain
    var_env_last_xy = {}
    # the training and support constants are dummy-model instances: the report prints what they
    # emit, so the runner no longer owns the mean arithmetic or the tiling
    from src.models.dummy_model import DUMMY
    var_const_train_model = DUMMY.from_labels(var_teacher_y).to(device)
    var_const_model = DUMMY.from_labels(var_w_y[var_few_idx]).to(device)
    for var_r in range(var_repeat):
        print(f"\n--- student repeat {var_r} ---")
        wandb.init(project="few_shot_localization",
                   name=f"FewShotLoc{var_r}_kd{var_kd_weight}", config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        var_student = var_build_model(var_x_shape).to(device)
        if var_init_from_teacher:
            var_student.load_state_dict(var_teacher.state_dict())
        var_student_opt = torch.optim.Adam(var_student.parameters(), lr=preset["hwild"]["lr"],
                                           weight_decay=preset["hwild"]["weight_decay"])
        var_student_weight, _ = train_student_localizer(
            model=var_student, teacher=var_teacher, optimizer=var_student_opt,
            data_train_set=var_student_train_set, data_valid_set=var_student_valid_set,
            var_batch_size=preset["hwild"]["batch_size"], var_epochs=var_student_epochs,
            device=device, var_span=var_span, var_kd_weight=var_kd_weight,
            patience=preset["hwild"]["patience"], var_save_dir=save_path, var_tag=f"student_r{var_r}")
        var_student.load_state_dict(var_student_weight)
        var_student.eval()
        for var_room_idx, var_room in enumerate(var_wimans_rooms):
            var_sel = var_query_idx[var_w_room[var_query_idx] == var_room_idx]
            if len(var_sel) == 0:
                continue
            var_q_x = torch.from_numpy(var_w_x[var_sel]).to(device)
            var_q_y = var_w_y[var_sel]
            with torch.no_grad():
                var_student_xy = var_student(var_q_x).cpu().numpy()
                var_teacher_xy = var_teacher(var_q_x).cpu().numpy()
            var_student_metrics = localization_metrics(var_student_xy, var_q_y, var_span)
            var_const_metrics = localization_metrics(
                var_const_model(var_q_x).cpu().numpy(), var_q_y, var_span)
            var_student_metrics["const_mean_error_m"] = var_const_metrics["mean_error_m"]
            var_student_metrics["const_ospa_m"] = var_const_metrics["ospa_m"]
            var_student_metrics["const_rmse_m"] = var_const_metrics["rmse_m"]
            var_student_metrics["const_median_error_m"] = var_const_metrics["median_error_m"]
            var_student_metrics["const_occupancy_accuracy"] = var_const_metrics["occupancy_accuracy"]
            var_const_train_metrics = localization_metrics(
                var_const_train_model(var_q_x).cpu().numpy(), var_q_y, var_span)
            var_student_metrics["const_train_mean_error_m"] = var_const_train_metrics["mean_error_m"]
            var_student_metrics["const_train_ospa_m"] = var_const_train_metrics["ospa_m"]
            var_student_metrics["const_train_rmse_m"] = var_const_train_metrics["rmse_m"]
            var_student_metrics["const_train_median_error_m"] = var_const_train_metrics["median_error_m"]
            var_student_metrics["const_train_occupancy_accuracy"] = \
                var_const_train_metrics["occupancy_accuracy"]
            var_student_query_metrics.setdefault(var_room, []).append(var_student_metrics)
            var_teacher_query_metrics.setdefault(var_room, []).append(
                localization_metrics(var_teacher_xy, var_q_y, var_span))
            var_env_last_xy[var_room] = (var_q_y, var_student_xy)
            wandb.log({f"query/{var_room}/student_mean_error_m": var_student_metrics["mean_error_m"],
                       f"query/{var_room}/teacher_mean_error_m":
                           var_teacher_query_metrics[var_room][-1]["mean_error_m"],
                       f"query/{var_room}/const_mean_error_m": var_student_metrics["const_mean_error_m"],
                       f"query/{var_room}/occupancy_accuracy":
                           var_student_metrics["occupancy_accuracy"]},
                      step=var_r + 100000)
            print(f"  [{var_room}] query {len(var_sel)} frames | student {var_student_metrics['mean_error_m']:.4f} m "
                  f"| teacher {var_teacher_query_metrics[var_room][-1]['mean_error_m']:.4f} m "
                  f"| OccAcc {var_student_metrics['occupancy_accuracy']:.4f} "
                  f"| const(train) {var_student_metrics['const_train_mean_error_m']:.4f} m "
                  f"| const(support) {var_student_metrics['const_mean_error_m']:.4f} m")
        wandb.finish()
        if var_r != var_repeat - 1:
            del var_student, var_student_opt
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    
    # ----------------------------------------- aggregate -------------------------------------------
    results = {}
    var_sample_panels = []
    for var_room in var_student_query_metrics:
        var_student_list = var_student_query_metrics[var_room]
        var_teacher_list = var_teacher_query_metrics[var_room]
        var_env_result = {}
        for var_name in ("mean_error_m", "ospa_m", "rmse_m", "median_error_m", "occupancy_accuracy"):
            var_student_arr = np.array([var_rep[var_name] for var_rep in var_student_list])
            var_teacher_arr = np.array([var_rep[var_name] for var_rep in var_teacher_list])
            var_env_result[f"avg_student_{var_name}"] = float(var_student_arr.mean())
            var_env_result[f"se_student_{var_name}"] = (
                float(var_student_arr.std(ddof=1) / np.sqrt(len(var_student_arr)))
                if len(var_student_arr) > 1 else 0.0)
            var_env_result[f"avg_teacher_{var_name}"] = float(var_teacher_arr.mean())
            var_env_result[f"se_teacher_{var_name}"] = (
                float(var_teacher_arr.std(ddof=1) / np.sqrt(len(var_teacher_arr)))
                if len(var_teacher_arr) > 1 else 0.0)
        for var_name in ("mean_error_m", "ospa_m", "rmse_m", "median_error_m", "occupancy_accuracy"):
            var_env_result[f"avg_const_{var_name}"] = float(
                np.mean([var_rep[f"const_{var_name}"] for var_rep in var_student_list]))
            var_env_result[f"avg_const_train_{var_name}"] = float(
                np.mean([var_rep[f"const_train_{var_name}"] for var_rep in var_student_list]))
        results[var_room] = var_env_result
        var_true_xy, var_pred_xy = var_env_last_xy[var_room]
        visualize_location_position_scatter(
            positions_to_meters(var_true_xy, var_bounds),
            positions_to_meters(var_pred_xy, var_bounds),
            var_room, os.path.join(save_path, var_room), var_bounds,
            var_const_pos=positions_to_meters(var_const_model.constant_np()[None, :], var_bounds),
            var_const_label="constant (mean support position)",
            var_const_train_pos=positions_to_meters(var_const_train_model.constant_np()[None, :],
                                                    var_bounds),
            var_const_train_label="constant (mean training position)",
            var_prior_pos=positions_to_meters(var_w_y[var_few_idx], var_bounds),
            var_prior_label="support pool prior (the frames the student saw)")
        # collected for the single all-rooms per-sample figure drawn after the loop
        var_sample_panels.append((var_room, var_true_xy, var_pred_xy))
        # the standard per-location figures, with the room's grid cells as locations
        visualize_room_grid_performance([[var_t] for var_t in var_true_xy],
                                        [[var_p] for var_p in var_pred_xy],
                                        os.path.join(save_path, var_room),
                                        var_grid=preset["viz"]["grid"])
        print(f"\n[{var_room}] student {var_env_result['avg_student_mean_error_m']:.4f} ± "
              f"{var_env_result['se_student_mean_error_m']:.4f} m | teacher "
              f"{var_env_result['avg_teacher_mean_error_m']:.4f} m | occAcc "
              f"{var_env_result['avg_student_occupancy_accuracy']:.4f} ± "
              f"{var_env_result['se_student_occupancy_accuracy']:.4f} | constant baseline "
              f"{var_env_result['avg_const_mean_error_m']:.4f} m")
    # one figure with every query room: rows are sampled query frames, columns are (room, gt|pred)
    visualize_sample_predictions(var_sample_panels, save_path, var_bounds)
    return results


def format_few_shot_result(var_few_shot_ratio, var_kd_weight, results):
    """
    [description]
    : human-readable report of the H-WILD -> WiMANS few-shot run.
    """
    var_lines = ["=" * 80,
                 f"H-WILD -> WiMANS FEW-SHOT LOCALIZATION (support {var_few_shot_ratio:.2%}",
                 f"kd_weight {var_kd_weight})",
                 "=" * 80]
    var_metric_labels = (("mean_error_m", "MDE"), ("rmse_m", "RMSE"), ("median_error_m", "Median"))
    for var_room, var_env_result in results.items():
        var_lines.append(f"\n{var_room}:")
        var_student = " | ".join(
            f"{var_label} {var_env_result[f'avg_student_{var_name}']:.4f} ± "
            f"{var_env_result[f'se_student_{var_name}']:.4f} m (SE)"
            for var_name, var_label in var_metric_labels)
        var_lines.append(f"  Student   {var_student}")
        var_teacher = " | ".join(
            f"{var_label} {var_env_result[f'avg_teacher_{var_name}']:.4f} ± "
            f"{var_env_result[f'se_teacher_{var_name}']:.4f} m (SE)"
            for var_name, var_label in var_metric_labels)
        var_lines.append(f"  Teacher   {var_teacher}  (H-WILD teacher, no WiMANS fine-tuning)")
        var_const_train = " | ".join(
            f"{var_label} {var_env_result[f'avg_const_train_{var_name}']:.4f} m"
            for var_name, var_label in var_metric_labels)
        var_lines.append(f"  Constant  {var_const_train}  (mean training position; the baseline "
                         f"run_localization_cross_domain reports)")
        var_const = " | ".join(
            f"{var_label} {var_env_result[f'avg_const_{var_name}']:.4f} m"
            for var_name, var_label in var_metric_labels)
        var_lines.append(f"  Constant  {var_const}  (mean support position; beat this to show the "
                         f"few-shot step learned anything)")
        var_lines.append(f"  Occupancy Student {var_env_result['avg_student_occupancy_accuracy']:.4f} ± "
                         f"{var_env_result['se_student_occupancy_accuracy']:.4f} (SE) | Teacher "
                         f"{var_env_result['avg_teacher_occupancy_accuracy']:.4f} | Constant "
                         f"{var_env_result['avg_const_occupancy_accuracy']:.4f}  (grid-cell occupancy "
                         f"accuracy: fraction of frames whose predicted position is in the true cell)")
    return "\n".join(var_lines)


def load_room_model(var_path, device=None):
    """
    [description]
    : rebuild a localizer saved by run_localization_cross_domain and load its weights. The checkpoint
      records which class was trained (its "backbone" entry), so a ResNet1D run reloads as one.
    : return: (model, checkpoint dict)
    """
    var_device = device if device is not None else select_device()
    var_ckpt = torch.load(var_path, map_location=var_device)
    from src.data.localization_frame import tx_frame_metadata
    if var_ckpt.get("coordinate_frame") != tx_frame_metadata():
        raise ValueError(
            f"localizer checkpoint {var_path!r} was trained under a different coordinate frame; retrain it")
    var_model = localizer_class(var_ckpt.get("backbone", "that"))(tuple(var_ckpt["x_shape"])).to(var_device)
    var_model.load_state_dict(var_ckpt["state_dict"])
    var_model.eval()
    return var_model, var_ckpt


def predict_room_xy(var_model, var_x, var_device=None):
    """
    [description]
    : run one CSI window (or a batch) through a loaded model and return the predicted normalized
      (x, y). Denormalize with the room's bounds for meters.
    : var_x: numpy array (window, features) or (N, window, features)
    : return: numpy array (2,) or (N, 2) normalized positions
    """
    var_device = var_device if var_device is not None else next(var_model.parameters()).device
    var_single = var_x.ndim == 2
    var_batch = var_x[None] if var_single else var_x
    with torch.no_grad():
        var_xy = var_model(torch.from_numpy(np.asarray(var_batch, dtype=np.float32)).to(var_device)).cpu().numpy()
    return var_xy[0] if var_single else var_xy


def format_localization_result(var_train_rooms, var_test_rooms, results):
    """
    [description]
    : human-readable report of a leave-one-room-out localization run.
    """
    var_lines = ["=" * 80,
                 f"ROOM-AGNOSTIC LOCALIZATION - train {join_envs(var_train_rooms)}",
                 f"test {join_envs(var_test_rooms)}",
                 "=" * 80]
    for var_room, var_env_result in results.items():
        var_lines.append(f"\n{var_room}:")
        if "avg_ospa_m" in var_env_result:
            var_lines.append(f"  OSPA p=2:             {var_env_result['avg_ospa_m']:.4f} "
                             f"± {var_env_result['se_ospa_m']:.4f} m (SE)")
        var_lines.append(f"  Mean Distance Error: {var_env_result['avg_mean_error_m']:.4f} "
                         f"± {var_env_result['se_mean_error_m']:.4f} m (SE)")
        var_lines.append(f"  RMSE:                {var_env_result['avg_rmse_m']:.4f} "
                         f"± {var_env_result['se_rmse_m']:.4f} m (SE)")
        var_lines.append(f"  Median Error:        {var_env_result['avg_median_error_m']:.4f} "
                         f"± {var_env_result['se_median_error_m']:.4f} m (SE)")
        if "avg_const_ospa_m" in var_env_result:
            var_lines.append(f"  Constant-baseline OSPA: {var_env_result['avg_const_ospa_m']:.4f} m")
        var_lines.append(f"  Constant-baseline:   {var_env_result['avg_const_mean_error_m']:.4f} m "
                         f"(mean training position; beat this to show a transferable mapping)")
        var_lines.append(f"  Occupancy Accuracy:  {var_env_result['avg_occupancy_accuracy']:.4f} "
                         f"± {var_env_result['se_occupancy_accuracy']:.4f} (SE) | constant "
                         f"{var_env_result['avg_const_occupancy_accuracy']:.4f}  (grid-cell occupancy "
                         f"accuracy: fraction of frames whose predicted position is in the true cell)")
    return "\n".join(var_lines)
