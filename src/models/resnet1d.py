"""
[file]          resnet1d.py
[description]   ResNet1D for CSI windows, after the WiMANS / ResNet1D design, plus a
                ResNet1DLocalizer that is a drop-in for RoomLocalizer.

                The window is (batch, time, features): the convolution runs along time and the feature
                axis (antennas x subcarriers) is the channel axis, so the paper's "C1D 7 x 1 / 3 x 1 /
                1 x 1" kernels are Conv1d kernels along time:
                  - stem: C1D 7 -> 128, batch norm, ReLU, max pool
                  - RB1..RB4, each one basic residual block:
                        f(x)  = C1D 3 -> 128, BN, ReLU, C1D 3 -> 128, BN
                        skip  = C1D 1 -> 128, BN        (matches the channel count so f(x) + x works)
                        out   = ReLU(f(x) + skip(x))
                  - global average pool -> linear head
              
"""

from torch import nn


class BasicBlock1D(nn.Module):
    """
    [description]
    : the basic residual block of ResNet1D: two 3-tap convolutions with batch norm (ReLU after the
      first) plus a 1-tap batch-normed shortcut, out = ReLU(f(x) + shortcut(x)).
    : var_in_channels / var_out_channels: the shortcut is a 1-tap convolution that maps the input to
      var_out_channels, which is what makes the element-wise addition legal.
    """
    def __init__(self, var_in_channels, var_out_channels, var_kernel_size=3):
        super().__init__()
        var_pad = var_kernel_size // 2
        self.layer_conv_1 = nn.Conv1d(var_in_channels, var_out_channels, var_kernel_size,
                                      padding=var_pad, bias=False)
        self.layer_norm_1 = nn.BatchNorm1d(var_out_channels)
        self.layer_conv_2 = nn.Conv1d(var_out_channels, var_out_channels, var_kernel_size,
                                      padding=var_pad, bias=False)
        self.layer_norm_2 = nn.BatchNorm1d(var_out_channels)
        self.layer_shortcut = nn.Conv1d(var_in_channels, var_out_channels, 1, bias=False)
        self.layer_shortcut_norm = nn.BatchNorm1d(var_out_channels)
        self.layer_act = nn.ReLU(inplace=True)

    def forward(self, var_input):
        var_main = self.layer_act(self.layer_norm_1(self.layer_conv_1(var_input)))
        var_main = self.layer_norm_2(self.layer_conv_2(var_main))
        var_skip = self.layer_shortcut_norm(self.layer_shortcut(var_input))
        return self.layer_act(var_main + var_skip)


class ResNet1D(nn.Module):
    """
    [description]
    : the ResNet1D backbone. Input is a (batch, time, features) CSI window; it is transposed internally
      to the (batch, channels, length) layout Conv1d expects.
    : var_num_features: feature count of the CSI window (the Conv1d channel count)
    : var_num_blocks: residual blocks per stage; (1, 1, 1, 1) is the paper's ResNet1D-[1,1,1,1]
    : var_channels / var_stem_channels / var_stem_kernel: the paper's 128 channels and 7-tap stem
    : var_embedding_dim: width of the pooled feature the head consumes
    """
    def __init__(self, var_num_features, var_num_blocks=(1, 1, 1, 1), var_channels=128,
                 var_stem_channels=128, var_stem_kernel=7, var_embedding_dim=128):
        super().__init__()
        var_stem_pad = var_stem_kernel // 2
        self.layer_stem = nn.Conv1d(var_num_features, var_stem_channels, var_stem_kernel,
                                    padding=var_stem_pad, bias=False)
        self.layer_stem_norm = nn.BatchNorm1d(var_stem_channels)
        self.layer_pool = nn.MaxPool1d(2)
        self.layer_act = nn.ReLU(inplace=True)
        var_blocks, var_in = [], var_stem_channels
        for var_count in var_num_blocks:
            for _ in range(var_count):
                var_blocks.append(BasicBlock1D(var_in, var_channels))
                var_in = var_channels
        self.layer_blocks = nn.Sequential(*var_blocks)
        self.layer_pool_out = nn.AdaptiveAvgPool1d(1)
        self.layer_proj = (nn.Linear(var_in, var_embedding_dim) if var_in != var_embedding_dim
                           else nn.Identity())

    def forward(self, var_input):
        var_x = var_input.transpose(1, 2)                       # (batch, features, time)
        var_x = self.layer_act(self.layer_stem_norm(self.layer_stem(var_x)))
        var_x = self.layer_pool(var_x)
        var_x = self.layer_blocks(var_x)
        var_x = self.layer_pool_out(var_x).flatten(1)           # (batch, channels)
        return self.layer_proj(var_x)


class ResNet1DLocalizer(nn.Module):
    """
    [description]
    : RoomLocalizer-shaped wrapper: the same (batch, time, features) -> (batch, 2) contract, so the
      localization runners (src.models.room_localization run_localization_cross_domain /
      run_few_shot_localization) can build either localizer through their var_model_factory without
      touching the training or the metric code — src.models.room_localization.localizer_class maps a
      --backbone name to this class. Its own head is paired with the ResNet1D backbone.
    : var_x_shape: (time, features) of one CSI window
    """
    def __init__(self, var_x_shape, var_num_blocks=(1, 1, 1, 1), var_channels=128,
                 var_embedding_dim=128, var_hidden_dim=128, var_dropout=0.2):
        super().__init__()
        self.backbone = ResNet1D(var_num_features=var_x_shape[-1], var_num_blocks=var_num_blocks,
                                 var_channels=var_channels, var_embedding_dim=var_embedding_dim)
        self.head = nn.Sequential(
            nn.Linear(var_embedding_dim, var_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(var_dropout),
            nn.Linear(var_hidden_dim, 2))

    def forward(self, var_input):
        return self.head(self.backbone(var_input))


def run_resnet1d_localization(data_train_x, data_train_y, data_test_x, data_test_y, var_repeat,
                              var_env, save_path):
    """
    [description]
    : single-room continuous (x, y) regression with ResNet1DLocalizer. The inputs are the
      single-occupant WiMANS localization split built by scripts/run_main.py: normalized xy targets
      in the shared transmitter-anchored frame and per-window standardized CSI.
    """
    import os

    import numpy as np
    import torch
    import wandb
    from torch.utils.data import DataLoader, Subset, TensorDataset

    from configs.preset import preset
    from src.data.localization_frame import shared_tx_frame_bounds_m
    from src.models.room_localization import localization_metrics, train_room_localizer
    from src.utils import select_device

    var_device = select_device()
    print(f"Using device: {var_device} | ResNet1DLocalizer single-room localization")
    data_train_x = np.asarray(data_train_x, dtype=np.float32).reshape(
        len(data_train_x), data_train_x.shape[1], -1)
    data_test_x = np.asarray(data_test_x, dtype=np.float32).reshape(
        len(data_test_x), data_test_x.shape[1], -1)
    data_train_y = np.asarray(data_train_y, dtype=np.float32).reshape(len(data_train_y), 2)
    data_test_y = np.asarray(data_test_y, dtype=np.float32).reshape(len(data_test_y), 2)
    var_x_shape = data_train_x[0].shape
    var_rect = shared_tx_frame_bounds_m()
    var_span = (var_rect[1] - var_rect[0], var_rect[3] - var_rect[2])
    var_batch_size = preset["hwild"]["batch_size"]
    var_epochs = preset["hwild"]["epoch"]

    # fixed 90/10 train/validation split of the training rows; the test split stays untouched
    var_perm = np.random.RandomState(39).permutation(len(data_train_x))
    var_num_valid = max(1, round(0.1 * len(data_train_x)))
    var_valid_idx = np.sort(var_perm[:var_num_valid])
    var_train_idx = np.sort(var_perm[var_num_valid:])
    var_dataset = TensorDataset(torch.from_numpy(data_train_x),
                                torch.from_numpy(data_train_y),
                                torch.zeros(len(data_train_x), dtype=torch.int64))
    data_train_set = Subset(var_dataset, var_train_idx.tolist())
    data_valid_set = Subset(var_dataset, var_valid_idx.tolist())
    var_span_bank = torch.tensor([var_span], dtype=torch.float32)
    var_metric_names = ("mean_error_m", "ospa_m", "rmse_m", "median_error_m", "mean_error_norm",
                        "occupancy_accuracy", "const_mean_error_m", "const_occupancy_accuracy")
    var_history = {var_key: [] for var_key in var_metric_names}
    print(f"Single-room localization {var_env}: {len(data_train_set)} train / "
          f"{len(data_valid_set)} valid / {len(data_test_x)} test | span {var_span}")

    for var_r in range(var_repeat):
        print(f"Repeat {var_r}")
        wandb.init(project="resnet1d_localization", name=f"ResNet1DLoc{var_r}_{var_env}",
                   config=preset, reinit=True)
        torch.random.manual_seed(var_r + 39)
        model = ResNet1DLocalizer(var_x_shape).to(var_device)
        optimizer = torch.optim.Adam(model.parameters(), lr=preset["hwild"]["lr"],
                                     weight_decay=preset["hwild"]["weight_decay"])
        var_best_weight, _ = train_room_localizer(
            model=model, optimizer=optimizer, data_train_set=data_train_set,
            data_valid_set=data_valid_set, var_batch_size=var_batch_size,
            var_epochs=var_epochs, device=var_device, var_span_bank=var_span_bank,
            patience=preset["hwild"]["patience"], var_save_dir=save_path,
            var_tag=f"train_r{var_r}")
        model.load_state_dict(var_best_weight)
        model.eval()
        var_pred_list = []
        with torch.no_grad():
            for (var_x,) in DataLoader(TensorDataset(torch.from_numpy(data_test_x)),
                                       batch_size=var_batch_size, shuffle=False):
                var_pred_list.append(model(var_x.to(var_device)).cpu())
        var_pred_xy = torch.cat(var_pred_list, dim=0).numpy()
        var_metrics = localization_metrics(var_pred_xy, data_test_y, var_span)
        var_const = np.tile(data_train_y.mean(axis=0), (len(data_test_y), 1))
        var_const_metrics = localization_metrics(var_const, data_test_y, var_span)
        var_metrics["const_mean_error_m"] = var_const_metrics["mean_error_m"]
        var_metrics["const_ospa_m"] = var_const_metrics["ospa_m"]
        var_metrics["const_occupancy_accuracy"] = var_const_metrics["occupancy_accuracy"]
        print(f"  [{var_env}] MDE {var_metrics['mean_error_m']:.4f} m | "
              f"RMSE {var_metrics['rmse_m']:.4f} m | Median {var_metrics['median_error_m']:.4f} m | "
              f"OccAcc {var_metrics['occupancy_accuracy']:.4f} | "
              f"const {var_metrics['const_mean_error_m']:.4f} m")
        for var_key in var_metric_names:
            var_history[var_key].append(float(var_metrics[var_key]))
        wandb.log({f"resnet1d_localization/{var_key}": var_metrics[var_key] for var_key in
                   var_metric_names[:-2]}, step=var_r)
        if var_r != var_repeat - 1:
            del model, optimizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            torch.save({"state_dict": model.state_dict(), "x_shape": var_x_shape,
                        "backbone": "resnet1d", "task": "localization", "room": var_env},
                       os.path.join(save_path, "model.pth"))
    wandb.finish()

    var_result = {}
    for var_key in var_metric_names:
        var_values = np.array(var_history[var_key], dtype=np.float64)
        var_std = float(var_values.std(ddof=1)) if len(var_values) > 1 else 0.0
        var_result[f"avg_{var_key}"] = float(var_values.mean())
        var_result[f"std_{var_key}"] = var_std
        var_result[f"se_{var_key}"] = (float(var_std / np.sqrt(len(var_values)))
                                       if len(var_values) > 1 else 0.0)
    return var_result
