# WiFi Sense

## Introduction


## Table of Contents

## Project Structure

```
.
├── configs/
│   └── preset.py
├── dataset/
│   ├── annotation.csv
│   ├── hwild/
│   │   ├── Conference/
│   │   ├── Laboratory/
│   │   ├── Lounge/
│   │   └── Office/
│   ├── synth_wimans/
│   │   ├── fewshot-anywhere-wimans/
│   │   │   ├── annotation.csv
│   │   │   ├── groups.csv
│   │   │   ├── README.md
│   │   │   ├── source.json
│   │   │   └── wifi_csi/
│   │   │       └── amp/
│   │   ├── fewshot-groups-3x3-wimans/
│   │   │   ├── annotation.csv
│   │   │   ├── groups.csv
│   │   │   ├── README.md
│   │   │   ├── source.json
│   │   │   └── wifi_csi/
│   │   │       └── amp/
│   │   └── fewshot-groups-wimans
│   │       ├── annotation.csv
│   │       ├── groups.csv
│   │       ├── README.md
│   │       ├── source.json
│   │       └── wifi_csi/
│   │           └── amp/
│   ├── video/
│   └── wifi_csi/
│       ├── amp/
│       └── mat/
├── pyproject.toml
├── README.md
├── scripts/
│   ├── cross_domain_3_env.sh
│   ├── cross-domain.sh
│   ├── diagnose_lr_batch.py
│   ├── hwlid_wimans.sh
│   ├── ntu_wimans.sh
│   ├── run_3_jobs.sh
│   ├── run_cross_domain.py
│   ├── run_few_shot_density.sh
│   ├── run_few_shot_hwild_to_wimans.py
│   ├── run_few_shot_multi_rooms.py
│   ├── run_few_shot_multi_senseX.sh
│   ├── run_few_shot_ntu_to_wimans.py
│   ├── run_hwild.py
│   ├── run_hwild_to_wimans.py
│   ├── run_main.py
│   ├── run_ntu_to_wimans.py
│   ├── run.sh
│   ├── sim_wimans.sh
│   └── test_scripts/
├── src/
│   ├── data/
│   │   ├── activity_transfer.py
│   │   ├── csi_preprocess.py
│   │   ├── hwild.py
│   │   ├── __init__.py
│   │   ├── load_data.py
│   │   ├── nexmon.py
│   │   ├── ntu_har.py
│   │   ├── phase.py
│   │   ├── preprocess.py
│   │   └── unified_rooms.py
│   ├── __init__.py
│   ├── models/
│   │   ├── AMAR_WO_RVQ.py
│   │   ├── bce_that.py
│   │   ├── checkpoints.py
│   │   ├── dem_that.py
│   │   ├── density_map_dem.py
│   │   ├── density_map.py
│   │   ├── dummy_model.py
│   │   ├── __init__.py
│   │   ├── losses
│   │   │   └── supervised_loss.py
│   │   ├── modules
│   │   │   ├── elements.py
│   │   │   ├── helper.py
│   │   │   └── molecules.py
│   │   ├── resnet1d.py
│   │   ├── room_density.py
│   │   ├── room_localization.py
│   │   ├── set_clustering.py
│   │   ├── set_localization.py
│   │   └── that_variance.py
│   ├── train.py
│   └── utils.py
└── uv.lock
```

## Installation

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync          # creates .venv from pyproject.toml + uv.lock
uv run python scripts/run_main.py
```

The locked `torch` wheel is PyPI's CUDA 12.6 build: it runs on CPU as-is, and on an A100 (sm_80) on
any node whose driver is >= 525 — no `module load cuda` and no separate GPU install step. It ships
~2.8 GB of bundled `nvidia-*` runtime wheels; for a CPU-only machine, uncomment the `pytorch-cpu`
index at the bottom of `pyproject.toml` and re-run `uv lock && uv sync`.

The `scripts/*.sh` sbatch wrappers still activate the cluster's `conda AMAR` env. To run them against
the uv environment instead, swap their `conda activate AMAR` line for:

```bash
uv sync --frozen --offline          # once per node, after the venv/cache is populated
uv run --frozen python scripts/run_main.py ...
```
## Dataset Setup

Download the WiMANS dataset from [Kaggle](https://www.kaggle.com/datasets/shuokanghuang/wimans) and extract it to the project root. Update the paths in `configs/preset.py`:
```python
"path": {
    "data_x": "dataset/wifi_csi/amp",
    "data_y": "dataset/annotation.csv",
    "save": "results/result.json"
}
```

**H-WILD (room-agnostic localization):** clone the [H-WILD dataset](https://github.com/H-WILD/human_held_device_wifi_indoor_localization_dataset)
so the four room folders sit under `dataset/hwild/`:

```bash
git clone --depth 1 https://github.com/H-WILD/human_held_device_wifi_indoor_localization_dataset.git dataset/hwild
rm -rf dataset/hwild/.git
```

The captures are MATLAB v7.3 (HDF5), so `h5py` is required (already in `environment.yaml`).

**Sample Data:**

<table align="center">
  <tr align="center">
    <td rowspan="2"><b>Sample includes these activities:<br>Walking, Sitting Down, and Picking Up</b></td>
    <td>WiFi CSI</td>
    <td>Synchronized Video</td>
  </tr>
  <tr align="center">
    <td><img src="visualizations/wifi_csi_act_30_25.gif" height="188"/></td>
    <td><img src="visualizations/video_act_30_25.gif" height="188"></td>
  </tr>
</table>

## Quick Start

### Basic Usage

### With Custom Parameters

### Available Arguments

## Running Experiments

### 1. Configure Experiment Settings

Edit `configs/preset.py` to set:

**CSI representation (amplitude vs phase).** `preset["data"]["csi_type"]` selects what every WiMANS
loader reads; `"amplitude"` , `"phase"` reads phase tensors
instead. The phase tensors are extracted from the raw complex CSI in `dataset/wifi_csi/mat/*.mat` with

```bash
uv run src/data/preprocess.py --what phase
uv run src/data/preprocess.py --what phase --anywhere True
```

### 2. Run Experiments

### 3. Room-agnostic localization on H-WILD

`scripts/run_hwild.py` trains a single-target localizer (the THAT CSI backbone + a regression head,
`RoomLocalizer` in `src/models/room_localization.py`) and evaluates it leave-one-room-out: it
predicts an (x, y) position per CSI window and reports the Euclidean error in meters on the held-out
room.

```bash
# train on the other three rooms, test on Lounge
python scripts/run_hwild.py --holdout Lounge --repeat 3 --epochs 60

# quick smoke test on a few captures per room
python scripts/run_hwild.py --holdout Lounge --max_files 4 --epochs 2 --repeat 1

# the same run with the ResNet1D localizer instead of the THAT one
python scripts/run_hwild.py --holdout Lounge --backbone resnet1d --repeat 3 --epochs 60
```

`--backbone` picks the localizer: `that` (default) is `RoomLocalizer` over the WiMANS THAT backbone,
`resnet1d` is `ResNet1DLocalizer` over the CSI window (`src/models/resnet1d.py`, the
ResNet1D-[1,1,1,1] of the WiMANS paper with its own MLP head). Both are complete models behind the same
`(batch, time, features) -> (batch, 2)` contract, resolved in one place by
`src.models.room_localization.localizer_class` — which is also what a checkpoint records, so a
saved ResNet1D run reloads as one.

Positions live in a fixed per-room `[0, 1]^2` frame built from the dataset's own coordinate grid
(`src/data/hwild.py`, transcribed from `obtain_parameters.m`), so a model trained on some rooms
predicts normalized coordinates that denormalize to meters in any room. 
### 4. Pooled leave-one-room-out across WiMANS + H-WILD

`scripts/run_lor_all.py` pools all 7 rooms (WiMANS `empty_room`/`meeting_room`/`classroom` +
H-WILD `Conference`/`Laboratory`/`Office`/`Lounge`) into one shared per-room `[0, 1]^2` frame and
runs leave-one-room-out over the union, so a held-out room may come from either dataset:

```bash
# hold out every room in turn and report the per-room table
python scripts/run_lor_all.py --folds all --max_per_room 200 --epochs 20 --repeat 2

# hold out one random room (seeded)
python scripts/run_lor_all.py --holdout random --max_per_room 200 --epochs 20 --repeat 2

# the continuous density head instead of the general set-prediction model
python scripts/run_lor_all.py --model density --folds all --max_per_room 200 --epochs 20
```

Two heads share the pooled setup (`--model`):

- **`set` (default, general):** `src/models/set_localization.py` predicts a fixed set of position
  queries with objectness logits, trained with a Hungarian assignment (the AMAR set-prediction
  formulation). It needs no per-room location knowledge, and count and location are linked by
  construction — the count is the number of queries asserting an object, each matched to a position,
  so there is no separate peak detector to over/under-count. The objectness threshold is calibrated
  on the training rooms' validation split.
- **`density`:** `src/models/room_density.py` predicts a continuous occupancy map and extracts peaks.

`src/data/unified_rooms.py` builds the shared frame and keeps the **multi-user** label: a WiMANS
sample's label is the set of its occupied discrete locations (one per user, up to 6, empty room =
empty set), an H-WILD sample's is a one-element set (the person's UWB position). Both are made
90-feature (WiMANS averages its 3 TX antennas) and resampled to the common window length.
`src/models/room_density.py` trains the continuous density head on the rendered multi-user target
(sum of peak-normalized Gaussians at the label positions) and evaluates by matching the predicted
map's peaks to the true set with a Hungarian assignment, so the reported error keeps the multi-user
structure: set error (matched distance + per-miss penalty), matched MDE, count MAE, exact-count
accuracy and detection P/R/F1. The report prints the constant-position baseline next to every room,
so a run that only predicts a room centre is obvious. Outputs go to `output/lor_all/*.json|txt` and,
per fold, `visualizations/lor_all/<model>/holdout_<room>/<test_room>/` (training curves, position
scatter, and the standard per-location figures on the fixed `preset["viz"]["grid"]` cell grid).

The older, WiMANS-only cross-domain runner (`scripts/run_cross_domain.py`, driven by
`scripts/cross-domain.sh` and `scripts/cross_domain_3_env.sh`) trains on one or two WiMANS rooms and
tests on every remaining one. Its localization runs (density/coords heads; `--task localization`) and
AMAR's discrete a-e location runs (`--task location`) write a **position scatter** per test
room (`predictions_<room>.png`): the true and the predicted WiMANS location positions in meters from the
transmitter, one marker per occupied location per frame, plus a **constant-baseline marker** — the
occurrence-weighted mean of the training rooms' locations, placed in the test room's layout, i.e. the
point "always predict the average location" lands on — and, drawn underneath, the **training prior**:
the training rooms' locations as a cloud (`location_prior_positions`, one row per training
frame × location, scaled down when it would be huge), so the same figure answers "do the predictions
sit on the training rooms' prior?" without a second plot. That makes the reference the reports print as a
number visible against the prediction cloud. It is
built from the class indices of the labels and of the model's last decoder layer, mapped through
`preset["encoding"]["location"]` and `preset["layouts"]` (the same bank is echoed as
`location_positions_m` in the run's JSON). `AMAR_WO_RVQ` draws it, and the `dummy_model` constant
baseline draws it too — there the cloud *is* the training prior, so the same marker is drawn beside it
as the "always say the average training location" reference; the density heads keep their own spatial
figures (density map, coordinate heatmap).

The general cross-domain and multi-room few-shot runners also accept dataset-pair selection:

- Localization: `--task localization` means continuous `(x, y)` position prediction: the linear
  localizer (`--model localizer` or `room_localizer`), the density-map/coords heads
  (`--model density_map` / `density_map_dem`), and `dummy_model` position baselines. The localizer
  takes `--train_dataset` and `--test_dataset` set to `hwild` or `wimans`. Both directions and
  within-dataset runs are supported; H-WILD runs automatically use the compatible 90-feature WiMANS
  representation. Same-dataset H-WILD/WiMANS runs use disjoint rooms by default. The WiMANS-only
  `per_room_zscore` preprocessing option is rejected when H-WILD rooms are selected.
- Discrete location: `--task location` is the WiMANS `a`–`e` class task (AMAR_WO_RVQ's set head).
  It is not used by ResNet1D or the coordinate/density regression models.
- Activity: `--task activity --model AMAR_WO_RVQ` with both dataset options set to `wimans` or `ntu`.
  Both runners accept `--activities shared|walk_nothing|union`. Few-shot defaults to `union`, so
  target-only classes can be learned from the support set; cross-domain defaults to `shared` for
  mixed datasets (currently `walk`). Same-dataset WiMANS runs use disjoint rooms; NTU-to-NTU runs make
  a deterministic sample split. `union` includes every class found in the selected dataset(s);
  cross-domain target-only classes have no source examples.

`scripts/run_few_shot_multi_rooms.py` is the few-shot CLI. It accepts `--csi_type amplitude|phase`
and `--phase_sanitize linear|none`; the equivalent `--hp data.csi_type=...` overrides still work.
For example:

```bash
python scripts/run_cross_domain.py --model localizer --task localization --train_dataset wimans --test_dataset hwild
python scripts/run_few_shot_multi_rooms.py --model room_localizer --task localization --train_dataset hwild --test_dataset wimans
python scripts/run_cross_domain.py --model AMAR_WO_RVQ --task activity --train_dataset wimans --test_dataset ntu --activities union
python scripts/run_few_shot_multi_rooms.py --model AMAR_WO_RVQ --task activity --train_dataset ntu --test_dataset wimans --activities union
```

### Cross-domain localization matrices

The localization runners accept these source/target profiles: `wimans` (real rooms),
`wimans_synth` (configured synthetic WiMANS rooms), `anywhere` (the synthetic anywhere source),
`hwild`, and `mix` (real WiMANS + H-WILD). The shared frame is derived from dataset geometry, not
held-out target labels. The matrix fixes CSI to 90 features and per-window standardization.

`scripts/test_scripts/cross_domain_matrix.py` covers:

- WiMANS → WiMANS, synthetic WiMANS → WiMANS, anywhere → WiMANS, H-WILD → WiMANS,
  mixed → WiMANS, and mixed → mixed.
- Anywhere → H-WILD, WiMANS → H-WILD, and anywhere → mixed.

Each target room is evaluated separately. If a target room is also present in the source profile,
that room is excluded from training for its fold. Use `--list`, `--run N`, `--run-all`, or
`--collect`; the full matrix is intentionally not launched implicitly.

```bash
python scripts/test_scripts/cross_domain_matrix.py --list
python scripts/test_scripts/cross_domain_matrix.py --run 1
python scripts/test_scripts/cross_domain_matrix.py --collect
```

`scripts/test_scripts/few_shot_matrix.py` uses the same profile pairs and room folds, with a factorial
matrix over teacher initialization (on/off), support ratios (1%, 5%, 10%, 20%), and KD weights
(0, 0.1, 0.3, 1, 3). It defaults to the ResNet1D localizer; `--backbones that,resnet1d` includes both.
This matrix is large, so inspect it with `--list` and run selected cells or explicitly request
`--run-all`. Question selection is handled by the planner itself:
`python scripts/test_scripts/questions_plan.py --question Q1 --run-all` runs every Q1 cell.
`scripts/submit_question.sh` submits one question as an array with that question's resources, for
example `scripts/submit_question.sh Q1 --time=06:00:00 --mem=32G --gres=gpu:a100:1`; it computes
the array size from the planner and writes logs under `output/logs/`.

### Feasibility gates

Before a search or matrix, check whether the CSI carries the target signal at all. The localizer and
count diagnostics below are **in-room** checks: one room, one random split. They answer "can this
head fit this room's signal?", not "does it transfer to another room". Transfer is measured by
`run_cross_domain.py`, the few-shot runner, and the nested room-holdout search.

- `scripts/test_scripts/diagnose_localizer_fit.py` tests the continuous regression heads
  (`that`, `resnet1d`): constant position, nearest-centroid baseline, trained error, and untrained
  output spread.
- `scripts/test_scripts/diagnose_count_fit.py` tests the scalar count head (`resnet_count`):
  constant-mean count, best-fixed-count, nearest-per-count-centroid baselines, trained MAE,
  untrained output spread, and a per-true-count breakdown.
- The ResNet1D count head lives in `src/models/resnet_count.py`; run it through `run_main` with
  `--model resnet_count --task count`. AMAR has no separate scalar count head: `--task count`
  trains the original activity set predictor and reports only its count readout.

```bash
python scripts/test_scripts/diagnose_localizer_fit.py \
    --room meeting_room --backbone resnet1d --steps 400
python scripts/test_scripts/diagnose_count_fit.py \
    --room meeting_room --model resnet_count --steps 600
```

The nested WiMANS→WiMANS hyperparameter searches live in
`scripts/test_scripts/hyperparameter_search/`. Each search tunes learning rate, weight decay, and
batch size on inner room folds, then reports on an untouched outer room. Available variants include
THAT/ResNet1D localizers, the scalar count head (`resnet_count`), the AMAR set-count task, density and coordinate heads (including
ResNet1D), density-map DEM, and AMAR_WO_RVQ.
Each model variant has a dedicated `search_*.py` entrypoint and writes its selected configs and
outer-fold results to `output/hyperparameter_search/<variant>/search.json`.

To run several variants and rank their untouched outer-fold scores, use the orchestrator:

```bash
python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --list
python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --run \
    --variants density,density_resnet1d,coords,coords_resnet1d,resnet_count,amar_count,that,resnet1d
python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --collect
```

It skips completed variants unless `--force` is given. `--test-profile` selects the final outer
target:

| profile | target | output |
|---|---|---|
| `real` | held-out real WiMANS room | `output/hyperparameter_search/<variant>/search.json` |
| `synth` | `<room>_synth`, same layout, simulated source | `output/hyperparameter_search/synth/<variant>/search.json` |
| `anywhere` | synthetic anywhere room; localizer variants only | `output/hyperparameter_search/anywhere/<variant>/search.json` |
| `all` | run/collect all three | `output/hyperparameter_search/cross_domain_ranking_all.{json,md}` |

Inner selection always stays on the real rooms, so the real/synth/anywhere runs differ only in the
untouched outer target. Position-error variants are ranked in metres; AMAR_WO_RVQ's set total error
is reported separately because the two are different scales. Density variants also show count MAE
and count accuracy from the same final run, so count quality and position quality are visible side by
side; the ranking itself is still on position error. The report also prints a separate best-count
block per test profile (density variants only), so count and location each have a winner without
pretending they share a scale.

The cluster workflow is in `CLUSTER_RUNBOOK.txt`. Most stages are direct commands with explicit
`srun`/`sbatch` resource flags; only `scripts/submit_question.sh` and `scripts/run_questions.sh` add
logic that flags cannot express (per-question array sizing). The underlying search launcher submits
one array task per variant:

```bash
sbatch scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
# same array, synthetic target:
TEST_PROFILE=synth sbatch scripts/test_scripts/hyperparameter_search/run_search_cross_domain.sh
# after both arrays complete:
python scripts/test_scripts/hyperparameter_search/search_cross_domain.py --collect --test-profile all
```

Set `VARIANTS=density,density_resnet1d` and `--array=0-1` to search a subset.

### 5. H-WILD → WiMANS transfer in a shared transmitter-anchored frame

### 6. H-WILD → WiMANS few-shot knowledge distillation

### 7. NTU-Fi HAR → WiMANS activity transfer (pure split)

## Available Models

| Model | Type | Description | Reference |
|-------|------|-------------|-----------|
| `AMAR` | Proposed | Attention-based multi-user HAR with RVQ | This work |
| `AMAR_WO_RVQ` | Proposed | AMAR without quantization | This work |
| `BCE_ABLSTM` | Baseline | Attention-based Bi-directional LSTM + BCE loss | [Chen et al., TMC'19](https://doi.org/10.1109/TMC.2018.2878233) |
| `BCE_THAT` | Baseline | Two-stream Transformer + BCE loss | [Li et al., AAAI'21](https://ojs.aaai.org/index.php/AAAI/article/view/16103) |
| `DEM_ABLSTM` | Baseline | Attention-based Bi-directional LSTM + Smooth L1 | [Chen et al., TMC'19](https://doi.org/10.1109/TMC.2018.2878233) |
| `DEM_THAT` | Baseline | Two-stream Transformer + Smooth L1 | [Li et al., AAAI'21](https://ojs.aaai.org/index.php/AAAI/article/view/16103) |
| `resnet1d` | Baseline | ResNet1D encoder over the CSI window + continuous (x, y) regression head (`scripts/run_main.py --task localization`; also a localizer backbone for `run_cross_domain` / few-shot) | [WiMANS / ResNet1D design](https://arxiv.org/abs/2402.09430) |
| `resnet_count` | Baseline | ResNet1D encoder + scalar count-regression head (`scripts/run_main.py --task count`) | [WiMANS / ResNet1D design](https://arxiv.org/abs/2402.09430) |

**Note:** BCE variants follow the WiMANS dataset formulation [[Huang et al., arXiv'24]](https://arxiv.org/abs/2402.09430) for multi-label classification. DEM variants use regression to predict activity counts directly.

## Configuration

### Dataset Configuration

Update paths in `configs/preset.py`:

```python
"path": {
    "data_x": "/path/to/your/wifi_csi/amp",
    "data_y": "/path/to/your/annotation.csv",
    "save": "results/result.json"
}
```

### Environment Selection

Choose your experimental environment:

```python
"data": {
    "environment": ["empty_room"],     
    "wifi_band": ["5"],                 
    "num_users": ["0","1","2","3","4","5"]
}
```

### Model Hyperparameters

Adjust neural network settings in the `nn` section:

```python
"nn": {
    "lr": 5e-4,                        # Learning rate
    "epoch": 300,                        # Number of epochs
    "batch_size": 16,                  # Batch size
    "num_obj_queries": 6,              # Number of object queries (for AMAR models)
    "num_decoder_layers": 6,           # Decoder layers
    "d_embedding": 64,                 # Embedding dimension
    "n_layers_encoder": 4,             # Encoder layers
    "n_attention_heads": 4,            # Attention heads
    # ... more parameters
}
```


## Project Organization

### Source Code (`src/`)
- **models/**: All model implementations with their forward passes and training functions
- **data/**: Data loading, preprocessing, and dataset creation utilities
- **utils.py**: Helper functions for metrics, visualization, and data manipulation
- **train\*.py**: Training loop implementations for different model types

### Scripts (`scripts/`)
- Executable entry points for running experiments
- Import from `src/` modules
- Can be run from project root

### Configuration (`configs/`)
- All experimental settings and hyperparameters
- Modify `preset.py` for different experiments
- No hard-coded paths in source code

### Results (`results/`)
- **checkpoints/**: Trained model weights (.pth files)
- **metrics/**: Performance metrics in JSON format
- **figures/**: Generated visualizations and plots

## Monitoring with Weights & Biases

The project uses Weights & Biases (wandb) for experiment tracking:

1. Login to wandb (first time only):
```bash
wandb login
```

2. Experiments are automatically logged during training
3. View results at: https://wandb.ai/your-username/your-project

## Output

After running an experiment, you'll see:
- Model architecture summary
- Training progress with loss/metrics
- Final results (Precision, Recall, F1-Score, Accuracy)
- Results saved to `results/metrics/result.json`
- Model checkpoints in `results/checkpoints/` (if `save_model: True`)

