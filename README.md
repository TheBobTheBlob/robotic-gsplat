
# Robotic Control Optimized Gaussian Splatting

This repository contains code related to finding a robotic-control optimized gaussian splatting pipeline. The goal is to train 3D Gaussian Splatting (3DGS) maps that minimize the pose uncertainty of a ground vehicle's camera-based localization while keeping each pose estimate under an execution-time budget, instead of optimizing for visual quality alone.

## Requirements

- Linux with an NVIDIA GPU (developed on Ubuntu 24.04 with an RTX PRO 4000 Blackwell)
- [uv](https://docs.astral.sh/uv/)
- A CUDA toolkit matching PyTorch's CUDA version (12.8 used during development), used by gsplat to compile its kernels

Make sure the CUDA toolkit is on your path:

```console
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

`uv` makes dependency management and setup very easy. All packages can be downloaded with

```console
uv sync
```

## Dataset

You can download 4 datasets full of images from the original [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) paper [here](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip). It contains `drjohnson`, `playroom`, `train`, and `truck`.


## Commands

All commands are run with `uv run <command>`. Add `--help` to any command for the full list of options.

| Command | Purpose |
| --- | --- |
| [`extract-colmaps`](#extract-colmaps) | Build a COLMAP reconstruction |
| [`train-gaussians`](#train-gaussians) | Train a 3D Gaussian Splatting map |
| [`render-gaussians`](#render-gaussians) | Render map viewpoints |
| [`localize-gaussians`](#localize-gaussians) | Estimate camera poses |
| [`calibrate-kappa`](#calibrate-kappa) | Calibrate covariance inflation |
| [`export-gaussians`](#export-gaussians) | Export a map as a `.ply` file |

### `extract-colmaps`

**Usage**

```console
uv run extract-colmaps IMAGE_FOLDER OUTPUT_FOLDER
```

Builds an undistorted COLMAP reconstruction from a folder of photos. `OUTPUT_FOLDER` can be passed straight to `train-gaussians`; COLMAP's working files are kept in `OUTPUT_FOLDER/colmap/`.

### `train-gaussians`

**Usage**

```console
uv run train-gaussians DATA_FOLDER RUN_FOLDER
```

Trains a photometric 3DGS map (5000 steps by default). `DATA_FOLDER` must contain `images/` and either `sparse/0/` or `sparse/`. Every 8th photo is held out for testing (`--test-every`). Results are written to `RUN_FOLDER`: `gaussians.pt`, `metrics.json`, `history.json`, and `config.json`.

### `render-gaussians`

**Usage**

```console
uv run render-gaussians RUN_FOLDER
```

Renders a trained run from its photos' viewpoints into `RUN_FOLDER/renders/SPLIT/`. It rebuilds the train/test split from the run's `config.json`; `--split test` (the default) renders photos the map never trained on.

### `localize-gaussians`

**Usage**

```console
uv run localize-gaussians RUN_FOLDER
```

Estimates the camera pose for each photo in a trained run. It localizes the test split by default and writes results to `RUN_FOLDER/localization_test.json`. Use `--split train` or `--split all` to select another split, `--limit` to cap the number of photos, or `--output` to choose a different results file.

### `calibrate-kappa`

**Usage**

```console
uv run calibrate-kappa RUN_FOLDER
```

Calibrates the covariance inflation factor for localization using perturbed test views by default. Use `--split train` to calibrate on training views instead. It writes the calibration report to `RUN_FOLDER/kappa.json` by default. Use `--trials`, `--max-views`, and `--perturbation` to control the calibration, or `--output` to choose a different results file.

### `export-gaussians`

**Usage**

```console
uv run export-gaussians RUN_FOLDER
```

Exports a trained run's map to `RUN_FOLDER/gaussians.ply` by default. Use `--output` to choose a different `.ply` file.

## Typical workflow

```console
uv run train-gaussians datasets/db/playroom runs/playroom
uv run render-gaussians runs/playroom
uv run localize-gaussians runs/playroom
uv run calibrate-kappa runs/playroom
```

For your own photos, reconstruct them first and train on the output folder:

```console
uv run extract-colmaps path/to/photos datasets/local/myroom
uv run train-gaussians datasets/local/myroom runs/myroom
```

## Pruning study

Compares six ways of choosing which Gaussians to keep when a trained map is pruned to a fixed budget (opacity, visual contribution, pose information `JᵀJ`, visual + pose, [PUP 3D-GS](https://pup3dgs.github.io/) sensitivity, and PUP + pose), by localization accuracy from perturbed starts, test PSNR and render speed. Everything can be rerun with one command from the repository root:

```console
bash scripts/reproduce_pruning.sh
```

It needs the playroom photos in `datasets/db/playroom`, and skips steps whose results already exist. Settings are environment variables, for example `SEEDS="42" REPEATS=1 ROUNDS=1 FINETUNE=300 TAG=one_shot bash scripts/reproduce_pruning.sh` for one-shot pruning on one seed. The script runs, in order:

| Step | Script | Writes |
| --- | --- | --- |
| Train one 10k-iteration photometric map per seed | `scripts/run_study.py` | `runs/playroom_photometric_seedN/` |
| Prune six ways at 25% and 10%, with fine-tuning, `REPEATS` times per seed | `scripts/prune_with_renders.py` | `compare_prune_TAG.json`, `prune_renders_TAG/`, `pruned_TAG/*.pt` |
| Control: fine-tune the full map the same way, without pruning, once per repeat | `scripts/prune_control.py` | `control_TAG.json` |
| Render speed and `.ply` export of every map | `scripts/prune_fps.py --ply` | `prune_fps_TAG.json`, `pruned_TAG/*.ply` |
| Shareable table and collage, pooling seeds and repeats | `scripts/prune_figures.py` | `runs/table_prune_TAG.png`, `runs/collage_prune_TAG_VIEW.png` |

The default settings (`--rounds 2 --finetune 5000`) follow PUP 3D-GS's protocol: for a 10% budget, prune 80%, fine-tune, rescore, prune 50%, fine-tune. Compare pruned maps with the control rather than with the original full map, since they receive the same extra training.

Fine-tuning on the GPU is not deterministic, so rerunning the same command gives slightly different maps. On playroom, repeated control runs on one seed varied by about ±0.0008 in median localization error, which is as large as most differences between pruning methods. That is why each seed is pruned several times (`REPEATS`, default 3; repeats are tagged `TAG_r2`, `TAG_r3`, ...) and the figures report the mean ± standard error over all seeds and repeats.

### Tight budgets and the report's numbers

`scripts/prune_hard.py` pushes the budget to 5%, 2% and 1% and starts the localizer up to 50 pixels away, recording every estimate; `--methods mcmc` adds a map trained from scratch with gsplat's MCMC strategy capped at the same count. The report's tables were made with tags `hard`, `hard_r2`, `hard_puppose`, `hard_puppose_r2`, `hard_mcmc` and `hard_mcmc_r2` on seeds 42–44; `scripts/prune_hard_figures.py` draws them.

Two scripts regenerate what the final report shows:

```console
uv run python scripts/report_tables.py runs
uv run python scripts/report_renders.py runs/playroom_photometric_seed42 DSC05763 --output renders_1pct.jpg
```

`report_tables.py` pools the training-loss runs (`playroom_{photometric,information,step}_seed{42,43,44}`, `playroom_uncertainty`), the PUP-protocol pruning runs and the tight-budget runs into the report's Tables 2–4 and charts, with means, standard errors and paired t-tests, and writes them to `runs/report_tables.json`. `report_renders.py` prunes one map to 1% with the visual, PUP and visual + pose scores and renders one test view next to the photo and the control (the report's render figure).
