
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

### `extract-colmaps IMAGE_FOLDER OUTPUT_FOLDER`

Builds an undistorted COLMAP reconstruction from a folder of photos. `OUTPUT_FOLDER` can be passed straight to `train-gaussians`; COLMAP's working files are kept in `OUTPUT_FOLDER/colmap/`.

### `train-gaussians DATA_FOLDER RUN_FOLDER`

Trains a photometric 3DGS map (5000 steps by default). `DATA_FOLDER` must contain `images/` and either `sparse/0/` or `sparse/`. Every 8th photo is held out for testing (`--test-every`). Results are written to `RUN_FOLDER`: `gaussians.pt` (the map), `metrics.json` (train and test PSNR), `history.json` (per-step values) and `config.json`.

### `render-gaussians RUN_FOLDER`

Renders a trained run from its photos' viewpoints into `RUN_FOLDER/renders/SPLIT/`. It rebuilds the train/test split from the run's `config.json`, so `--split test` (the default) always means photos the map never trained on.

### `localize-gaussians RUN_FOLDER`

Estimates the camera pose for each photo in a trained run. It localizes the test split by default and writes results to `RUN_FOLDER/localization_test.json`. Use `--split train` or `--split all` to select another split, `--limit` to cap the number of photos, or `--output` to choose a different results file.

## Typical workflow

```console
uv run train-gaussians datasets/db/playroom runs/playroom
uv run render-gaussians runs/playroom
uv run localize-gaussians runs/playroom
```

For your own photos, reconstruct them first and train on the output folder:

```console
uv run extract-colmaps path/to/photos datasets/local/myroom
uv run train-gaussians datasets/local/myroom runs/myroom
```
