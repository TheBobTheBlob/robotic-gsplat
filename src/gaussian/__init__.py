import argparse
import dataclasses
import json
import math
import pathlib
import random
import time

import numpy as np
import torch

import colmap

from . import dataset, evaluation, gaussian, localization, losses, renderer, trainer

__all__ = ["dataset", "evaluation", "gaussian", "localization", "losses", "renderer", "trainer"]


def train_gaussians() -> None:
    parser = argparse.ArgumentParser(description="Train a photometric 3D Gaussian Splatting map.")
    parser.add_argument("data_folder", type=pathlib.Path, help="dataset folder containing images/ and sparse/")
    parser.add_argument("output_folder", type=pathlib.Path, help="run folder to write, e.g. runs/playroom")
    parser.add_argument("--iterations", type=int, default=5_000, help="training steps (default: 5000)")
    parser.add_argument(
        "--test-every",
        type=int,
        default=8,
        help="hold out every n-th view for testing; 0 trains on all views (default: 8)",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    args = parser.parse_args()

    args.output_folder.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, pathlib.Path) else value for key, value in vars(args).items()}
    (args.output_folder / "config.json").write_text(json.dumps(config, indent=2))

    torch.manual_seed(args.seed)
    reconstruction = colmap.load(colmap.find(args.data_folder))
    gaussians = gaussian.Gaussian.from_reconstruction(reconstruction).to(gaussian.DEVICE)
    train_views, test_views = dataset.load_split(reconstruction, args.data_folder, args.test_every, gaussian.DEVICE)

    model_trainer = trainer.Trainer(gaussians=gaussians, views=train_views)
    rng = random.Random(args.seed)
    view_order = list(range(len(train_views)))
    history: list[trainer.TrainerStep] = []
    start = time.perf_counter()

    for step in range(args.iterations):
        if step % len(view_order) == 0:
            rng.shuffle(view_order)

        history.append(model_trainer.step(train_views[view_order[step % len(view_order)]]))

    training_seconds = time.perf_counter() - start
    metrics: dict[str, float | None] = {
        "train_psnr": model_trainer.evaluate(train_views),
        "test_psnr": model_trainer.evaluate(test_views) if test_views else None,
        "num_gaussians": float(len(gaussians)),
        "training_seconds": training_seconds,
    }

    gaussians.save(args.output_folder / "gaussians.pt")
    gaussians.save_ply(args.output_folder / "gaussians.ply")
    (args.output_folder / "history.json").write_text(json.dumps([dataclasses.asdict(item) for item in history]))
    (args.output_folder / "metrics.json").write_text(json.dumps(metrics))


def render_gaussians() -> None:
    parser = argparse.ArgumentParser(description="Render a trained run from the viewpoints of its photos.")
    parser.add_argument("run_folder", type=pathlib.Path, help="run folder written by train-gaussians")
    parser.add_argument(
        "--split", choices=["train", "test", "all"], default="test", help="views to render (default: test)"
    )
    parser.add_argument("--limit", type=int, default=None, help="render at most this many views")
    parser.add_argument(
        "--output", type=pathlib.Path, default=None, help="image folder (default: RUN_FOLDER/renders/SPLIT)"
    )
    args = parser.parse_args()

    config = json.loads((args.run_folder / "config.json").read_text())
    data_folder = pathlib.Path(config["data_folder"])
    output_folder = args.output or args.run_folder / "renders" / args.split

    gaussians = gaussian.Gaussian.load(args.run_folder / "gaussians.pt").to(gaussian.DEVICE)
    reconstruction = colmap.load(colmap.find(data_folder))
    train_views, test_views = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)

    views = {"train": train_views, "test": test_views, "all": train_views + test_views}[args.split][: args.limit]
    if not views:
        raise ValueError(f"No {args.split} views to render")

    output_folder.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for view in views:
            renders, _, _ = renderer.render_view(gaussians, view)
            renderer.tensor_to_image(renders[0]).save(output_folder / f"{pathlib.Path(view.name).stem}.png")


def localize_gaussians() -> None:
    parser = argparse.ArgumentParser(description="Estimate the pose of each photo in a split against a trained run.")
    parser.add_argument("run_folder", type=pathlib.Path, help="run folder written by train-gaussians")
    parser.add_argument(
        "--split", choices=["train", "test", "all"], default="test", help="views to localize (default: test)"
    )
    parser.add_argument("--limit", type=int, default=None, help="localize at most this many views")
    parser.add_argument(
        "--output", type=pathlib.Path, default=None, help="results file (default: RUN_FOLDER/localization_SPLIT.json)"
    )
    parser.add_argument(
        "--starts", type=int, default=3, help="perturbed starts per view, besides the reference pose (default: 3)"
    )
    parser.add_argument(
        "--perturb-pixels", type=float, default=10.0, help="size of the start perturbation in pixels (default: 10)"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the perturbed starts (default: 0)")
    parser.add_argument(
        "--kappa", type=float, default=1.0, help="variance inflation for reported covariances (default: 1)"
    )
    args = parser.parse_args()

    config = json.loads((args.run_folder / "config.json").read_text())
    data_folder = pathlib.Path(config["data_folder"])
    output_file = args.output or args.run_folder / f"localization_{args.split}.json"

    gaussians = gaussian.Gaussian.load(args.run_folder / "gaussians.pt").to(gaussian.DEVICE)
    reconstruction = colmap.load(colmap.find(data_folder))
    train_views, test_views = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)

    views = {"train": train_views, "test": test_views, "all": train_views + test_views}[args.split][: args.limit]
    if not views:
        raise ValueError(f"No {args.split} views to localize")

    steps = localization.pixel_steps(gaussians, train_views)

    # untimed warm-up: one-time CUDA setup
    localization.estimate_pose(gaussians, views[0], torch.zeros(3, device=gaussian.DEVICE), steps)

    results = localization.localize_views(
        gaussians, views, steps, args.starts, args.perturb_pixels, args.seed, variance_inflation=args.kappa
    )
    summary = localization.summarize(results)

    output_file.write_text(json.dumps(results))
    output_file.with_name(f"{output_file.stem}_summary.json").write_text(json.dumps(summary))
    print(localization.format_summary(summary))


def calibrate_kappa() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the variance inflation factor kappa of a trained run.")
    parser.add_argument("run_folder", type=pathlib.Path, help="run folder written by train-gaussians")
    parser.add_argument("--trials", type=int, default=10, help="perturbed starts per view (default: 10)")
    parser.add_argument("--max-views", type=int, default=20, help="use at most this many training views (default: 20)")
    parser.add_argument("--fd-step", type=float, default=1e-3, help="finite difference step (default: 1e-3)")
    parser.add_argument(
        "--perturbation", type=float, default=5.0, help="initial error std in finite difference step units (default: 5)"
    )
    parser.add_argument(
        "--output", type=pathlib.Path, default=None, help="results file (default: RUN_FOLDER/kappa.json)"
    )
    args = parser.parse_args()

    config = json.loads((args.run_folder / "config.json").read_text())
    data_folder = pathlib.Path(config["data_folder"])
    output_file = args.output or args.run_folder / "kappa.json"

    reconstruction = colmap.load(colmap.find(data_folder))
    train_views, _ = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)
    gaussians = gaussian.Gaussian.load(args.run_folder / "gaussians.pt").to(gaussian.DEVICE)

    scale = trainer.compute_scene_scale(train_views)
    steps = torch.tensor([args.fd_step * scale, args.fd_step * scale, args.fd_step], device=gaussian.DEVICE)
    views = train_views[:: max(1, len(train_views) // args.max_views)]
    trials = evaluation.monte_carlo_localization(
        gaussians,
        views,
        steps,
        tuple(args.perturbation * float(s) for s in steps.cpu()),
        args.trials,
        0,
        3 * float(steps[0]),
        math.degrees(3 * float(steps[2])),
    )
    kappa = evaluation.calibrate_variance_inflation(trials)
    nees = np.array([t.nees for t in trials if t.success and math.isfinite(t.nees)])
    report = {
        "kappa": kappa,
        "num_trials": len(trials),
        "num_successful": int(nees.size),
        "nees_mean": float(nees.mean()) if nees.size else None,
        "nees_median": float(np.median(nees)) if nees.size else None,
        "nees_quantiles_10_50_90": np.quantile(nees, [0.1, 0.5, 0.9]).tolist() if nees.size else None,
        "note": "chi-square(3): mean 3, median 2.37; kappa rescales the covariance so that mean NEES = 3",
    }
    output_file.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def export_gaussians() -> None:
    parser = argparse.ArgumentParser(description="Export a trained run's map to a standard 3DGS .ply file.")
    parser.add_argument("run_folder", type=pathlib.Path, help="run folder written by train-gaussians")
    parser.add_argument(
        "--output", type=pathlib.Path, default=None, help="ply file to write (default: RUN_FOLDER/gaussians.ply)"
    )
    args = parser.parse_args()

    output_file = args.output or args.run_folder / "gaussians.ply"
    gaussians = gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
    gaussians.save_ply(output_file)
    print(f"Exported {len(gaussians):,} Gaussians to {output_file}")
