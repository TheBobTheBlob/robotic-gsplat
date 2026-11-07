import argparse
import dataclasses
import json
import pathlib
import random
import time

import torch

import colmap

from . import dataset, gaussian, renderer, trainer

__all__ = ["dataset", "gaussian", "renderer", "trainer"]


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

    metrics: dict[str, float | None] = {
        "train_psnr": model_trainer.evaluate(train_views),
        "test_psnr": model_trainer.evaluate(test_views) if test_views else None,
        "num_gaussians": float(len(gaussians)),
        "training_seconds": time.perf_counter() - start,
    }

    gaussians.save(args.output_folder / "gaussians.pt")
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
