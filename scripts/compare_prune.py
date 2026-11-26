# For each budget, prune a trained run four ways (opacity, visual, pose, both), fine-tune each pruned map
# with the count frozen, and compare localization on the held-out views from the same perturbed starts.
#   uv run python scripts/compare_prune.py runs/playroom_photometric

import argparse
import json
import pathlib
import random

import torch

import colmap
from gaussian import dataset, evaluation, gaussian, localization, renderer, trainer

METHODS = ("opacity", "visual", "pose", "both")


def visual_scores(gaussians: gaussian.Gaussian, views: list[dataset.View], downscale: int = 2) -> torch.Tensor:
    scores = torch.zeros(len(gaussians), device=gaussians.means.device)
    for view in views:
        gaussians.zero_grad()
        renders, _alphas, _info = renderer.render_view(gaussians, dataset.downscale(view, downscale))
        renders.sum().backward()
        grad = gaussians.params["colors"].grad
        if grad is not None:
            scores += grad[:, 0].detach().nan_to_num()
    gaussians.zero_grad()
    return scores


def pose_scores(
    gaussians: gaussian.Gaussian, views: list[dataset.View], steps: torch.Tensor, downscale: int = 4
) -> torch.Tensor:
    scores = torch.zeros(len(gaussians), device=gaussians.means.device)
    zero = torch.zeros(3, device=steps.device)
    for view in views:
        gaussians.zero_grad()
        small = dataset.downscale(view, downscale)
        j = localization.jacobian(gaussians, small.viewmat, zero, small, steps * downscale).double()
        information = j.T @ j
        if not bool(torch.isfinite(information).all()) or int(torch.linalg.matrix_rank(information)) < 3:
            continue

        (-torch.log(torch.linalg.inv(information)[:2, :2].trace())).backward()
        grad = gaussians.params["opacities"].grad
        if grad is not None:
            scores += (grad.detach() / (1 - gaussians.opacities.detach()).clamp_min(1e-4)).nan_to_num()
    gaussians.zero_grad()
    return scores


def ranks(scores: torch.Tensor) -> torch.Tensor:
    return scores.argsort().argsort().float() / max(1, len(scores) - 1)


def keep_top(gaussians: gaussian.Gaussian, scores: torch.Tensor, count: int) -> gaussian.Gaussian:
    keep = scores.topk(count).indices
    return gaussian.Gaussian(**{name: value.detach()[keep].clone() for name, value in gaussians.params.items()})


def finetune(gaussians: gaussian.Gaussian, views: list[dataset.View], iterations: int, seed: int) -> None:
    if iterations <= 0:
        return
    model_trainer = trainer.Trainer(gaussians=gaussians, views=views)
    model_trainer.strategy.refine_stop_iter = 0  # no densification or pruning: the budget stays exact
    rng = random.Random(seed)
    for _ in range(iterations):
        model_trainer.step(rng.choice(views))


@torch.no_grad()
def test_psnr(gaussians: gaussian.Gaussian, views: list[dataset.View]) -> float:
    return sum(trainer.psnr(renderer.render_view(gaussians, view)[0][0], view.target()) for view in views) / len(views)


def localize(
    gaussians: gaussian.Gaussian,
    views: list[dataset.View],
    steps: torch.Tensor,
    levels: tuple[int, ...],
    starts: int,
    perturb_pixels: float,
    seed: int,
) -> dict[str, float]:
    # untimed warm-up: one-time CUDA setup
    localization.estimate_pose(gaussians, views[0], torch.zeros_like(steps), steps, downscale_levels=levels)
    trials = evaluation.run_trials(
        gaussians,
        views,
        steps,
        starts=starts,
        perturbation=perturb_pixels,
        distribution="uniform",
        include_reference=False,
        seed=seed,
        downscale_levels=levels,
    )
    stats = evaluation.summarize(trials)["from_perturbed_pose"]
    return {"test_psnr": test_psnr(gaussians, views), "error_median": stats["error_median"], "error_p75": stats["error_p75"], "seconds_mean": stats["seconds_mean"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ways of choosing which Gaussians to keep.")
    parser.add_argument("run_folder", type=pathlib.Path, help="run folder with config.json and gaussians.pt")
    parser.add_argument(
        "--keep", type=float, nargs="+", default=[0.25, 0.1], help="fractions to keep (default: 0.25 0.1)"
    )
    parser.add_argument("--finetune", type=int, default=300, help="photometric steps after pruning (default: 300)")
    parser.add_argument("--levels", type=int, nargs="+", default=[4, 2, 1], help="localizer downscale levels")
    parser.add_argument("--starts", type=int, default=3, help="perturbed starts per view (default: 3)")
    parser.add_argument("--perturb-pixels", type=float, default=10.0, help="start perturbation in pixels (default: 10)")
    parser.add_argument("--limit", type=int, default=None, help="use at most this many test views")
    parser.add_argument("--seed", type=int, default=0, help="seed for fine-tuning and starts (default: 0)")
    args = parser.parse_args()

    config = json.loads((args.run_folder / "config.json").read_text())
    data_folder = pathlib.Path(config["data_folder"])
    levels = tuple(args.levels)

    full = gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
    reconstruction = colmap.load(colmap.find(data_folder))
    train_views, test_views = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)
    views = test_views[: args.limit]
    steps = localization.pixel_steps(full, train_views)

    visual = visual_scores(full, train_views)
    pose = pose_scores(full, train_views, steps)
    scores = {
        "opacity": full.opacities.detach(),
        "visual": visual,
        "pose": pose,
        "both": ranks(visual) + ranks(pose),
    }

    rows: list[dict[str, float | str]] = []
    result = localize(full, views, steps, levels, args.starts, args.perturb_pixels, args.seed)
    rows.append({"method": "full", "kept": 1.0, "num_gaussians": len(full), **result})

    for fraction in args.keep:
        count = max(1, round(fraction * len(full)))
        for method in METHODS:
            torch.manual_seed(args.seed)
            pruned = keep_top(full, scores[method], count)
            finetune(pruned, train_views, args.finetune, args.seed)
            result = localize(pruned, views, steps, levels, args.starts, args.perturb_pixels, args.seed)
            rows.append({"method": method, "kept": fraction, "num_gaussians": len(pruned), **result})

    columns = {"method": "", "kept": "", "num_gaussians": "", "test_psnr": ".2f", "error_median": ".5f", "error_p75": ".5f", "seconds_mean": ".3f"}
    print(evaluation.format_table(rows, columns))
    evaluation.save_rows(args.run_folder / "compare_prune.json", rows)


if __name__ == "__main__":
    main()