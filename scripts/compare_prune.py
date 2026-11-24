"""At the same Gaussian count, which way of choosing the Gaussians to keep localizes best?

    uv run python scripts/prune_compare.py runs/playroom_photometric

Takes a trained run and, for each budget, prunes it four ways, fine-tunes each pruned map for a few hundred
photometric steps with the count frozen, and localizes the held-out views from the same perturbed starts.

  opacity  keep the most opaque Gaussians (the baseline budget_sweep.py used)
  visual   keep the Gaussians that contribute most to the rendered training images (total blending weight)
  pose     keep the Gaussians whose removal would lose the most pose information, estimated to first order
           from the information matrix J^T J of each training view
  both     the average of the visual and pose rankings
"""

import argparse
import json
import pathlib
import random

import torch

import colmap
from gaussian import dataset, gaussian, localization, renderer, trainer

METHODS = ("opacity", "visual", "pose", "both")


def visual_scores(gaussians: gaussian.Gaussian, views: list[dataset.View], downscale: int = 2) -> torch.Tensor:
    """Total blending weight of each Gaussian over the views: how much of the images it paints.

    A rendered pixel is sum_i weight_i * color_i, so the gradient of the summed image with respect to a
    Gaussian's color is exactly the sum of its blending weights over all pixels.
    """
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
    """First-order estimate of the pose information lost by removing each Gaussian, summed over the views.

    For each view, S = -log trace(translation block of (J^T J)^-1) measures how sharply the image pins down
    the camera's position. Removing Gaussian i changes S by about -opacity_i * dS/d(opacity_i). The gradient
    arrives on the opacity logit, hence the division by (1 - opacity).
    """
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
    """0 for the lowest score up to 1 for the highest."""
    return scores.argsort().argsort().float() / max(1, len(scores) - 1)


def keep_top(gaussians: gaussian.Gaussian, scores: torch.Tensor, count: int) -> gaussian.Gaussian:
    keep = scores.topk(count).indices
    return gaussian.Gaussian(**{name: value.detach()[keep].clone() for name, value in gaussians.params.items()})


def finetune(gaussians: gaussian.Gaussian, views: list[dataset.View], iterations: int, seed: int) -> None:
    """Photometric training with the Gaussian count frozen."""
    if iterations <= 0:
        return
    model_trainer = trainer.Trainer(gaussians=gaussians, views=views)
    model_trainer.strategy.refine_stop_iter = 0  # no densification or pruning: the budget stays exact
    rng = random.Random(seed)
    for _ in range(iterations):
        model_trainer.step(rng.choice(views))


@torch.no_grad()
def evaluate(
    gaussians: gaussian.Gaussian,
    views: list[dataset.View],
    steps: torch.Tensor,
    levels: tuple[int, ...],
    starts: int,
    perturb_pixels: float,
    seed: int,
) -> dict[str, float]:
    generator = torch.Generator().manual_seed(seed)
    errors, seconds = [], []
    localization.estimate_pose(gaussians, views[0], torch.zeros_like(steps), steps, downscale_levels=levels)  # warm-up
    for view in views:
        for _ in range(starts):
            start = perturb_pixels * steps * (2 * torch.rand(3, generator=generator) - 1).to(steps)
            estimate = localization.estimate_pose(gaussians, view, start, steps, downscale_levels=levels)
            errors.append(estimate.offset[:2].norm().item())
            seconds.append(estimate.seconds)

    error = torch.tensor(errors)
    psnr = sum(trainer.psnr(renderer.render_view(gaussians, view)[0][0], view.target()) for view in views) / len(views)
    return {
        "test_psnr": psnr,
        "error_median": error.median().item(),
        "error_p75": error.quantile(0.75).item(),
        "seconds_mean": torch.tensor(seconds).mean().item(),
    }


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

    rows = []
    header = f"{'method':>8} {'kept':>5} {'Gaussians':>10} | {'test PSNR':>9} | {'error median':>12} {'p75':>8} | {'seconds':>7}"
    print(header)
    result = evaluate(full, views, steps, levels, args.starts, args.perturb_pixels, args.seed)
    print(
        f"{'full map':>8} {1:>5.0%} {len(full):>10,} | {result['test_psnr']:>9.2f} | {result['error_median']:>12.5f} {result['error_p75']:>8.5f} | {result['seconds_mean']:>7.3f}"
    )
    rows.append({"method": "full", "kept": 1.0, "num_gaussians": len(full), **result})

    for fraction in args.keep:
        count = max(1, round(fraction * len(full)))
        for method in METHODS:
            torch.manual_seed(args.seed)
            pruned = keep_top(full, scores[method], count)
            finetune(pruned, train_views, args.finetune, args.seed)
            result = evaluate(pruned, views, steps, levels, args.starts, args.perturb_pixels, args.seed)
            rows.append({"method": method, "kept": fraction, "num_gaussians": len(pruned), **result})
            print(
                f"{method:>8} {fraction:>5.0%} {len(pruned):>10,} | {result['test_psnr']:>9.2f} | {result['error_median']:>12.5f} {result['error_p75']:>8.5f} | {result['seconds_mean']:>7.3f}"
            )

    output_file = args.run_folder / "compare_prune.json"
    output_file.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {output_file}")


if __name__ == "__main__":
    main()