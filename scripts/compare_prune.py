# For each budget, prune a trained run six ways (opacity, visual, pose, both, pup, pup_pose), fine-tune each pruned map
# with the count frozen, and compare localization on the held-out views from the same perturbed starts.
#   uv run python scripts/compare_prune.py runs/playroom_photometric

import argparse
import json
import pathlib
import random

import torch

import colmap
from gaussian import dataset, gaussian, localization, renderer, trainer

METHODS = ("opacity", "visual", "pose", "both", "pup", "pup_pose")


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


def pup_scores(
    gaussians: gaussian.Gaussian, views: list[dataset.View], downscale: int = 4, probes: int = 32, seed: int = 0
) -> torch.Tensor:
    # PUP 3D-GS sensitivity (Hanson et al., CVPR 2025, Eqs. 8-10): U_i = log det H_i, where H_i is the 6x6 Fisher
    # block sum_pixels grad_{x_i,s_i} I_p grad_{x_i,s_i} I_p^T over the training views. x_i is the mean and s_i the
    # raw (log) scale, as in the original 3D-GS code. Rendering at 1/downscale resolution gives PUP's patch-wise
    # approximation (they use 4x4 patches). Instead of one backward pass per pixel, H_i is estimated with
    # Rademacher probes: for v with independent +-1 entries, E[(J_i^T v)(J_i^T v)^T] = J_i^T J_i.
    means, log_scales = gaussians.params["means"], gaussians.params["scales"]
    fisher = torch.zeros(len(gaussians), 6, 6, device=means.device, dtype=torch.float64)  # float32 underflows
    generator = torch.Generator(device=means.device).manual_seed(seed)
    for view in views:
        renders, _alphas, _info = renderer.render_view(gaussians, dataset.downscale(view, downscale))
        for probe in range(probes):
            signs = torch.randint(0, 2, renders.shape, generator=generator, device=renders.device) * 2.0 - 1.0
            grad_means, grad_scales = torch.autograd.grad(
                (renders * signs).sum(), [means, log_scales], retain_graph=probe < probes - 1
            )
            g = torch.cat([grad_means, grad_scales], dim=1).nan_to_num().double()
            fisher += g[:, :, None] * g[:, None, :]
    fisher /= probes
    sign, logdet = torch.linalg.slogdet(fisher)
    return torch.where(sign > 0, logdet, torch.full_like(logdet, -torch.inf)).float()


def all_scores(gaussians: gaussian.Gaussian, train_views: list[dataset.View], steps: torch.Tensor) -> dict[str, torch.Tensor]:
    visual = visual_scores(gaussians, train_views)
    pose = pose_scores(gaussians, train_views, steps)
    pup = pup_scores(gaussians, train_views)
    return {
        "opacity": gaussians.opacities.detach(),
        "visual": visual,
        "pose": pose,
        "both": ranks(visual) + ranks(pose),
        "pup": pup,
        "pup_pose": ranks(pup) + ranks(pose),
    }


def method_scores(
    method: str, gaussians: gaussian.Gaussian, train_views: list[dataset.View], steps: torch.Tensor
) -> torch.Tensor:
    if method == "opacity":
        return gaussians.opacities.detach()
    if method == "visual":
        return visual_scores(gaussians, train_views)
    if method == "pose":
        return pose_scores(gaussians, train_views, steps)
    if method == "pup":
        return pup_scores(gaussians, train_views)
    if method == "both":
        return ranks(visual_scores(gaussians, train_views)) + ranks(pose_scores(gaussians, train_views, steps))
    if method == "pup_pose":
        return ranks(pup_scores(gaussians, train_views)) + ranks(pose_scores(gaussians, train_views, steps))
    raise ValueError(f"unknown method {method!r}")


def prune(
    full: gaussian.Gaussian,
    method: str,
    fraction: float,
    train_views: list[dataset.View],
    steps: torch.Tensor,
    finetune_steps: int,
    rounds: int,
    seed: int,
    first_scores: torch.Tensor,
) -> gaussian.Gaussian:
    # Iterative pruning as in PUP 3D-GS: each round halves the map, the first round keeps 2^(rounds-1) x the budget,
    # so 2 rounds to 10% = prune 80%, fine-tune, rescore, prune 50%, fine-tune. rounds=1 is one-shot pruning.
    pruned, scores = full, first_scores
    for round_index in range(rounds):
        if round_index > 0:
            scores = method_scores(method, pruned, train_views, steps)
        count = max(1, round(fraction * 2 ** (rounds - 1 - round_index) * len(full)))
        torch.manual_seed(seed)
        pruned = keep_top(pruned, scores, min(count, len(pruned)))
        finetune(pruned, train_views, finetune_steps, seed + round_index)
    return pruned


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
    errors: list[float] = []
    seconds: list[float] = []
    # untimed warm-up: one-time CUDA setup
    localization.estimate_pose(gaussians, views[0], torch.zeros_like(steps), steps, downscale_levels=levels)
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
    parser.add_argument("--rounds", type=int, default=1, help="pruning rounds, each halving the map (default: 1)")
    parser.add_argument("--tag", default="", help="suffix for the output file, e.g. pup_protocol")
    args = parser.parse_args()

    config = json.loads((args.run_folder / "config.json").read_text())
    data_folder = pathlib.Path(config["data_folder"])
    levels = tuple(args.levels)

    full = gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
    reconstruction = colmap.load(colmap.find(data_folder))
    train_views, test_views = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)
    views = test_views[: args.limit]
    steps = localization.pixel_steps(full, train_views)

    scores = all_scores(full, train_views, steps)

    rows: list[dict[str, float | str]] = []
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
            pruned = prune(
                full, method, fraction, train_views, steps, args.finetune, args.rounds, args.seed, scores[method]
            )
            result = evaluate(pruned, views, steps, levels, args.starts, args.perturb_pixels, args.seed)
            rows.append({"method": method, "kept": fraction, "num_gaussians": len(pruned), **result})
            print(
                f"{method:>8} {fraction:>5.0%} {len(pruned):>10,} | {result['test_psnr']:>9.2f} | {result['error_median']:>12.5f} {result['error_p75']:>8.5f} | {result['seconds_mean']:>7.3f}"
            )

    output_file = args.run_folder / f"compare_prune{'_' + args.tag if args.tag else ''}.json"
    output_file.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {output_file}")


if __name__ == "__main__":
    main()