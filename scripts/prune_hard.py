# Harder pruning test: tight budgets and large start perturbations, recording every pose estimate so success rates
# can be computed at any threshold. Compares pruned maps with the control (full map, same fine-tuning, no pruning).
#   uv run python scripts/prune_hard.py runs/playroom_photometric_seed42 --tag hard
# Method "mcmc" is the budget-at-training baseline: no pruning, a map trained from scratch with gsplat's MCMCStrategy
# capped at the same Gaussian count, for as many steps as the pruned maps got in total (training + fine-tuning):
#   uv run python scripts/prune_hard.py runs/playroom_photometric_seed42 --methods mcmc --no-control --tag hard_mcmc
# Writes RUN_FOLDER/prune_hard[_TAG].json: one entry per map with its PSNR and, per perturbation, the translation and
# heading errors (in pixel steps) and localizer status of every start.

import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # to import compare_prune
import compare_prune as cp  # noqa: E402

import colmap  # noqa: E402
from gaussian import dataset, gaussian, localization, renderer, trainer  # noqa: E402
from gsplat import MCMCStrategy  # noqa: E402
from torch.nn import functional  # noqa: E402

parser = argparse.ArgumentParser(description="Tight budgets and large start perturbations.")
parser.add_argument("run_folder", type=pathlib.Path)
parser.add_argument("--keep", type=float, nargs="+", default=[0.05, 0.02, 0.01])
parser.add_argument("--methods", nargs="+", default=["visual", "pose", "both", "pup"], choices=(*cp.METHODS, "mcmc"))
parser.add_argument("--perturb-pixels", type=float, nargs="+", default=[10.0, 30.0, 50.0])
parser.add_argument("--starts", type=int, default=5, help="perturbed starts per test view and perturbation")
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--finetune", type=int, default=5000)
parser.add_argument("--limit", type=int, default=None, help="use at most this many test views")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--tag", default="")
parser.add_argument("--no-control", action="store_true", help="skip the fine-tuned full-map control")
parser.add_argument(
    "--mcmc-iterations", type=int, default=None, help="MCMC training steps (default: run's iterations + rounds x finetune)"
)
args = parser.parse_args()
suffix = f"_{args.tag}" if args.tag else ""
levels = (4, 2, 1)

config = json.loads((args.run_folder / "config.json").read_text())
data_folder = pathlib.Path(config["data_folder"])
full = gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
train_views, test_views = dataset.load_split(
    colmap.load(colmap.find(data_folder)), data_folder, config["test_every"], gaussian.DEVICE
)
views = test_views[: args.limit]
steps = localization.pixel_steps(full, train_views)


@torch.no_grad()
def evaluate(g: gaussian.Gaussian) -> dict:
    localization.estimate_pose(g, views[0], torch.zeros_like(steps), steps, downscale_levels=levels)  # warm-up
    result: dict = {"test_psnr": sum(trainer.psnr(renderer.render_view(g, v)[0][0], v.target()) for v in views) / len(views)}
    for pixels in args.perturb_pixels:
        # same starts for every map: the generator depends only on the seed and the perturbation
        generator = torch.Generator().manual_seed(args.seed * 1000 + int(pixels))
        rows = []
        for view in views:
            for _ in range(args.starts):
                start = pixels * steps * (2 * torch.rand(3, generator=generator) - 1).to(steps)
                estimate = localization.estimate_pose(g, view, start, steps, downscale_levels=levels)
                rows.append(
                    {
                        "view": view.name,
                        "error_px": (estimate.offset[:2].norm() / steps[0]).item(),
                        "heading_px": (estimate.offset[2].abs() / steps[2]).item(),
                        "start_px": (start[:2].norm() / steps[0]).item(),
                        "status": estimate.status,
                        "seconds": estimate.seconds,
                    }
                )
        result[str(int(pixels))] = rows
    return result


def summary(name: str, kept: float, g: gaussian.Gaussian, result: dict) -> str:
    parts = [f"{name:>8} {kept:>4.0%} {len(g):>8,} | PSNR {result['test_psnr']:.2f}"]
    for pixels in args.perturb_pixels:
        errors = torch.tensor([r["error_px"] for r in result[str(int(pixels))]])
        parts.append(f"{int(pixels)}px: med {errors.median():.2f} ok<2px {(errors < 2).float().mean():.0%}")
    return " | ".join(parts)


output_file = args.run_folder / f"prune_hard{suffix}.json"
results: list[dict] = []


def record(name: str, kept: float, g: gaussian.Gaussian) -> None:
    result = evaluate(g)
    results.append({"method": name, "kept": kept, "num_gaussians": len(g), **result})
    output_file.write_text(json.dumps(results))  # after every map, so partial results survive
    print(summary(name, kept, g, result), flush=True)


def train_mcmc(cap: int, iterations: int, seed: int) -> gaussian.Gaussian:
    # gsplat's MCMC densification (Kheradmand et al., NeurIPS 2024) with cap_max = budget. Same L1 loss, optimizer
    # and learning rates as trainer.Trainer, plus the opacity and scale regularizers gsplat uses with MCMC (0.01 each).
    # The SfM initialization is randomly subsampled to the cap when it has more points.
    import random

    torch.manual_seed(seed)
    reconstruction = colmap.load(colmap.find(data_folder))
    g = gaussian.Gaussian.from_reconstruction(reconstruction).to(gaussian.DEVICE)
    if len(g) > cap:
        g = cp.keep_top(g, torch.rand(len(g), device=g.means.device), cap)
        g = gaussian.Gaussian(**{name: value.clone() for name, value in g.params.items()})
    scene_scale = trainer.compute_scene_scale(train_views)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
    optimizers = {name: torch.optim.Adam([p], lr=lrs[name], eps=1e-15) for name, p in g.params.items()}
    strategy = MCMCStrategy(cap_max=cap, refine_stop_iter=int(0.75 * iterations), verbose=False)
    strategy.check_sanity(g.params, optimizers)
    state = strategy.initialize_state()
    rng = random.Random(seed)
    for step in range(iterations):
        view = rng.choice(train_views)
        for optimizer in optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        renders, _alphas, info = renderer.render_view(g, view)
        loss = functional.l1_loss(renders[0], view.target())
        loss = loss + 0.01 * torch.sigmoid(g.params["opacities"]).mean() + 0.01 * torch.exp(g.params["scales"]).mean()
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
        strategy.step_post_backward(g.params, optimizers, state, step, info, lr=lrs["means"])
    return g


start_time = time.perf_counter()
if not args.no_control:
    control = cp.keep_top(full, torch.ones(len(full), device=full.means.device), len(full))
    for round_index in range(args.rounds):  # same as prune_control.py
        torch.manual_seed(args.seed)
        cp.finetune(control, train_views, args.finetune, args.seed + round_index)
    record("control", 1.0, control)
    del control

for method in args.methods:
    if method == "mcmc":
        iterations = args.mcmc_iterations or config["iterations"] + args.rounds * args.finetune
        for fraction in args.keep:
            record("mcmc", fraction, train_mcmc(max(1, round(fraction * len(full))), iterations, args.seed))
        continue
    scores = cp.method_scores(method, full, train_views, steps)
    for fraction in args.keep:
        pruned = cp.prune(full, method, fraction, train_views, steps, args.finetune, args.rounds, args.seed, scores)
        record(method, fraction, pruned)
print(f"Wrote {output_file} in {(time.perf_counter() - start_time) / 60:.0f} min")
