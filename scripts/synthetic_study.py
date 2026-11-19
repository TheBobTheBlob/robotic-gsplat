"""Controlled CPU study of configurations A-E on the synthetic room (no GPU or dataset needed).

Runs the repository's own Trainer, losses and localization code with the pure PyTorch reference
rasterizer (``renderer.use_reference_backend``). Results are written as JSON to ``--output``.

Configurations: see ``gaussian/experiments.py`` (A, B, Binfo, Bsig, C0, C, D, E).

Example:
  python scripts/synthetic_study.py --configs A B C D E --iterations 600 --output runs/synthetic
"""

import argparse
import json
import math
import pathlib
import random
import time

import torch

from gaussian import evaluation, experiments, losses, renderer, synthetic, trainer

PIXEL_STEP_TRANSLATION = 0.045  # x scene scale: ~1 px image motion at mean depth in the synthetic room
PIXEL_STEP_ROTATION = 0.0174  # rad: ~1 px for focal length 0.9 * width = 57.6 px


def held_out_views(scene: synthetic.SyntheticScene, width: int, height: int) -> list:
    """Novel viewpoints never used in training: cameras on inner (0.45) and outer (0.95) circles.

    Training cameras lie on a circle of radius 0.7, so every novel camera position differs from all
    training positions. Images use different sensor-noise seeds.
    """
    views = []
    for radius, count, seed in ((0.45, 6, 11), (0.95, 6, 12)):
        ring = synthetic.make_views(scene, num_views=count, width=width, height=height, radius=radius, seed=seed)
        for view in ring:
            view.name = f"novel_r{radius}_{view.name}"
        views.extend(ring)
    return views


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=["A", "B", "C", "D", "E"], choices=experiments.CONFIG_NAMES)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scene-seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--kappa", type=float, default=None, help="variance inflation; default: calibrate on A")
    parser.add_argument("--grad-ratio", type=float, default=0.5)
    parser.add_argument("--grad-mode", choices=["group", "element"], default="group")
    parser.add_argument("--tag", default="", help="suffix for output files, e.g. _elem")
    parser.add_argument("--objective", default="bayes_a", choices=losses.OBJECTIVES)
    parser.add_argument("--aniso-weight", type=float, default=0.1)
    parser.add_argument("--aniso-ratio", type=float, default=10.0)
    parser.add_argument("--trials", type=int, default=4, help="Monte Carlo starts per evaluation view")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("runs/synthetic"))
    args = parser.parse_args()

    renderer.use_reference_backend()
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    scene = synthetic.make_scene(seed=args.scene_seed)
    views = synthetic.make_views(scene, num_views=32, width=args.width, height=args.height, seed=args.scene_seed)
    train_views = [v for i, v in enumerate(views) if i % 8 != 0]
    test_views = [v for i, v in enumerate(views) if i % 8 == 0]
    novel_views = held_out_views(scene, args.width, args.height)
    eval_views = test_views + novel_views

    scale = trainer.compute_scene_scale(train_views)
    steps = torch.tensor([PIXEL_STEP_TRANSLATION * scale, PIXEL_STEP_TRANSLATION * scale, PIXEL_STEP_ROTATION])
    sigma0 = (2 * float(steps[0]), 2 * float(steps[1]), 2.5 * float(steps[2]))  # ~2-2.5 px initial error
    success_t, success_r = float(steps[0]), math.degrees(float(steps[2]))  # within one pixel-equivalent
    loc_kwargs = {
        "steps": steps,
        "trials_per_view": args.trials,
        "seed": 1234,
        "success_translation": success_t,
        "success_rotation_deg": success_r,
        "downscale_levels": (2, 1),
        "max_iterations": 15,
    }

    kappa = args.kappa
    for name in args.configs:
        if name != "A" and kappa is None:
            calib = json.loads((args.output / "A.json").read_text()).get("calibrated_kappa")
            kappa = float(calib) if calib and math.isfinite(calib) else 1.0
        settings = experiments.ExperimentSettings(
            iterations=args.iterations,
            steps=tuple(float(x) for x in steps),
            kappa=kappa or 1.0,
            grad_ratio=args.grad_ratio,
            grad_mode=args.grad_mode,
            objective=args.objective,
            aniso_weight=args.aniso_weight,
            aniso_ratio=args.aniso_ratio,
            step_scale=sigma0,
        )
        terms, ratio = experiments.build_loss_terms(name, settings, torch.device("cpu"))
        gaussians = synthetic.initial_map(scene, seed=args.scene_seed)
        model = trainer.Trainer(
            gaussians,
            train_views,
            terms,
            aux_grad_ratio=ratio,
            strategy={"verbose": False},
            aux_grad_mode=args.grad_mode,
        )
        rng = random.Random(args.seed)
        order = list(range(len(train_views)))
        history = []
        start = time.perf_counter()
        for step in range(args.iterations):
            if step % len(order) == 0:
                rng.shuffle(order)
            history.append(model.step(train_views[order[step % len(order)]]))
        train_seconds = time.perf_counter() - start

        result: dict = {
            "config": name + args.tag,
            "grad_mode": args.grad_mode,
            "grad_ratio": ratio,
            "iterations": args.iterations,
            "train_seconds": train_seconds,
            "kappa": kappa,
        }
        result["train"] = evaluation.reconstruction_metrics(gaussians, train_views)
        result["test"] = evaluation.reconstruction_metrics(gaussians, test_views)
        result["novel"] = evaluation.reconstruction_metrics(gaussians, novel_views)
        result["geometry"] = evaluation.geometry_metrics(gaussians, scale)
        result["uncertainty_eval"] = [
            {"view": v.name, **evaluation.uncertainty_at_reference(gaussians, v, steps)} for v in eval_views
        ]
        trials = evaluation.monte_carlo_localization(gaussians, eval_views, sigma0=sigma0, **loc_kwargs)
        result["localization"] = evaluation.summarize_trials(trials)
        wide = evaluation.monte_carlo_localization(
            gaussians, eval_views, sigma0=tuple(2 * s for s in sigma0), **{**loc_kwargs, "seed": 4321}
        )
        result["localization_wide"] = evaluation.summarize_trials(wide)
        if name == "A":
            calib_trials = evaluation.monte_carlo_localization(
                gaussians, train_views[::3], sigma0=sigma0, **{**loc_kwargs, "seed": 999}
            )
            result["calibrated_kappa"] = evaluation.calibrate_variance_inflation(calib_trials)
            result["calibration_summary"] = evaluation.summarize_trials(calib_trials)
        failures = {}
        for term in terms:
            failures.update(getattr(term, "failures", {}))
        result["loss_failures"] = failures
        result["nonfinite_aux_gradients"] = model.nonfinite_aux_gradients
        result["history"] = [
            {
                "it": h.iteration,
                "loss": h.loss,
                "photo": h.photometric_loss,
                "psnr": h.psnr,
                "n": h.num_gaussians,
                **{k: v for k, v in h.diagnostics.items()},
            }
            for h in history
        ]
        (args.output / f"{name}{args.tag}.json").write_text(json.dumps(result, indent=1, default=float))
        (args.output / f"{name}{args.tag}_trials.json").write_text(json.dumps(evaluation.trials_to_dicts(trials)))
        gaussians.save(args.output / f"{name}{args.tag}.pt")
        print(
            f"[{name}{args.tag}] test PSNR {result['test']['psnr']:.2f}  novel PSNR {result['novel']['psnr']:.2f}  "
            f"spikes {result['geometry']['frac_opaque_spikes']:.4f}  success {result['localization']['success_rate']:.2f}  "
            f"t-RMSE {result['localization']['translation_rmse_success']:.4f}  ({train_seconds:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
