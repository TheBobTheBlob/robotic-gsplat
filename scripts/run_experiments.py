# Real-data comparison of configurations A-F (GPU, gsplat CUDA backend).
# For each configuration and seed: train from the same COLMAP initialization and split, then
# measure reconstruction (PSNR, SSIM, optional LPIPS), Gaussian geometry, uncertainty at the
# reference pose, Monte Carlo localization from perturbed starts (small and wide), covariance
# consistency (NEES), training time, localization time, rendering FPS, peak GPU memory and
# model size. kappa (variance inflation) is calibrated once from configuration A on training
# views, then used for all uncertainty-aware configurations; NEES is written with and without
# calibration. Example (playroom, three seeds):
#   uv run python scripts/run_experiments.py datasets/local/playroom runs/study_playroom \
#       --configs A B C D E F --seeds 42 43 44 --iterations 5000

import argparse
import json
import math
import pathlib
import random
import time
from dataclasses import dataclass, replace

import torch

import colmap
from gaussian import dataset, evaluation, gaussian, localization, losses, renderer, trainer

# Experimental configurations compared by this script.
# A      photometric only (original trainer)
# B      existing uncertainty loss 0.1 * log(tr Sigma_tt) from main, active from iteration 1
# Binfo  ablation of B: gradient only through the Jacobian J (sigma^2 detached)
# Bsig   ablation of B: gradient only through sigma^2 (J detached)
# C0     selected objective at B's weight (0.1) and schedule (start 1), no gradient balancing
# C      selected objective, start 1, weight 1, gradient-norm balancing (ratio 0.5)
# D      C + photometric warm-up (30 %) and linear ramp (20 %)
# E      D + anisotropy regularizer (PhysGaussian form)
# F      bias-aware replacement: expected one-step localization error, D's schedule and balancing
CONFIG_NAMES = ("A", "B", "Binfo", "Bsig", "C0", "C", "D", "E", "F")


@dataclass
class ExperimentSettings:
    iterations: int
    steps: tuple[float, float, float]
    kappa: float = 1.0
    grad_ratio: float = 0.5
    grad_mode: str = "group"
    objective: str = "bayes_a"
    warmup_fraction: float = 0.3
    ramp_fraction: float = 0.2
    aniso_weight: float = 0.1
    aniso_ratio: float = 10.0
    downscale: int = 1
    step_scale: tuple[float, float, float] | None = None  # perturbation std for F (default: steps)


def _legacy_ablation(part: str, steps: torch.Tensor) -> losses.LossTerm:
    def term(gaussians, view, iteration):  # type: ignore[no-untyped-def]
        if iteration < 1:
            return gaussians.means.new_zeros(())
        r, j = localization.pose_information(gaussians, view, steps)
        r, j = (r.detach(), j) if part == "info" else (r, j.detach())
        u = localization.covariance(r, j)[:2, :2].trace()
        return gaussians.means.new_zeros(()) if not torch.isfinite(u) else 0.1 * torch.log(u)

    return term


def build_loss_terms(name: str, s: ExperimentSettings, device: torch.device) -> tuple[list, float | None]:
    if name not in CONFIG_NAMES:
        raise ValueError(f"Unknown configuration {name!r}; expected one of {CONFIG_NAMES}")
    steps = torch.tensor(s.steps, device=device)
    if name == "A":
        return [], None
    if name == "B":
        return [losses.uncertainty_loss(0.1, 1, steps, s.downscale)], None
    if name == "Binfo":
        return [_legacy_ablation("info", steps)], None
    if name == "Bsig":
        return [_legacy_ablation("sig", steps)], None

    base = losses.UncertaintyConfig(
        steps=s.steps,
        reference_scale=s.steps,
        variance_inflation=s.kappa,
        objective=s.objective,
        downscale=s.downscale,
    )
    if name == "C0":
        return [losses.pose_information_loss(replace(base, weight=0.1, start=1, ramp=0))], None
    if name == "C":
        return [losses.pose_information_loss(replace(base, weight=1.0, start=1, ramp=0))], s.grad_ratio
    warm, ramp = int(s.warmup_fraction * s.iterations), int(s.ramp_fraction * s.iterations)
    if name == "F":
        step_cfg = losses.StepLossConfig(
            weight=1.0,
            start=warm,
            ramp=ramp,
            steps=s.steps,
            reference_scale=s.step_scale or s.steps,
            downscale=s.downscale,
        )
        return [losses.LocalizationStepLoss(step_cfg)], s.grad_ratio
    terms: list = [losses.pose_information_loss(replace(base, weight=1.0, start=warm, ramp=ramp))]
    if name == "E":
        terms.append(losses.anisotropy_loss(s.aniso_weight, s.aniso_ratio))
    return terms, s.grad_ratio


def rendering_fps(gaussians: gaussian.Gaussian, views: list[dataset.View], repeats: int = 3) -> float:
    with torch.no_grad():
        renderer.render_view(gaussians, views[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            for view in views:
                renderer.render_view(gaussians, view)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    return repeats * len(views) / (time.perf_counter() - start)


def lpips_metric(gaussians: gaussian.Gaussian, views: list[dataset.View]) -> float | None:
    """LPIPS (Zhang et al., 2018) if the ``lpips`` package and its weights are available; else None."""
    try:
        import lpips  # type: ignore[import-not-found]
    except ImportError:
        return None
    net = lpips.LPIPS(net="vgg").to(gaussian.DEVICE)
    values = []
    with torch.no_grad():
        for view in views:
            pred, _, _ = renderer.render_view(gaussians, view)
            a = pred[0].clamp(0, 1).permute(2, 0, 1)[None] * 2 - 1
            b = view.target().permute(2, 0, 1)[None] * 2 - 1
            values.append(float(net(a, b)))
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate loss configurations A-F on a dataset")
    parser.add_argument("data_folder", type=pathlib.Path)
    parser.add_argument("output_folder", type=pathlib.Path)
    parser.add_argument(
        "--configs", nargs="+", default=["A", "B", "C", "D", "E", "F"], choices=CONFIG_NAMES
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--fd-step", type=float, default=1e-3)
    parser.add_argument("--kappa", type=float, default=None, help="skip calibration and use this value")
    parser.add_argument("--grad-ratio", type=float, default=0.5)
    parser.add_argument("--grad-mode", choices=["group", "element"], default="group")
    parser.add_argument("--aniso-weight", type=float, default=0.1)
    parser.add_argument("--uncertainty-downscale", type=int, default=2)
    parser.add_argument("--trials", type=int, default=10, help="Monte Carlo starts per test view")
    parser.add_argument("--perturbation-px", type=float, default=5.0, help="initial error std in FD-step units")
    args = parser.parse_args()

    args.output_folder.mkdir(parents=True, exist_ok=True)
    reconstruction = colmap.load(colmap.find(args.data_folder))
    train_views, test_views = dataset.load_split(reconstruction, args.data_folder, args.test_every, gaussian.DEVICE)
    scale = trainer.compute_scene_scale(train_views)
    steps = torch.tensor([args.fd_step * scale, args.fd_step * scale, args.fd_step], device=gaussian.DEVICE)
    sx, sy, sz = (float(s) for s in steps.cpu())
    sigma0 = (args.perturbation_px * sx, args.perturbation_px * sy, args.perturbation_px * sz)
    loc = {
        "steps": steps,
        "trials_per_view": args.trials,
        "success_translation": 3 * float(steps[0]),
        "success_rotation_deg": math.degrees(3 * float(steps[2])),
    }

    kappa = args.kappa
    for seed in args.seeds:
        for name in args.configs:
            if name != "A" and kappa is None:
                calib_file = args.output_folder / f"A_seed{seed}.json"
                kappa = json.loads(calib_file.read_text())["calibrated_kappa"] if calib_file.exists() else 1.0
            torch.manual_seed(seed)
            gaussians = gaussian.Gaussian.from_reconstruction(reconstruction).to(gaussian.DEVICE)
            settings = ExperimentSettings(
                iterations=args.iterations,
                steps=(sx, sy, sz),
                kappa=kappa or 1.0,
                grad_ratio=args.grad_ratio,
                grad_mode=args.grad_mode,
                aniso_weight=args.aniso_weight,
                downscale=args.uncertainty_downscale,
                step_scale=sigma0,
            )
            terms, ratio = build_loss_terms(name, settings, gaussian.DEVICE)
            model = trainer.Trainer(
                gaussians,
                train_views,
                terms,
                aux_grad_ratio=ratio,
                strategy={"verbose": False},
                aux_grad_mode=args.grad_mode,
            )
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            rng = random.Random(seed)
            order = list(range(len(train_views)))
            history = []
            start = time.perf_counter()
            for step in range(args.iterations):
                if step % len(order) == 0:
                    rng.shuffle(order)
                history.append(model.step(train_views[order[step % len(order)]]))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            result: dict = {
                "config": name,
                "seed": seed,
                "kappa": kappa,
                "iterations": args.iterations,
                "train_seconds": time.perf_counter() - start,
                "peak_gpu_megabytes": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
                "train": evaluation.reconstruction_metrics(gaussians, train_views),
                "test": evaluation.reconstruction_metrics(gaussians, test_views),
                "test_lpips": lpips_metric(gaussians, test_views),
                "geometry": evaluation.geometry_metrics(gaussians, scale),
                "render_fps": rendering_fps(gaussians, test_views),
                "uncertainty_test": [
                    {"view": v.name, **evaluation.uncertainty_at_reference(gaussians, v, steps, kappa or 1.0)}
                    for v in test_views
                ],
                "loss_failures": {k: n for t in terms for k, n in getattr(t, "failures", {}).items()},
                "nonfinite_aux_gradients": model.nonfinite_aux_gradients,
            }
            trials = evaluation.monte_carlo_localization(gaussians, test_views, sigma0=sigma0, seed=1000 + seed, **loc)
            wide = evaluation.monte_carlo_localization(
                gaussians, test_views, sigma0=tuple(2 * s for s in sigma0), seed=2000 + seed, **loc
            )
            result["localization"] = evaluation.summarize_trials(trials)
            result["localization_wide"] = evaluation.summarize_trials(wide)
            if name == "A":
                calib = evaluation.monte_carlo_localization(
                    gaussians, train_views[:: max(1, len(train_views) // 20)], sigma0=sigma0, seed=3000 + seed, **loc
                )
                result["calibrated_kappa"] = evaluation.calibrate_variance_inflation(calib)
            result["history"] = [
                {
                    "it": h.iteration,
                    "loss": h.loss,
                    "photo": h.photometric_loss,
                    "psnr": h.psnr,
                    "n": h.num_gaussians,
                    **h.diagnostics,
                }
                for h in history[:: max(1, args.iterations // 500)]
            ]
            stem = f"{name}_seed{seed}"
            (args.output_folder / f"{stem}.json").write_text(json.dumps(result, indent=1, default=float))
            (args.output_folder / f"{stem}_trials.json").write_text(json.dumps(evaluation.trials_to_dicts(trials)))
            gaussians.save(args.output_folder / f"{stem}.pt")
            result["model_megabytes_on_disk"] = (args.output_folder / f"{stem}.pt").stat().st_size / 2**20
            (args.output_folder / f"{stem}.json").write_text(json.dumps(result, indent=1, default=float))
            print(
                f"[{stem}] test PSNR {result['test']['psnr']:.2f} SSIM {result['test']['ssim']:.3f} "
                f"spikes {result['geometry']['frac_opaque_spikes']:.4f} "
                f"success {result['localization']['success_rate']:.2f} "
                f"t-RMSE {result['localization']['translation_rmse_success']:.5f} "
                f"NEES {result['localization']['mean_nees_success']:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
