"""Evaluation utilities shared by the synthetic study and the real-data experiment scripts.

Nothing here affects training. Metrics:

* reconstruction: PSNR (as in ``trainer.psnr``), SSIM (Wang et al., 2004; 11x11 Gaussian window,
  sigma 1.5), Gaussian count, scale anisotropy statistics, opacity statistics;
* uncertainty at the reference pose: Laplace covariance trace / log-determinant / eigenvalues /
  Jacobi-scaled condition number, and the legacy scalar;
* localization: Monte Carlo pose estimation from random initial perturbations, translation and
  rotation errors, success rate, convergence, runtime, and NEES ``e^T Sigma^-1 e`` (consistency of the
  predicted covariance; E[NEES] = 3 for a calibrated 3-dof estimator, Bar-Shalom et al., 2001).
"""

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional

from gaussian import dataset, gaussian, localization, renderer, trainer


def ssim(prediction: torch.Tensor, target: torch.Tensor, window: int = 11, sigma: float = 1.5) -> float:
    """Mean SSIM of two [H, W, C] images in [0, 1] (Wang et al., 2004), Gaussian window, valid region."""
    x = prediction.clamp(0, 1).permute(2, 0, 1)[None].float()
    y = target.permute(2, 0, 1)[None].float()
    channels = x.shape[1]
    window = min(window, x.shape[-1], x.shape[-2])
    coords = torch.arange(window, dtype=torch.float32, device=x.device) - (window - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(channels, 1, window, window).contiguous()

    def filt(z: torch.Tensor) -> torch.Tensor:
        return functional.conv2d(z, kernel, groups=channels)

    mu_x, mu_y = filt(x), filt(y)
    sxx = filt(x * x) - mu_x**2
    syy = filt(y * y) - mu_y**2
    sxy = filt(x * y) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    value = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))
    return float(value.mean())


@torch.no_grad()
def reconstruction_metrics(gaussians: gaussian.Gaussian, views: list[dataset.View]) -> dict[str, float]:
    psnrs, ssims = [], []
    for view in views:
        renders, _, _ = renderer.render_view(gaussians, view)
        psnrs.append(trainer.psnr(renders[0], view.target()))
        ssims.append(ssim(renders[0], view.target()))
    return {"psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)), "num_views": len(views)}


@torch.no_grad()
def geometry_metrics(gaussians: gaussian.Gaussian, scene_scale: float) -> dict[str, float]:
    """Statistics that expose needle-shaped ('spike') Gaussians."""
    scales = gaussians.scales
    ratio = scales.max(dim=-1).values / scales.min(dim=-1).values.clamp_min(1e-12)
    opacity = gaussians.opacities
    finite = all(bool(torch.isfinite(p).all()) for p in gaussians.params.values())
    # visible spikes: strongly anisotropic and fairly opaque
    spikes = (ratio > 10) & (opacity > 0.5)
    return {
        "num_gaussians": len(gaussians),
        "params_finite": float(finite),
        "aniso_median": float(ratio.median()),
        "aniso_p99": float(ratio.quantile(0.99)),
        "aniso_max": float(ratio.max()),
        "frac_aniso_gt10": float((ratio > 10).float().mean()),
        "frac_opaque_spikes": float(spikes.float().mean()),
        "max_scale_over_scene": float(scales.max() / scene_scale),
        "opacity_mean": float(opacity.mean()),
        "model_megabytes": sum(p.numel() * p.element_size() for p in gaussians.params.values()) / 2**20,
    }


@torch.no_grad()
def uncertainty_at_reference(
    gaussians: gaussian.Gaussian, view: dataset.View, steps: torch.Tensor, variance_inflation: float = 1.0
) -> dict[str, float | str]:
    """Laplace covariance at the view's true pose (no pose estimation)."""
    r, j = localization.pose_information(gaussians, view, steps)
    cov, diag = localization.covariance_with_diagnostics(r, j, variance_inflation=variance_inflation)
    legacy = localization.covariance(r, j)[:2, :2].trace()
    out: dict[str, float | str] = {"status": diag.status, "legacy_uncertainty": float(legacy), "sigma2": diag.sigma2}
    if diag.status == "ok":
        c64 = cov.double()
        eig = torch.linalg.eigvalsh(c64)
        out.update(
            {
                "trace_translation": float(c64[:2, :2].trace()),
                "std_x": math.sqrt(float(c64[0, 0])),
                "std_z": math.sqrt(float(c64[1, 1])),
                "std_theta": math.sqrt(float(c64[2, 2])),
                "logdet": float(torch.logdet(c64)),
                "cov_eig_min": float(eig[0]),
                "cov_eig_max": float(eig[-1]),
                "info_condition_jacobi": diag.condition,
            }
        )
    return out


@dataclass
class LocalizationTrial:
    view: str
    perturbation: list[float]
    error: list[float]
    translation_error: float
    rotation_error_deg: float
    nees: float
    predicted_std: list[float]
    iterations: int
    seconds: float
    converged: bool
    success: bool
    status: str


def monte_carlo_localization(
    gaussians: gaussian.Gaussian,
    views: list[dataset.View],
    steps: torch.Tensor,
    sigma0: tuple[float, float, float],
    trials_per_view: int,
    seed: int,
    success_translation: float,
    success_rotation_deg: float,
    downscale_levels: tuple[int, ...] = (4, 2, 1),
    max_iterations: int = 20,
    variance_inflation: float = 1.0,
) -> list[LocalizationTrial]:
    """Localize each view from ``trials_per_view`` initial offsets drawn from N(0, diag(sigma0^2)).

    The true offset is zero because ``view.viewmat`` is the reference pose, so the estimate *is* the
    error. The same seed gives the same perturbations for every map, so comparisons are paired.
    """
    generator = torch.Generator().manual_seed(seed)
    device = gaussians.means.device
    sig = torch.tensor(sigma0)
    trials: list[LocalizationTrial] = []
    for view in views:
        for _ in range(trials_per_view):
            start = (torch.randn(3, generator=generator) * sig).to(device)
            estimate = localization.estimate_pose(
                gaussians, view, start, steps, downscale_levels, max_iterations, variance_inflation
            )
            error = estimate.offset.detach().double().cpu()
            t_err = float(error[:2].norm())
            r_err = math.degrees(abs(float(error[2])))
            cov = estimate.covariance.detach().double().cpu()
            if bool(torch.isfinite(cov).all()):
                chol, info = torch.linalg.cholesky_ex(cov)
                nees = float(torch.cholesky_solve(error[:, None], chol)[:, 0] @ error) if int(info) == 0 else math.nan
                std = [math.sqrt(max(float(v), 0.0)) for v in cov.diagonal()]
            else:
                nees, std = math.nan, [math.inf] * 3
            trials.append(
                LocalizationTrial(
                    view=view.name,
                    perturbation=start.cpu().tolist(),
                    error=error.tolist(),
                    translation_error=t_err,
                    rotation_error_deg=r_err,
                    nees=nees,
                    predicted_std=std,
                    iterations=estimate.iterations,
                    seconds=estimate.seconds,
                    converged=estimate.converged,
                    success=t_err < success_translation and r_err < success_rotation_deg,
                    status=estimate.diagnostics.status,
                )
            )
    return trials


def summarize_trials(trials: list[LocalizationTrial]) -> dict[str, float]:
    if not trials:
        return {}
    t = np.array([x.translation_error for x in trials])
    r = np.array([x.rotation_error_deg for x in trials])
    success = np.array([x.success for x in trials])
    nees = np.array([x.nees for x in trials if x.success and math.isfinite(x.nees)])
    pred = np.array([math.hypot(x.predicted_std[0], x.predicted_std[1]) for x in trials if x.success])
    actual = np.array([x.translation_error for x in trials if x.success])
    summary = {
        "trials": len(trials),
        "success_rate": float(success.mean()),
        "converged_rate": float(np.mean([x.converged for x in trials])),
        "translation_rmse_success": float(np.sqrt(np.mean(t[success] ** 2))) if success.any() else math.nan,
        "translation_median": float(np.median(t)),
        "rotation_rmse_deg_success": float(np.sqrt(np.mean(r[success] ** 2))) if success.any() else math.nan,
        "rotation_median_deg": float(np.median(r)),
        "mean_nees_success": float(nees.mean()) if nees.size else math.nan,
        "median_nees_success": float(np.median(nees)) if nees.size else math.nan,
        "frac_nees_within_95": float(np.mean(nees < 7.815)) if nees.size else math.nan,  # chi2(3) 95%
        "mean_seconds": float(np.mean([x.seconds for x in trials])),
        "mean_iterations": float(np.mean([x.iterations for x in trials])),
    }
    if pred.size > 2 and np.all(np.isfinite(pred)):
        from scipy.stats import spearmanr

        summary["spearman_pred_vs_actual"] = float(spearmanr(pred, actual).statistic)
    return summary


def calibrate_variance_inflation(trials: list[LocalizationTrial], dof: int = 3) -> float:
    """Variance-inflation estimate ``kappa = max(1, mean NEES / dof)`` from successful trials.

    If residual correlation makes the Laplace covariance too small by a factor kappa, NEES computed
    with kappa = 1 has mean ``kappa * dof``. Use *training* views of a photometric map to calibrate,
    and report the evaluation on held-out views.
    """
    nees = [x.nees for x in trials if x.success and math.isfinite(x.nees)]
    if not nees:
        return math.nan
    return max(1.0, float(np.mean(nees)) / dof)


def trials_to_dicts(trials: list[LocalizationTrial]) -> list[dict]:
    return [asdict(t) for t in trials]


def timed(fn, *args, **kwargs):  # type: ignore[no-untyped-def]
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - start
