import csv
import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.stats import chi2, spearmanr
from torch.nn import functional

from gaussian import dataset, gaussian, localization, renderer, trainer


def ssim(prediction: torch.Tensor, target: torch.Tensor, window: int = 11, sigma: float = 1.5) -> float:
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
    scales = gaussians.scales
    ratio = scales.max(dim=-1).values / scales.min(dim=-1).values.clamp_min(1e-12)
    opacity = gaussians.opacities
    finite = all(bool(torch.isfinite(p).all()) for p in gaussians.params.values())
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
class Trial:
    view: str
    from_reference: bool
    start: list[float]
    offset: list[float]
    viewmat: list[list[float]]
    covariance: list[list[float]]
    translation_error: float
    heading_error: float
    rotation_error_deg: float
    reported_sd: float
    predicted_std: list[float]
    nees: float
    iterations: int
    seconds: float
    converged: bool
    status: str
    covariance_status: str
    residual_rms: float
    success: bool


def run_trials(
    gaussians: gaussian.Gaussian,
    views: list[dataset.View],
    steps: torch.Tensor,
    *,
    starts: int = 3,
    perturbation: float = 10.0,
    distribution: str = "uniform",
    include_reference: bool = True,
    seed: int = 0,
    downscale_levels: tuple[int, ...] = (4, 2, 1),
    max_iterations: int = 20,
    variance_inflation: float = 1.0,
    success_steps: float = 3.0,
) -> list[Trial]:
    generator = torch.Generator().manual_seed(seed)
    trials: list[Trial] = []

    count = starts + 1 if include_reference else starts
    for view in views:
        for index in range(count):
            if include_reference and index == 0:
                start = torch.zeros(3, device=steps.device)
            elif distribution == "uniform":
                start = perturbation * steps * (2 * torch.rand(3, generator=generator) - 1).to(steps.device)
            else:
                start = perturbation * steps * torch.randn(3, generator=generator).to(steps.device)

            estimate = localization.estimate_pose(
                gaussians, view, start, steps, downscale_levels, max_iterations, variance_inflation
            )
            offset = estimate.offset.detach().double().cpu()
            cov = estimate.covariance.detach().double().cpu()
            if bool(torch.isfinite(cov).all()):
                chol, info = torch.linalg.cholesky_ex(cov)
                nees = float(torch.cholesky_solve(offset[:, None], chol)[:, 0] @ offset) if int(info) == 0 else math.nan
                std = [math.sqrt(max(float(v), 0.0)) for v in cov.diagonal()]
            else:
                nees, std = math.nan, [math.inf] * 3
            trace = float(cov[:2, :2].trace())
            translation_error = float(offset[:2].norm())
            heading_error = abs(float(offset[2]))
            trials.append(
                Trial(
                    view=view.name,
                    from_reference=include_reference and index == 0,
                    start=start.cpu().tolist(),
                    offset=estimate.offset.tolist(),
                    viewmat=localization.offset_viewmat(view.viewmat, estimate.offset, view.plane_normal).tolist(),
                    covariance=estimate.covariance.tolist(),
                    translation_error=translation_error,
                    heading_error=heading_error,
                    rotation_error_deg=math.degrees(heading_error),
                    reported_sd=math.sqrt(trace) if math.isfinite(trace) and trace >= 0 else math.nan,
                    predicted_std=std,
                    nees=nees,
                    iterations=estimate.iterations,
                    seconds=estimate.seconds,
                    converged=estimate.converged,
                    status=estimate.status,
                    covariance_status=estimate.diagnostics.status,
                    residual_rms=estimate.residual_rms,
                    success=translation_error < success_steps * float(steps[0]) and heading_error < success_steps * float(steps[2]),
                )
            )

    return trials


def summarize(trials: list[Trial]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for name, from_reference in (("from_reference_pose", True), ("from_perturbed_pose", False)):
        selected = [t for t in trials if t.from_reference == from_reference]
        if not selected:
            continue
        error = np.array([t.translation_error for t in selected])
        sd = np.array([t.reported_sd for t in selected])
        usable = np.isfinite(sd) & (sd > 0)
        successful = [t for t in selected if t.success]
        nees = np.array([t.nees for t in successful if math.isfinite(t.nees)])
        pred = np.array([math.hypot(t.predicted_std[0], t.predicted_std[1]) for t in successful])
        actual = np.array([t.translation_error for t in successful])
        stats: dict[str, Any] = {
            "runs": len(selected),
            "reported_sd_median": float(np.median(sd[usable])) if usable.any() else math.nan,
            "error_median": float(np.median(error)),
            "error_p75": float(np.quantile(error, 0.75)),
            "error_rms": float(np.sqrt(np.mean(error**2))),
            "error_over_reported_median": float(np.median(error[usable] / sd[usable])) if usable.any() else math.nan,
            "iterations_mean": sum(t.iterations for t in selected) / len(selected),
            "seconds_mean": float(np.mean([t.seconds for t in selected])),
            "seconds_max": float(np.max([t.seconds for t in selected])),
            "residual_rms_median": float(np.median([t.residual_rms for t in selected])),
            "status": {status: sum(1 for t in selected if t.status == status) for status in sorted({t.status for t in selected})},
            "success_rate": len(successful) / len(selected),
            "converged_rate": float(np.mean([t.converged for t in selected])),
            "translation_rmse_success": float(np.sqrt(np.mean(actual**2))) if successful else math.nan,
            "rotation_median_deg": float(np.median([t.rotation_error_deg for t in successful])) if successful else math.nan,
            "mean_nees_success": float(nees.mean()) if nees.size else math.nan,
            "median_nees_success": float(np.median(nees)) if nees.size else math.nan,
            "frac_nees_within_95": float(np.mean(nees < 7.815)) if nees.size else math.nan,  # chi2(3) 95%
        }
        if len(successful) > 2 and np.all(np.isfinite(pred)):
            stats["spearman_pred_vs_actual"] = float(spearmanr(pred, actual).statistic) # pyright: ignore[reportAttributeAccessIssue]
        summary[name] = stats
    return summary


def format_summary(summary: dict[str, dict[str, Any]]) -> str:
    lines = []
    for name in ("from_reference_pose", "from_perturbed_pose"):
        if name not in summary:
            continue
        s = summary[name]
        lines.append(
            f"{name}: {s['runs']} runs | reported sd {s['reported_sd_median']:.5f} | "
            f"actual error median {s['error_median']:.5f}, p75 {s['error_p75']:.5f}, "
            f"rms {s['error_rms']:.5f} | actual/reported {s['error_over_reported_median']:.1f} | "
            f"iterations {s['iterations_mean']:.1f} | seconds mean {s['seconds_mean']:.3f}, "
            f"max {s['seconds_max']:.3f} | {s['status']}"
        )
    return "\n".join(lines)


def format_table(rows: Sequence[Mapping[str, Any]], columns: Mapping[str, str]) -> str:
    """Markdown table. `columns` maps a row key to a format spec, e.g. {"loss": "", "error_median": ".5f"}."""

    def cell(row: Mapping[str, Any], key: str, spec: str) -> str:
        value = row.get(key)
        return "n/a" if value is None else format(value, spec)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row, key, spec) for key, spec in columns.items()) + " |" for row in rows]
    return "\n".join(lines)


def save_rows(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(rows, indent=2) + "\n")
    csv_path = path.with_suffix(".csv")
    keys: list[str] = []
    for row in rows:
        keys += [key for key in row if key not in keys]
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for row in rows:
            writer.writerow([row[key] if isinstance(row.get(key), (str, int, float, bool)) or row.get(key) is None else "" for key in keys])
    print(f"saved {path} and {csv_path}")


def collect_runs(folders: list[pathlib.Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for folder in folders:
        metrics_path = folder / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        config_path = folder / "config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        summary_path = folder / "localization_test_summary.json"
        group = json.loads(summary_path.read_text()).get("from_perturbed_pose", {}) if summary_path.exists() else {}
        row: dict[str, Any] = {
            "run": folder.name,
            "loss": config.get("loss"),
            "seed": config.get("seed"),
            "test_psnr": metrics.get("test_psnr"),
            "num_gaussians": metrics.get("num_gaussians"),
            "training_seconds": metrics.get("training_seconds"),
        }
        for key, value in group.items():
            if isinstance(value, dict):
                row[key] = ", ".join(f"{k}:{v}" for k, v in value.items())
            elif not isinstance(value, (list, tuple)):
                row[key] = value
        rows.append(row)
    return rows


def calibrate_variance_inflation(trials: list[Trial], dof: int = 3) -> float:
    nees = [x.nees for x in trials if not x.from_reference and math.isfinite(x.nees)]
    if not nees:
        return math.nan
    return max(1.0, float(np.median(nees)) / float(chi2.median(dof)))
