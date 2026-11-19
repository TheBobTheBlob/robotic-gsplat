import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch

from gaussian import dataset, gaussian, renderer

CONVERGED = "converged"
STALLED = "stalled"
MAX_ITERATIONS = "max_iterations"
DEGENERATE = "degenerate"

# Relative condition number (after Jacobi scaling) above which the information matrix is treated as
# numerically singular when a covariance is reported. float64 Cholesky stays accurate well beyond
# this; the threshold means "pose direction not observable", not round-off.
MAX_CONDITION = 1e10

MAD_TO_STD = 1.4826  # consistency constant of the median absolute deviation for Gaussian data


@dataclass
class CovarianceDiagnostics:
    """Numerical facts about one covariance evaluation. ``status`` is ``"ok"`` or a failure cause."""

    status: str = "ok"
    sigma2: float = math.nan
    eigenvalues: list[float] = field(default_factory=list)  # of the Jacobi-scaled information matrix
    condition: float = math.nan
    nonfinite_jacobian: int = 0
    num_residuals: int = 0


@dataclass
class PoseEstimate:
    offset: torch.Tensor
    covariance: torch.Tensor
    iterations: int
    seconds: float
    converged: bool
    status: str = CONVERGED
    residual_rms: float = math.nan
    diagnostics: CovarianceDiagnostics = field(default_factory=CovarianceDiagnostics)


def pixel_steps(
    gaussians: gaussian.Gaussian, views: list[dataset.View], pixels: float = 1.0, max_views: int = 32
) -> torch.Tensor:
    means = gaussians.means.detach()
    focals, depths = [], []

    for view in views[:: max(1, len(views) // max_views)]:
        camera = means @ view.viewmat[:3, :3].T + view.viewmat[:3, 3]
        z = camera[:, 2].clamp_min(1e-6)
        u = view.intrinsics[0, 0] * camera[:, 0] / z + view.intrinsics[0, 2]
        v = view.intrinsics[1, 1] * camera[:, 1] / z + view.intrinsics[1, 2]
        visible = (camera[:, 2] > 0) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)

        focals.append(view.intrinsics[0, 0])
        if bool(visible.any()):
            depths.append(camera[visible, 2].median())

    if not depths:
        raise ValueError("No Gaussians are visible from the given views")

    focal = torch.stack(focals).median()
    translation = pixels * torch.stack(depths).median() / focal
    return torch.stack([translation, translation, pixels / focal])


def offset_matrix(offset: torch.Tensor, normal: torch.Tensor | None = None) -> torch.Tensor:
    dx, dz, theta = offset
    sin, cos = torch.sin(theta), torch.cos(theta)
    zero, one = torch.zeros_like(theta), torch.ones_like(theta)

    if normal is None:
        return torch.stack(
            [
                torch.stack([cos, zero, sin, dx]),
                torch.stack([zero, one, zero, zero]),
                torch.stack([-sin, zero, cos, dz]),
                torch.stack([zero, zero, zero, one]),
            ]
        )

    n = normal / torch.linalg.norm(normal)
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=n.device, dtype=n.dtype)
    e1 = x_axis - (x_axis @ n) * n
    e1 = e1 / torch.linalg.norm(e1)
    e2 = torch.linalg.cross(e1, n)

    skew = torch.zeros(3, 3, device=n.device, dtype=n.dtype)
    skew[0, 1], skew[0, 2], skew[1, 2] = -n[2], n[1], -n[0]
    skew = skew - skew.T
    rotation = cos * torch.eye(3, device=n.device, dtype=n.dtype) + sin * skew + (1 - cos) * torch.outer(n, n)

    top = torch.cat([rotation, (dx * e1 + dz * e2)[:, None]], dim=1)
    bottom = torch.stack([zero, zero, zero, one])[None]
    return torch.cat([top, bottom], dim=0)


def offset_viewmat(viewmat: torch.Tensor, offset: torch.Tensor, normal: torch.Tensor | None = None) -> torch.Tensor:
    return torch.linalg.inv(offset_matrix(offset, normal)) @ viewmat


def residuals(gaussians: gaussian.Gaussian, viewmat: torch.Tensor, view: dataset.View) -> torch.Tensor:
    renders, _, _ = renderer.render(gaussians, viewmat, view.intrinsics, view.width, view.height)
    return (renders[0] - view.target()).flatten()


def jacobian(
    gaussians: gaussian.Gaussian, viewmat: torch.Tensor, offset: torch.Tensor, view: dataset.View, steps: torch.Tensor
) -> torch.Tensor:
    columns = []

    for axis in range(3):
        delta = torch.zeros(3, device=offset.device)
        delta[axis] = steps[axis]
        plus = residuals(gaussians, offset_viewmat(viewmat, offset + delta, view.plane_normal), view)
        minus = residuals(gaussians, offset_viewmat(viewmat, offset - delta, view.plane_normal), view)
        columns.append((plus - minus) / (2 * steps[axis]))

    return torch.stack(columns, dim=1)


def sum_squares(r: torch.Tensor) -> torch.Tensor:
    r64 = r.double()
    return r64 @ r64


def covariance(r: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    j64 = j.double()
    information = j64.T @ j64
    if not bool(torch.isfinite(information).all()) or int(torch.linalg.matrix_rank(information)) < 3:
        return torch.full((3, 3), math.inf, device=j.device, dtype=j.dtype)
    return (sum_squares(r) / (r.numel() - 3) * torch.linalg.inv(information)).to(j.dtype)


def robust_scale(r: torch.Tensor, floor: float = 1.0 / 255.0) -> torch.Tensor:
    """Robust residual standard deviation ``max(1.4826 * median|r - median r|, floor)``. Not differentiated."""
    r = r.detach()
    mad = (r - r.median()).abs().median()
    return torch.clamp(MAD_TO_STD * mad, min=floor)


def robust_weights(r: torch.Tensor, sigma: torch.Tensor, kind: str = "cauchy", c: float = 2.3849) -> torch.Tensor:
    """IRLS weights ``w_i = psi(u_i) / u_i`` with ``u_i = r_i / sigma`` (Holland and Welsch, 1977).

    ``cauchy``: ``1 / (1 + (u/c)^2)``, default c = 2.3849 (95% Gaussian efficiency).
    ``huber``:  ``min(1, c/|u|)``, use c = 1.345 for 95% efficiency.
    ``none``:   all ones (ordinary least squares).
    Weights are treated as constants (detached), as in one IRLS step.
    """
    u = (r.detach() / sigma).abs()
    if kind == "cauchy":
        return 1.0 / (1.0 + (u / c) ** 2)
    if kind == "huber":
        return torch.clamp(c / u.clamp_min(1e-12), max=1.0)
    if kind == "none":
        return torch.ones_like(u)
    raise ValueError(f"Unknown robust weighting {kind!r}")


def information_matrix(j: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    """``J^T W J`` accumulated in float64 (3x3, symmetric by construction). Differentiable in ``j``."""
    j64 = j.to(torch.float64)
    weighted = j64 if weights is None else j64 * weights.to(torch.float64)[:, None]
    info = weighted.T @ j64
    return 0.5 * (info + info.T)


def _jacobi_condition(information: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenvalues and condition number of ``D^-1/2 A D^-1/2`` with ``D = diag(A)`` (unit invariant)."""
    d = information.diagonal().clamp_min(1e-300).rsqrt()
    scaled = information * d[:, None] * d[None, :]
    eig = torch.linalg.eigvalsh(scaled)
    return eig, eig[-1] / eig[0].clamp_min(1e-300)


def covariance_with_diagnostics(
    r: torch.Tensor,
    j: torch.Tensor,
    weights: torch.Tensor | None = None,
    variance_inflation: float = 1.0,
    max_condition: float = MAX_CONDITION,
) -> tuple[torch.Tensor, CovarianceDiagnostics]:
    """Laplace (Gauss-Newton) pose covariance ``kappa * sigma2 * (J^T W J)^-1`` with diagnostics.

    ``sigma2 = r^T W r / (N - 3)`` and ``kappa`` (``variance_inflation``) accounts for residual
    correlation (kappa = 1 assumes independent residuals; calibrate with scripts/calibrate_kappa.py).
    Differs from ``covariance`` in three ways: a unit invariant (Jacobi scaled) conditioning test
    replaces ``matrix_rank``, a Cholesky solve replaces ``inv``, and the failure cause is returned in
    ``diagnostics.status`` instead of being discarded. On failure an ``inf`` matrix is returned.
    """
    diag = CovarianceDiagnostics(num_residuals=int(r.numel()))
    inf = torch.full((3, 3), math.inf, device=j.device, dtype=j.dtype)

    nonfinite = int((~torch.isfinite(j)).sum())
    diag.nonfinite_jacobian = nonfinite
    if nonfinite or not bool(torch.isfinite(r).all()):
        diag.status = "non_finite_input"
        return inf, diag

    r64 = r.to(torch.float64)
    w64 = None if weights is None else weights.to(torch.float64)
    sse = (r64 * r64).sum() if w64 is None else (w64 * r64 * r64).sum()
    sigma2 = sse / max(r.numel() - 3, 1)
    diag.sigma2 = float(sigma2.detach())

    information = information_matrix(j, weights)
    if bool((information.diagonal() <= 0).any()):
        diag.status = "zero_information_direction"
        return inf, diag

    eig, cond = _jacobi_condition(information)
    diag.eigenvalues = [float(v) for v in eig]
    diag.condition = float(cond)
    if not bool(cond < max_condition):
        diag.status = "ill_conditioned"
        return inf, diag

    chol, info_code = torch.linalg.cholesky_ex(information)
    if int(info_code) != 0:
        diag.status = f"cholesky_failed_at_{int(info_code)}"
        return inf, diag

    eye = torch.eye(3, dtype=torch.float64, device=j.device)
    inverse = torch.cholesky_solve(eye, chol)
    cov = variance_inflation * sigma2 * 0.5 * (inverse + inverse.T)
    return cov.to(j.dtype), diag


def refine(
    gaussians: gaussian.Gaussian,
    view: dataset.View,
    offset: torch.Tensor,
    steps: torch.Tensor,
    max_iterations: int,
    tolerance: float = 0.1,
    min_gain: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, str]:
    damping = 1e-4
    iterations = 0
    status = MAX_ITERATIONS

    r = residuals(gaussians, offset_viewmat(view.viewmat, offset, view.plane_normal), view)
    cost = sum_squares(r)

    while True:
        j = jacobian(gaussians, view.viewmat, offset, view, steps)
        j64 = j.double()
        jtj = j64.T @ j64
        jtr = j64.T @ r.double()

        if not bool(torch.isfinite(jtj).all()) or bool((jtj.diagonal() <= 0).any()):
            status = DEGENERATE
            break

        newton, info = torch.linalg.solve_ex(jtj, -jtr)
        if int(info) != 0 or not bool(torch.isfinite(newton).all()):
            status = DEGENERATE
            break
        if bool((newton.abs() < tolerance * steps.double()).all()):
            candidate = offset + newton.to(offset.dtype)
            candidate_r = residuals(gaussians, offset_viewmat(view.viewmat, candidate, view.plane_normal), view)
            if sum_squares(candidate_r) < cost:
                offset, r = candidate, candidate_r
            status = CONVERGED
            break

        if iterations >= max_iterations:
            break
        iterations += 1

        while damping < 1e6:
            update = torch.linalg.solve(jtj + damping * torch.diag(jtj.diagonal()), -jtr).to(offset.dtype)
            candidate = offset + update
            candidate_r = residuals(gaussians, offset_viewmat(view.viewmat, candidate, view.plane_normal), view)
            candidate_cost = sum_squares(candidate_r)

            if candidate_cost < cost:
                gain = (cost - candidate_cost) / (cost / (r.numel() - 3))
                offset, r, cost = candidate, candidate_r, candidate_cost
                damping = max(damping / 10, 1e-7)
                break
            damping *= 10
        else:
            status = STALLED
            break

        if bool(gain < min_gain):
            status = STALLED
            break

    return offset, r, j, iterations, status


@torch.no_grad()
def estimate_pose(
    gaussians: gaussian.Gaussian,
    view: dataset.View,
    offset: torch.Tensor,
    steps: torch.Tensor,
    downscale_levels: tuple[int, ...] = (4, 2, 1),
    max_iterations: int = 20,
    variance_inflation: float = 1.0,
) -> PoseEstimate:
    if offset.is_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()

    iterations = 0
    r: torch.Tensor | None = None
    j: torch.Tensor | None = None
    status = MAX_ITERATIONS
    for level in downscale_levels:
        downscaled_view = dataset.downscale(view, level)
        offset, r, j, level_iterations, status = refine(
            gaussians, downscaled_view, offset, steps * level, max_iterations
        )
        iterations += level_iterations

    if offset.is_cuda:
        torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    assert r is not None and j is not None
    pose_covariance, diagnostics = covariance_with_diagnostics(r, j, variance_inflation=variance_inflation)
    finite = bool(torch.isfinite(pose_covariance).all())
    return PoseEstimate(
        offset=offset,
        covariance=pose_covariance,
        iterations=iterations,
        seconds=seconds,
        converged=status == CONVERGED and finite,
        status=status if finite else DEGENERATE,
        residual_rms=math.sqrt(sum_squares(r).item() / r.numel()),
        diagnostics=diagnostics,
    )


def pose_information(
    gaussians: gaussian.Gaussian, view: dataset.View, steps: torch.Tensor, downscale: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Residuals ``r`` [N] and finite difference Jacobian ``J`` [N, 3] at the view's reference pose.

    Both stay attached to the autograd graph of the Gaussian parameters (7 renders).
    """
    view = dataset.downscale(view, downscale)
    zero = torch.zeros(3, device=view.viewmat.device, dtype=view.viewmat.dtype)
    r = residuals(gaussians, view.viewmat, view)
    j = jacobian(gaussians, view.viewmat, zero, view, steps * downscale)
    return r, j


def pose_uncertainty(
    gaussians: gaussian.Gaussian, view: dataset.View, steps: torch.Tensor, downscale: int = 1
) -> torch.Tensor:
    view = dataset.downscale(view, downscale)
    zero = torch.zeros(3, device=view.viewmat.device)
    r = residuals(gaussians, view.viewmat, view)
    j = jacobian(gaussians, view.viewmat, zero, view, steps * downscale)
    return covariance(r, j)[:2, :2].trace()


def localize_views(
    gaussians: gaussian.Gaussian,
    views: list[dataset.View],
    steps: torch.Tensor,
    starts: int = 3,
    perturb_pixels: float = 10.0,
    seed: int = 0,
    variance_inflation: float = 1.0,
) -> list[dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    rows: list[dict[str, Any]] = []

    for view in views:
        for index in range(starts + 1):
            if index == 0:
                start = torch.zeros(3, device=steps.device)
            else:
                start = perturb_pixels * steps * (2 * torch.rand(3, generator=generator) - 1).to(steps)

            estimate = estimate_pose(gaussians, view, start, steps, variance_inflation=variance_inflation)
            variance = estimate.covariance[:2, :2].trace().item()
            rows.append(
                {
                    "view": view.name,
                    "from_reference": index == 0,
                    "start": start.tolist(),
                    "offset": estimate.offset.tolist(),
                    "viewmat": offset_viewmat(view.viewmat, estimate.offset, view.plane_normal).tolist(),
                    "covariance": estimate.covariance.tolist(),
                    "translation_error": estimate.offset[:2].norm().item(),
                    "heading_error": abs(estimate.offset[2].item()),
                    "reported_sd": math.sqrt(variance) if math.isfinite(variance) and variance >= 0 else math.nan,
                    "iterations": estimate.iterations,
                    "seconds": estimate.seconds,
                    "converged": estimate.converged,
                    "status": estimate.status,
                    "residual_rms": estimate.residual_rms,
                    "covariance_status": estimate.diagnostics.status,
                }
            )

    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}

    for name, from_reference in (("from_reference_pose", True), ("from_perturbed_pose", False)):
        selected = [row for row in rows if row["from_reference"] == from_reference]
        if not selected:
            continue

        error = torch.tensor([row["translation_error"] for row in selected], dtype=torch.float64)
        sd = torch.tensor([row["reported_sd"] for row in selected], dtype=torch.float64)
        seconds = torch.tensor([row["seconds"] for row in selected], dtype=torch.float64)
        usable = torch.isfinite(sd) & (sd > 0)
        statuses = [row["status"] for row in selected]

        summary[name] = {
            "runs": len(selected),
            "reported_sd_median": sd[usable].median().item() if bool(usable.any()) else math.nan,
            "error_median": error.median().item(),
            "error_p75": error.quantile(0.75).item(),
            "error_rms": error.pow(2).mean().sqrt().item(),
            "error_over_reported_median": (error[usable] / sd[usable]).median().item()
            if bool(usable.any())
            else math.nan,
            "iterations_mean": sum(row["iterations"] for row in selected) / len(selected),
            "seconds_mean": seconds.mean().item(),
            "seconds_max": seconds.max().item(),
            "residual_rms_median": torch.tensor([row["residual_rms"] for row in selected]).median().item(),
            "status": {status: statuses.count(status) for status in sorted(set(statuses))},
        }

    return summary


def format_summary(summary: dict[str, dict[str, Any]]) -> str:
    lines = []
    for name, stats in summary.items():
        lines.append(
            f"{name}: {stats['runs']} runs | reported sd {stats['reported_sd_median']:.5f} | "
            f"actual error median {stats['error_median']:.5f}, p75 {stats['error_p75']:.5f}, "
            f"rms {stats['error_rms']:.5f} | actual/reported {stats['error_over_reported_median']:.1f} | "
            f"iterations {stats['iterations_mean']:.1f} | seconds mean {stats['seconds_mean']:.3f}, "
            f"max {stats['seconds_max']:.3f} | {stats['status']}"
        )
    return "\n".join(lines)
