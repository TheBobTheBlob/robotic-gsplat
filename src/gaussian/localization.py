import math
import time
from dataclasses import dataclass
from typing import Any

import torch

from gaussian import dataset, gaussian, renderer

CONVERGED = "converged"
STALLED = "stalled"
MAX_ITERATIONS = "max_iterations"
DEGENERATE = "degenerate"


@dataclass
class PoseEstimate:
    offset: torch.Tensor
    covariance: torch.Tensor
    iterations: int
    seconds: float
    converged: bool
    status: str = CONVERGED
    residual_rms: float = math.nan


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
    pose_covariance = covariance(r, j)
    finite = bool(torch.isfinite(pose_covariance).all())
    return PoseEstimate(
        offset=offset,
        covariance=pose_covariance,
        iterations=iterations,
        seconds=seconds,
        converged=status == CONVERGED and finite,
        status=status if finite else DEGENERATE,
        residual_rms=math.sqrt(sum_squares(r).item() / r.numel()),
    )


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
) -> list[dict[str, Any]]:
    generator = torch.Generator().manual_seed(seed)
    rows: list[dict[str, Any]] = []

    for view in views:
        for index in range(starts + 1):
            if index == 0:
                start = torch.zeros(3, device=steps.device)
            else:
                start = perturb_pixels * steps * (2 * torch.rand(3, generator=generator) - 1).to(steps)

            estimate = estimate_pose(gaussians, view, start, steps)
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
