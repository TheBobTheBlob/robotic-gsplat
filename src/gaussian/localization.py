import math
import time
from dataclasses import dataclass

import torch

from gaussian import dataset, gaussian, renderer


@dataclass
class PoseEstimate:
    offset: torch.Tensor
    covariance: torch.Tensor
    iterations: int
    seconds: float
    converged: bool


def offset_matrix(offset: torch.Tensor) -> torch.Tensor:
    dx, dz, theta = offset
    sin, cos = torch.sin(theta), torch.cos(theta)
    zero, one = torch.zeros_like(theta), torch.ones_like(theta)

    return torch.stack(
        [
            torch.stack([cos, zero, sin, dx]),
            torch.stack([zero, one, zero, zero]),
            torch.stack([-sin, zero, cos, dz]),
            torch.stack([zero, zero, zero, one]),
        ]
    )


def offset_viewmat(viewmat: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(offset_matrix(offset)) @ viewmat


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
        plus = residuals(gaussians, offset_viewmat(viewmat, offset + delta), view)
        minus = residuals(gaussians, offset_viewmat(viewmat, offset - delta), view)
        columns.append((plus - minus) / (2 * steps[axis]))

    return torch.stack(columns, dim=1)


def covariance(r: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    information = j.T @ j
    if int(torch.linalg.matrix_rank(information)) < 3:
        return torch.full((3, 3), math.inf, device=j.device)
    return (r @ r) / (r.numel() - 3) * torch.linalg.inv(information)


def refine(
    gaussians: gaussian.Gaussian, view: dataset.View, offset: torch.Tensor, steps: torch.Tensor, max_iterations: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, bool]:
    damping = 1e-4
    converged = False
    iterations = 0

    r = residuals(gaussians, offset_viewmat(view.viewmat, offset), view)
    while iterations < max_iterations and not converged:
        iterations += 1
        j = jacobian(gaussians, view.viewmat, offset, view, steps)

        jtj = j.T @ j
        jtr = j.T @ r

        if bool((jtj.diagonal() <= 0).any()):
            break

        while damping < 1e6:
            update = torch.linalg.solve(jtj + damping * torch.diag(jtj.diagonal()), -jtr)
            candidate_r = residuals(gaussians, offset_viewmat(view.viewmat, offset + update), view)
            if candidate_r @ candidate_r < r @ r:
                offset, r = offset + update, candidate_r
                damping = max(damping / 10, 1e-7)
                break
            damping *= 10
        else:
            converged = True
            break

        converged = bool((update.abs() < 0.1 * steps).all())

    j = jacobian(gaussians, view.viewmat, offset, view, steps)
    return offset, r, j, iterations, converged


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
    converged = False
    for level in downscale_levels:
        downscaled_view = dataset.downscale(view, level)
        offset, r, j, level_iterations, converged = refine(gaussians, downscaled_view, offset, steps, max_iterations)
        iterations += level_iterations

    if offset.is_cuda:
        torch.cuda.synchronize()

    seconds = time.perf_counter() - start

    assert r is not None and j is not None
    pose_covariance = covariance(r, j)
    return PoseEstimate(
        offset=offset,
        covariance=pose_covariance,
        iterations=iterations,
        seconds=seconds,
        converged=converged and bool(torch.isfinite(pose_covariance).all()),
    )


def pose_uncertainty(gaussians: gaussian.Gaussian, view: dataset.View, steps: torch.Tensor, downscale: int = 1) -> torch.Tensor:
    view = dataset.downscale(view, downscale)
    zero = torch.zeros(3, device=view.viewmat.device)
    r = residuals(gaussians, view.viewmat, view)
    j = jacobian(gaussians, view.viewmat, zero, view, steps)
    return covariance(r, j)[:2, :2].trace()