"""Pure PyTorch reference rasterizer with the same call signature as ``gsplat.rasterization``.

Purpose
-------
gsplat's CUDA kernels are required for real training, but they cannot run on a CPU-only
machine and they do not support double precision. This module provides a dense, fully
differentiable re-implementation of gsplat's *classic* pinhole rasterization path so that

* the training, uncertainty and localization code can be unit tested on CPU,
* gradients through the whole chain (renderer -> residuals -> finite-difference pose
  Jacobian -> information matrix -> loss) can be checked numerically in float64, and
* small synthetic experiments can be run without a GPU.

It follows gsplat 1.5.x conventions (``gsplat/cuda/_torch_impl.py``):

* world-to-camera transform, perspective projection with the clamped projection Jacobian,
* ``eps2d = 0.3`` low-pass dilation of the 2D covariance,
* ``alpha = min(0.999, opacity * exp(-0.5 d^T conic d))`` and alphas below 1/255 skipped,
* front-to-back compositing sorted by camera depth, black background,
* ``info`` dictionary containing ``means2d`` (pixels, part of the autograd graph), ``radii``
  (``[C, N, 2]`` int32), ``depths``, ``conics``, ``width``, ``height``, ``n_cameras`` and
  ``gaussian_ids`` so that ``gsplat.DefaultStrategy`` can run unchanged.

Differences from the CUDA path (documented, intentional): every pixel is evaluated against every
Gaussian (no tiling), and early termination at transmittance 1e-4 is not implemented. Both only
change results by amounts far below the tolerances used in the tests. It is O(N * H * W) in
memory and is only meant for small images.

Usage: ``renderer.RASTERIZE = reference.rasterization`` (see ``renderer.use_reference_backend``).
"""

from typing import Any

import torch

ALPHA_THRESHOLD = 1.0 / 255.0
MAX_ALPHA = 0.999
EPS2D = 0.3


def quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    """Convert (w, x, y, z) quaternions of shape [N, 4] to rotation matrices [N, 3, 3]."""
    q = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def rasterization(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    packed: bool = False,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    absgrad: bool = False,
    eps2d: float = EPS2D,
    **_: Any,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Dense differentiable rasterization of a single camera. Mirrors ``gsplat.rasterization``.

    Shapes: means [N,3], quats [N,4], scales [N,3], opacities [N], colors [N,D],
    viewmats [1,4,4], Ks [1,3,3]. Returns renders [1,H,W,D], alphas [1,H,W,1], info.
    """
    if viewmats.shape[0] != 1:
        raise NotImplementedError("reference rasterizer supports a single camera")
    dtype, device = means.dtype, means.device
    viewmat, K = viewmats[0].to(dtype), Ks[0].to(dtype)

    rot, trans = viewmat[:3, :3], viewmat[:3, 3]
    means_c = means @ rot.T + trans  # [N, 3]
    x, y, z = means_c.unbind(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    valid = (z > near_plane) & (z < far_plane)
    z_safe = torch.where(valid, z, torch.ones_like(z))

    # 3D covariance and its camera-frame version
    r = quat_to_rotmat(quats.to(dtype))
    m = r * scales.to(dtype)[:, None, :]
    cov3d = m @ m.transpose(1, 2)
    cov_c = rot @ cov3d @ rot.T

    # Perspective projection Jacobian with gsplat's clamp on the normalized coordinates
    lim_x = 1.3 * 0.5 * width / fx
    lim_y = 1.3 * 0.5 * height / fy
    tx = z_safe * torch.clamp(x / z_safe, -lim_x, lim_x)
    ty = z_safe * torch.clamp(y / z_safe, -lim_y, lim_y)
    zero = torch.zeros_like(z_safe)
    jac = torch.stack(
        [
            torch.stack([fx / z_safe, zero, -fx * tx / z_safe**2], dim=-1),
            torch.stack([zero, fy / z_safe, -fy * ty / z_safe**2], dim=-1),
        ],
        dim=1,
    )  # [N, 2, 3]
    cov2d = jac @ cov_c @ jac.transpose(1, 2) + eps2d * torch.eye(2, dtype=dtype, device=device)

    means2d = torch.stack([fx * x / z_safe + cx, fy * y / z_safe + cy], dim=-1)[None]  # [1, N, 2]

    det = (cov2d[:, 0, 0] * cov2d[:, 1, 1] - cov2d[:, 0, 1] * cov2d[:, 1, 0]).clamp_min(1e-10)
    conics = torch.stack([cov2d[:, 1, 1] / det, -cov2d[:, 0, 1] / det, cov2d[:, 0, 0] / det], dim=-1)

    with torch.no_grad():
        radius = torch.stack(
            [torch.ceil(3.33 * cov2d[:, 0, 0].sqrt()), torch.ceil(3.33 * cov2d[:, 1, 1].sqrt())], dim=-1
        )
        m2 = means2d[0]
        inside = (
            (m2[:, 0] + radius[:, 0] > 0)
            & (m2[:, 0] - radius[:, 0] < width)
            & (m2[:, 1] + radius[:, 1] > 0)
            & (m2[:, 1] - radius[:, 1] < height)
        )
        visible = valid & inside
        radius[~visible] = 0
        radii = radius.to(torch.int32)[None]  # [1, N, 2]

    # Pixel grid (pixel centers, as in gsplat)
    ys, xs = torch.meshgrid(
        torch.arange(height, dtype=dtype, device=device) + 0.5,
        torch.arange(width, dtype=dtype, device=device) + 0.5,
        indexing="ij",
    )
    pix = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)  # [P, 2]

    order = torch.argsort(torch.where(visible, z, torch.full_like(z, float("inf"))).detach())
    order = order[visible[order]]

    if order.numel() == 0:
        renders = torch.zeros(1, height, width, colors.shape[-1], dtype=dtype, device=device)
        alphas = torch.zeros(1, height, width, 1, dtype=dtype, device=device)
        # keep means2d in the graph so that strategies can still call retain_grad()
        renders = renders + 0.0 * means2d.sum()
    else:
        mu = means2d[0][order]  # [M, 2]
        con = conics[order]
        d = pix[:, None, :] - mu[None, :, :]  # [P, M, 2]
        sigma = 0.5 * (con[:, 0] * d[..., 0] ** 2 + con[:, 2] * d[..., 1] ** 2) + con[:, 1] * d[..., 0] * d[..., 1]
        alpha = torch.clamp(opacities.to(dtype)[order] * torch.exp(-sigma), max=MAX_ALPHA)
        alpha = torch.where((alpha >= ALPHA_THRESHOLD) & (sigma >= 0), alpha, torch.zeros_like(alpha))
        one_minus = 1.0 - alpha
        transmittance = torch.cumprod(torch.cat([torch.ones_like(one_minus[:, :1]), one_minus[:, :-1]], dim=1), dim=1)
        weights = transmittance * alpha  # [P, M]
        image = weights @ colors.to(dtype)[order]  # [P, D]
        acc = weights.sum(dim=1, keepdim=True)
        renders = image.reshape(1, height, width, -1)
        alphas = acc.reshape(1, height, width, 1)

    info: dict[str, Any] = {
        "batch_ids": None,
        "camera_ids": None,
        "gaussian_ids": None,
        "radii": radii,
        "means2d": means2d,
        "depths": z[None],
        "conics": conics[None],
        "opacities": opacities[None],
        "width": width,
        "height": height,
        "n_cameras": 1,
        "tile_size": 16,
    }
    return renders, alphas, info
