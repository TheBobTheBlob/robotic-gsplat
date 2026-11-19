"""Small synthetic indoor scene for CPU tests and controlled experiments.

The scene is a textured box-shaped room observed by a ground vehicle whose camera moves in the
horizontal plane and rotates about the vertical axis. This matches the planar pose model used by
``localization.offset_matrix`` (camera-frame x, camera-frame z and yaw about camera y), so the
localization ground truth is exact.

Ground-truth images are rendered from a dense *ground-truth* Gaussian set at twice the target
resolution and area-downsampled, then corrupted with Gaussian sensor noise. Rendering at a higher
resolution introduces a deliberate model mismatch (anti-aliasing the trained map cannot reproduce
exactly), so residuals are not pure i.i.d. noise, as in real data.

The trained map is initialized the same way as from COLMAP: a sparse, noisy subset of the scene's
surface points with their colors, passed to ``Gaussian.from_points``.
"""

import math
from dataclasses import dataclass

import torch

from gaussian import dataset, reference
from gaussian import gaussian as gaussian_module


@dataclass
class SyntheticScene:
    means: torch.Tensor
    scales: torch.Tensor
    quats: torch.Tensor
    opacities: torch.Tensor
    colors: torch.Tensor


def _yaw_quat(axis_normal: str, n: int, generator: torch.Generator) -> torch.Tensor:
    """Quaternions that align the thin (third) scale axis with a wall normal, plus a random in-plane spin."""
    spin = torch.rand(n, generator=generator) * 2 * math.pi
    half = spin / 2
    if axis_normal == "z":  # thin axis already along z, spin about z
        return torch.stack([torch.cos(half), torch.zeros(n), torch.zeros(n), torch.sin(half)], dim=-1)
    if axis_normal == "x":  # rotate z->x by 90 deg about y, then spin about x
        base = torch.tensor([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])
    else:  # "y": rotate z->y by -90 deg about x
        base = torch.tensor([math.cos(math.pi / 4), -math.sin(math.pi / 4), 0.0, 0.0])
    spin_q = torch.stack([torch.cos(half), torch.zeros(n), torch.zeros(n), torch.sin(half)], dim=-1)
    # q = base * spin_q (Hamilton product)
    w1, x1, y1, z1 = base
    w2, x2, y2, z2 = spin_q.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _texture(u: torch.Tensor, v: torch.Tensor, seed: int, low_texture: bool = False) -> torch.Tensor:
    """Procedural RGB texture on a wall: smooth color field plus blobs and stripes."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(3, generator=g) * 0.5 + 0.25
    if low_texture:
        return base.expand(u.shape[0], 3) + 0.03 * torch.sin(3 * u)[:, None]
    freq = torch.rand(4, generator=g) * 6 + 2
    phase = torch.rand(4, generator=g) * 6.28
    tex = (
        0.25 * torch.sin(freq[0] * u + phase[0]) * torch.cos(freq[1] * v + phase[1])
        + 0.2 * torch.sign(torch.sin(freq[2] * u + phase[2]))
        + 0.15 * torch.sign(torch.sin(freq[3] * v + phase[3]))
    )
    tint = torch.rand(3, generator=g) * 0.6 + 0.2
    rgb = base + tex[:, None] * tint
    return rgb.clamp(0.02, 0.98)


def make_scene(points_per_wall: int = 900, seed: int = 0, low_texture_wall: bool = True) -> SyntheticScene:
    """Room x,z in [-2,2], floor at y=+0.6, ceiling at y=-1.0 (camera y axis points down).

    The +x wall is nearly textureless when ``low_texture_wall`` is set, which creates a direction of
    weak pose observability for views facing it (useful for uncertainty experiments).
    """
    g = torch.Generator().manual_seed(seed)
    means, quats, colors, scales = [], [], [], []
    walls = [
        ("z", lambda a, b: torch.stack([a, b, torch.full_like(a, 2.0)], -1), 1, False),
        ("z", lambda a, b: torch.stack([a, b, torch.full_like(a, -2.0)], -1), 2, False),
        ("x", lambda a, b: torch.stack([torch.full_like(a, 2.0), b, a], -1), 3, low_texture_wall),
        ("x", lambda a, b: torch.stack([torch.full_like(a, -2.0), b, a], -1), 4, False),
    ]
    for normal, place, tex_seed, low in walls:
        a = torch.rand(points_per_wall, generator=g) * 4 - 2
        b = torch.rand(points_per_wall, generator=g) * 1.6 - 1.0
        means.append(place(a, b))
        quats.append(_yaw_quat(normal, points_per_wall, g))
        colors.append(_texture(a, b, tex_seed, low))
        scales.append(torch.tensor([0.06, 0.04, 0.004]).expand(points_per_wall, 3))
    # floor (checkerboard)
    a = torch.rand(points_per_wall, generator=g) * 4 - 2
    b = torch.rand(points_per_wall, generator=g) * 4 - 2
    means.append(torch.stack([a, torch.full_like(a, 0.6), b], -1))
    quats.append(_yaw_quat("y", points_per_wall, g))
    checker = ((torch.floor(a * 2) + torch.floor(b * 2)) % 2)[:, None]
    colors.append(0.25 + 0.5 * checker * torch.tensor([0.9, 0.8, 0.6]) + 0.05)
    scales.append(torch.tensor([0.07, 0.07, 0.004]).expand(points_per_wall, 3))

    n_total = sum(m.shape[0] for m in means)
    return SyntheticScene(
        means=torch.cat(means),
        scales=torch.cat(scales).clone(),
        quats=torch.cat(quats),
        opacities=torch.full((n_total,), 0.95),
        colors=torch.cat(colors).float(),
    )


def planar_viewmat(x: float, z: float, yaw: float) -> torch.Tensor:
    """World-to-camera matrix for a camera at (x, 0, z) rotated by ``yaw`` about the vertical axis."""
    c, s = math.cos(yaw), math.sin(yaw)
    rot_cw = torch.tensor([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # camera-to-world
    center = torch.tensor([x, 0.0, z])
    viewmat = torch.eye(4)
    viewmat[:3, :3] = rot_cw.T
    viewmat[:3, 3] = -rot_cw.T @ center
    return viewmat


def render_scene(
    scene: SyntheticScene, viewmat: torch.Tensor, K: torch.Tensor, width: int, height: int
) -> torch.Tensor:
    """Render the ground-truth scene at 2x resolution and area-downsample to (height, width)."""
    k2 = K.clone()
    k2[:2] *= 2.0
    with torch.no_grad():
        image, _, _ = reference.rasterization(
            scene.means,
            scene.quats,
            scene.scales,
            scene.opacities,
            scene.colors,
            viewmat[None],
            k2[None],
            2 * width,
            2 * height,
        )
        image = torch.nn.functional.avg_pool2d(image[0].permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
    return image


def make_views(
    scene: SyntheticScene,
    num_views: int = 32,
    width: int = 64,
    height: int = 48,
    noise_std: float = 0.01,
    radius: float = 0.7,
    seed: int = 0,
) -> list[dataset.View]:
    """Cameras on a circle of ``radius`` around the room center with varied yaw. Images are uint8."""
    g = torch.Generator().manual_seed(seed + 1)
    focal = 0.9 * width
    K = torch.tensor([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
    views = []
    for i in range(num_views):
        angle = 2 * math.pi * i / num_views
        x, z = radius * math.cos(angle), radius * math.sin(angle)
        yaw = angle + math.pi / 2 + 0.6 * math.sin(3 * angle)
        viewmat = planar_viewmat(x, z, yaw)
        image = render_scene(scene, viewmat, K, width, height)
        image = image + noise_std * torch.randn(image.shape, generator=g)
        pixels = (image.clamp(0, 1) * 255).round().to(torch.uint8)
        views.append(
            dataset.View(
                name=f"view_{i:03d}.png",
                viewmat=viewmat,
                intrinsics=K.clone(),
                width=width,
                height=height,
                image=pixels,
            )
        )
    return views


def initial_map(
    scene: SyntheticScene, num_points: int = 600, position_noise: float = 0.02, seed: int = 0
) -> gaussian_module.Gaussian:
    """COLMAP-like initialization: sparse noisy surface points with their colors."""
    g = torch.Generator().manual_seed(seed + 2)
    index = torch.randperm(scene.means.shape[0], generator=g)[:num_points]
    points = scene.means[index] + position_noise * torch.randn(num_points, 3, generator=g)
    colors = scene.colors[index].clone()
    return gaussian_module.Gaussian.from_points(points, colors, device=torch.device("cpu"))
