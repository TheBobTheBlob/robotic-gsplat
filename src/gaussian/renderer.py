from typing import Any

import gsplat
import numpy as np
import torch
from PIL import Image

from gaussian import dataset, gaussian

# Rasterization backend. Defaults to gsplat's CUDA implementation. Tests and CPU experiments swap in
# the pure PyTorch reference (``use_reference_backend``); production code never changes it.
RASTERIZE = gsplat.rasterization


def use_reference_backend() -> None:
    """Route all rendering through ``gaussian.reference.rasterization`` (CPU / float64 capable)."""
    global RASTERIZE
    from gaussian import reference

    RASTERIZE = reference.rasterization


def use_gsplat_backend() -> None:
    """Restore gsplat's CUDA rasterizer."""
    global RASTERIZE
    RASTERIZE = gsplat.rasterization


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().clamp(0, 1).cpu().numpy()
    if array.shape[-1] == 1:
        array = array[..., 0]
    return Image.fromarray((array * 255).astype(np.uint8))


def render(
    gaussians: gaussian.Gaussian,
    viewmat: torch.Tensor,
    intrinsics: torch.Tensor,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    absgrad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    return RASTERIZE(
        means=gaussians.means,
        quats=gaussians.quats,
        scales=gaussians.scales,
        opacities=gaussians.opacities,
        colors=gaussians.colors,
        viewmats=viewmat.unsqueeze(0),
        Ks=intrinsics.unsqueeze(0),
        width=width,
        height=height,
        packed=False,
        near_plane=near_plane,
        far_plane=far_plane,
        absgrad=absgrad,
    )


def render_view(
    gaussians: gaussian.Gaussian, view: dataset.View, absgrad: bool = False
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    return render(
        gaussians=gaussians,
        viewmat=view.viewmat,
        intrinsics=view.intrinsics,
        width=view.width,
        height=view.height,
        absgrad=absgrad,
    )
