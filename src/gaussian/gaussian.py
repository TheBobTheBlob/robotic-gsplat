import pathlib
from typing import Self

import numpy as np
import pycolmap
import torch
from scipy.spatial import KDTree
from torch import nn
import gsplat




DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Constant of the degree-0 spherical harmonic, used to convert RGB colors to the .ply color format
SH_C0 = 0.28209479177387814


def estimate_scales(points: torch.Tensor, k: int = 3) -> torch.Tensor:
    points_np = points.detach().cpu().numpy()
    tree = KDTree(points_np)

    distances, _ = tree.query(points_np, k=k + 1)
    mean_distances = distances[:, 1:].mean(axis=1)
    scales = np.maximum(mean_distances, 1e-6)

    return torch.tensor(scales, dtype=torch.float32, device=points.device)


class Gaussian(nn.Module):
    def __init__(
        self,
        means: torch.Tensor,
        scales: torch.Tensor,
        quats: torch.Tensor,
        opacities: torch.Tensor,
        colors: torch.Tensor,
    ) -> None:
        super().__init__()

        self.params = nn.ParameterDict(
            {
                "means": torch.nn.Parameter(means),
                "scales": torch.nn.Parameter(scales),
                "quats": torch.nn.Parameter(quats),
                "opacities": torch.nn.Parameter(opacities),
                "colors": torch.nn.Parameter(colors),
            }
        )
    def save_ply(self, file_path: pathlib.Path) -> None:
        """Export to the standard 3DGS .ply format, readable by gsplat's viewer, SuperSplat and LightGaussian."""
        file_path.parent.mkdir(parents=True, exist_ok=True)
        params = {name: parameter.detach().cpu() for name, parameter in self.params.items()}

        # Colors are stored as plain RGB; .ply stores them as degree-0 spherical harmonics with no higher orders
        sh0 = ((params["colors"] - 0.5) / SH_C0).unsqueeze(1)
        sh_rest = torch.zeros(len(self), 0, 3)

        # Scales are log-scales and opacities are logits, which is what .ply expects
        gsplat.export_splats(
            means=params["means"],
            scales=params["scales"],
            quats=params["quats"],
            opacities=params["opacities"],
            sh0=sh0,
            shN=sh_rest,
            format="ply",
            save_to=str(file_path),
        )

    @classmethod
    def from_points(cls, points: torch.Tensor, colors: torch.Tensor, device: torch.device = DEVICE) -> Self:
        num_points = points.shape[0]

        initial_scales = estimate_scales(points)
        scales = torch.log(initial_scales)[:, None].repeat(1, 3)

        quats = torch.zeros(num_points, 4, device=device)
        quats[:, 0] = 1.0

        initial_opacity = 0.1
        opacity_logits = torch.full((num_points,), torch.logit(torch.tensor(initial_opacity)).item(), device=device)

        return cls(means=points, scales=scales, quats=quats, opacities=opacity_logits, colors=colors).to(device)

    @classmethod
    def from_reconstruction(cls, reconstruction: pycolmap.Reconstruction, device: torch.device = DEVICE) -> Self:
        points3d = list(reconstruction.points3D.values())
        points = torch.from_numpy(np.array([point.xyz for point in points3d], dtype=np.float32))
        colors = torch.from_numpy(np.array([point.color for point in points3d], dtype=np.float32) / 255.0)

        return cls.from_points(points, colors, device=device)

    def save(self, file_path: pathlib.Path) -> None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({name: parameter.detach().cpu() for name, parameter in self.params.items()}, file_path)

    @classmethod
    def load(cls, file_path: pathlib.Path, device: torch.device = DEVICE) -> Self:
        params = torch.load(file_path, map_location="cpu", weights_only=True)
        return cls(**params).to(device)

    @property
    def means(self) -> torch.Tensor:
        return self.params["means"]

    @property
    def opacities(self) -> torch.Tensor:
        return self.params["opacities"].sigmoid()

    @property
    def scales(self) -> torch.Tensor:
        return self.params["scales"].exp()

    @property
    def quats(self) -> torch.Tensor:
        return self.params["quats"]

    @property
    def colors(self) -> torch.Tensor:
        return self.params["colors"]

    def __len__(self) -> int:
        return self.means.shape[0]
