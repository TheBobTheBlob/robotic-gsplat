"""Shared fixtures. Tests run on CPU with the pure PyTorch reference rasterizer; tests marked ``gpu``
additionally exercise gsplat's CUDA kernels and are skipped when CUDA is unavailable."""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gaussian import dataset, gaussian, renderer, synthetic

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: requires CUDA and gsplat's compiled kernels")
    config.addinivalue_line("markers", "slow: takes more than a few seconds on CPU")


@pytest.fixture(autouse=True)
def reference_backend():
    renderer.use_reference_backend()
    yield
    renderer.use_reference_backend()


@pytest.fixture(scope="session")
def small_scene() -> synthetic.SyntheticScene:
    return synthetic.make_scene(points_per_wall=250, seed=0)


@pytest.fixture(scope="session")
def small_views(small_scene) -> list[dataset.View]:
    return synthetic.make_views(small_scene, num_views=8, width=32, height=24, noise_std=0.005)


def tiny_map(dtype: torch.dtype = torch.float64, device: str = "cpu") -> gaussian.Gaussian:
    """Four well-separated, fully visible Gaussians in front of a camera at the origin."""
    means = torch.tensor([[-0.3, -0.1, 2.0], [0.25, 0.1, 2.2], [0.0, 0.2, 1.8], [0.1, -0.25, 2.4]], dtype=dtype)
    log_scales = torch.log(
        torch.tensor([[0.12, 0.08, 0.05], [0.09, 0.14, 0.05], [0.1, 0.1, 0.1], [0.15, 0.07, 0.06]], dtype=dtype)
    )
    quats = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.3, 0.0], [0.8, 0.0, 0.0, 0.6], [1.0, 0.2, 0.0, 0.1]], dtype=dtype
    )
    opacity_logits = torch.tensor([0.5, 0.2, -0.1, 0.3], dtype=dtype)
    colors = torch.tensor([[0.9, 0.2, 0.1], [0.1, 0.8, 0.3], [0.2, 0.3, 0.9], [0.7, 0.7, 0.1]], dtype=dtype)
    return gaussian.Gaussian(means, log_scales, quats, opacity_logits, colors).to(device)


def tiny_view(
    dtype: torch.dtype = torch.float64, device: str = "cpu", width: int = 20, height: int = 16
) -> dataset.View:
    """Observed image = render of a slightly different map (so residuals are non-zero)."""
    truth = tiny_map(dtype, device)
    with torch.no_grad():
        truth.params["colors"].mul_(0.95).add_(0.02)
        truth.params["means"][:, 0].add_(0.01)
    K = torch.tensor([[24.0, 0.0, width / 2], [0.0, 24.0, height / 2], [0.0, 0.0, 1.0]], dtype=torch.float32)
    viewmat = torch.eye(4, dtype=dtype)
    with torch.no_grad():
        image, _, _ = renderer.render(truth, viewmat, K.to(dtype), width, height)
    pixels = (image[0].clamp(0, 1) * 255).round().to(torch.uint8)
    return dataset.View("tiny", viewmat.to(device), K.to(dtype).to(device), width, height, pixels.to(device))
