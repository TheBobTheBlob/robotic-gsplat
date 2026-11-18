import logging
import pathlib
from dataclasses import dataclass

import numpy as np
import pycolmap
import torch
from PIL import Image

PINHOLE_MODELS = ["SIMPLE_PINHOLE", "PINHOLE"]

logger = logging.getLogger(__name__)


@dataclass
class View:
    name: str
    viewmat: torch.Tensor
    intrinsics: torch.Tensor
    width: int
    height: int
    image: torch.Tensor
    plane_normal: torch.Tensor | None = None

    def target(self) -> torch.Tensor:
        return self.image.float() / 255.0


def load_image(image_path: pathlib.Path) -> torch.Tensor:
    with Image.open(image_path) as source:
        array = np.asarray(source.convert("RGB")).copy()
    return torch.from_numpy(array)


def downscale(view: View, factor: int) -> View:
    if factor < 1:
        raise ValueError(f"Downscale factor must be >= 1, got {factor}")
    elif factor == 1:
        return view

    width, height = view.width // factor, view.height // factor
    scale = torch.tensor([width / view.width, height / view.height, 1.0], device=view.intrinsics.device)
    image = torch.nn.functional.interpolate(
        view.image.permute(2, 0, 1)[None].float(), size=(height, width), mode="area"
    )

    return View(
        name=view.name,
        viewmat=view.viewmat,
        intrinsics=view.intrinsics * scale[:, None],
        width=width,
        height=height,
        image=image[0].permute(1, 2, 0).round().to(torch.uint8),
        plane_normal=view.plane_normal,
    )


def camera_centers(views: list[View]) -> torch.Tensor:
    rotations = torch.stack([view.viewmat[:3, :3] for view in views])
    translations = torch.stack([view.viewmat[:3, 3] for view in views])
    return -(rotations.transpose(1, 2) @ translations.unsqueeze(-1)).squeeze(-1)


def estimate_ground_normal(views: list[View]) -> torch.Tensor:
    centers = camera_centers(views)
    _, spread, directions = torch.linalg.svd(centers - centers.mean(dim=0))
    if len(views) < 3 or spread[1] < 0.05 * spread[0] or spread[2] > 0.2 * spread[1]:
        raise ValueError(
            f"Camera centres do not span a plane (extent along principal axes: {spread.tolist()}); "
            "pass the ground normal to set_ground_plane yourself"
        )
    normal = directions[-1]
    mean_y_axis = torch.stack([view.viewmat[1, :3] for view in views]).mean(dim=0)
    return normal if normal @ mean_y_axis >= 0 else -normal


def set_ground_plane(views: list[View], normal: torch.Tensor) -> None:
    for view in views:
        view.plane_normal = view.viewmat[:3, :3] @ normal.to(view.viewmat)


def _viewmat(image: pycolmap.Image) -> torch.Tensor:
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :] = image.cam_from_world().matrix()
    return torch.from_numpy(viewmat)


def load_views(reconstruction: pycolmap.Reconstruction, image_folder: pathlib.Path, device: torch.device) -> list[View]:
    views: list[View] = []

    for image in sorted(reconstruction.images.values(), key=lambda i: i.name):
        if not image.has_pose:
            continue

        image_path = image_folder / image.name

        if not image_path.exists():
            logger.warning(f"Skipping missing image: {image_path}")
            continue

        camera = reconstruction.cameras[image.camera_id]
        if camera.model_name not in PINHOLE_MODELS:
            raise ValueError(f"Unsupported camera model {camera.model_name} for image {image.name}")

        pixels = load_image(image_path).to(device)
        if pixels.shape[:2] != (camera.height, camera.width):
            raise ValueError(f"Image dimensions for {image.name} do not match its COLMAP camera")

        views.append(
            View(
                name=image.name,
                viewmat=_viewmat(image).to(device),
                intrinsics=torch.as_tensor(camera.calibration_matrix(), dtype=torch.float32, device=device),
                width=camera.width,
                height=camera.height,
                image=pixels,
            )
        )

    if not views:
        raise RuntimeError("No valid registered training images found.")

    return views


def train_test_split(views: list[View], test_every: int = 8) -> tuple[list[View], list[View]]:
    train = [view for index, view in enumerate(views) if index % test_every != 0]
    test = [view for index, view in enumerate(views) if index % test_every == 0]
    return train, test


def load_split(
    reconstruction: pycolmap.Reconstruction, data_folder: pathlib.Path, test_every: int, device: torch.device
) -> tuple[list[View], list[View]]:
    views = load_views(reconstruction, data_folder / "images", device)
    if test_every <= 0:
        return views, []
    return train_test_split(views, test_every=test_every)
