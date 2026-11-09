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
    )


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
