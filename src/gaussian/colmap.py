import logging
import pathlib
from typing import Literal

import numpy as np
import pycolmap

MATCHING_METHODS = Literal["exhaustive", "sequential"]
IMAGE_FORMATS = [".jpg", ".jpeg", ".png"]

logger = logging.getLogger(__name__)


def extract(image_folder: pathlib.Path, output_folder: pathlib.Path, matching_method: MATCHING_METHODS):

    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder {image_folder} does not exist")

    output_folder.mkdir(parents=True, exist_ok=True)
    database_path = output_folder / "database.db"
    sparse_path = output_folder / "sparse"
    sparse_path.mkdir(parents=True, exist_ok=True)

    images = [file for file in image_folder.iterdir() if file.suffix in IMAGE_FORMATS]
    logger.info(f"Found {len(images)} images in {image_folder}")

    pycolmap.extract_features(database_path=database_path, image_path=image_folder)

    match matching_method:
        case "exhaustive":
            pycolmap.match_exhaustive(database_path=database_path)
        case "sequential":
            pycolmap.match_sequential(database_path=database_path)
        case _:
            raise ValueError(f"Unknown matching method: {matching_method}")

    maps = pycolmap.incremental_mapping(database_path=database_path, image_path=image_folder, output_path=sparse_path)

    if not maps:
        raise RuntimeError("No maps were generated during incremental mapping")

    reconstruction = maps[0]
    reconstruction.write(sparse_path / "0")


def _load_colmap(path: pathlib.Path) -> pycolmap.Reconstruction:
    if not path.exists():
        raise FileNotFoundError(f"Colmap reconstruction path {path} does not exist")
    return pycolmap.Reconstruction(path)


def info(path: pathlib.Path) -> None:
    reconstruction = _load_colmap(path)
    logger.info(f"Colmap reconstruction at {path}:")
    logger.info(f"Number of images: {len(reconstruction.images)}")
    logger.info(f"Number of points: {len(reconstruction.points3D)}")
    logger.info(f"Number of cameras: {len(reconstruction.cameras)}")

    points = []
    colors = []

    for point in reconstruction.points3D.values():
        points.append(point.xyz)
        colors.append(point.color)

    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32) / 255.0

    logger.info(f"Points: {points.shape}")
    logger.info(f"Colors: {colors.shape}")


def load(path: pathlib.Path) -> pycolmap.Reconstruction:
    return _load_colmap(path)
