import logging
import pathlib
from typing import Literal

import numpy as np
import pycolmap

type MatchingMethod = Literal["exhaustive", "sequential"]
IMAGE_FORMATS = [".jpg", ".jpeg", ".png"]

logger = logging.getLogger(__name__)


def extract(
    image_folder: pathlib.Path,
    output_folder: pathlib.Path,
    matching_method: MatchingMethod,
    map_index: int | None = None,
) -> pathlib.Path:
    if not image_folder.exists():
        raise FileNotFoundError(f"Image folder {image_folder} does not exist")

    output_folder.mkdir(parents=True, exist_ok=True)
    colmap_folder = output_folder / "colmap"
    colmap_folder.mkdir(parents=True, exist_ok=True)
    database_path = colmap_folder / "database.db"
    sparse_path = colmap_folder / "sparse"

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

    # None means find the best map based on the number of images
    if map_index is None:
        map_index = max(maps, key=lambda index: maps[index].num_reg_images())

    if map_index not in maps:
        raise ValueError(f"Map index {map_index} is not valid. Available maps: {list(maps.keys())}")

    pycolmap.undistort_images(
        output_path=output_folder, input_path=sparse_path / str(map_index), image_path=image_folder
    )

    return output_folder


def load(path: pathlib.Path) -> pycolmap.Reconstruction:
    if not path.exists():
        raise FileNotFoundError(f"Colmap reconstruction path {path} does not exist")
    return pycolmap.Reconstruction(path)


def info(reconstruction_path: pathlib.Path) -> None:
    reconstruction = load(reconstruction_path)
    logger.info(f"Colmap reconstruction at {reconstruction_path}:")
    logger.info(f"Number of images: {len(reconstruction.images)}")
    logger.info(f"Number of points: {len(reconstruction.points3D)}")
    logger.info(f"Number of cameras: {len(reconstruction.cameras)}")

    points = np.array([point.xyz for point in reconstruction.points3D.values()], dtype=np.float32)
    colors = np.array([point.color for point in reconstruction.points3D.values()], dtype=np.float32) / 255.0

    logger.info(f"Points: {points.shape}")
    logger.info(f"Colors: {colors.shape}")


def find(data_folder: pathlib.Path) -> pathlib.Path:
    for candidate in (data_folder / "sparse" / "0", data_folder / "sparse"):
        if (candidate / "cameras.bin").exists() or (candidate / "cameras.txt").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP model found in {data_folder}/sparse/0 or {data_folder}/sparse")
