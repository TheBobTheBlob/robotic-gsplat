import argparse
import pathlib

from .main import extract, find, info, load

__all__ = ["extract", "find", "info", "load"]


def main() -> None:
    argument_parser = argparse.ArgumentParser(description="COLMAP reconstruction utility")
    argument_parser.add_argument("image_folder", type=pathlib.Path, help="Path to the folder containing images")
    argument_parser.add_argument(
        "output_folder", type=pathlib.Path, help="Path to the output folder for COLMAP results"
    )
    argument_parser.add_argument(
        "--matching_method",
        type=str,
        choices=["exhaustive", "sequential"],
        default="exhaustive",
        help="Matching method to use for feature matching (default: exhaustive)",
    )
    argument_parser.add_argument(
        "--map_index",
        type=int,
        default=None,
        help="Index of the map to use (default: None, which selects the best map based on the number of images)",
    )

    args = argument_parser.parse_args()
    extract(
        image_folder=args.image_folder,
        output_folder=args.output_folder,
        matching_method=args.matching_method,
        map_index=args.map_index,
    )
