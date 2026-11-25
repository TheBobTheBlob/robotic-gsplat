# Render speed of the full map and of every map saved by prune_with_renders.py --save-maps (and prune_control.py).
#   uv run python scripts/prune_fps.py runs/playroom_photometric_seed42 --tag pup_protocol
# Renders every test view at full resolution, after warm-up, with the GPU synchronized.
# Writes RUN_FOLDER/prune_fps[_TAG].json; with --ply also exports every map as a .ply next to its .pt file.

import argparse
import json
import pathlib
import time

import torch

import colmap
from gaussian import dataset, gaussian, renderer


@torch.no_grad()
def frames_per_second(g: gaussian.Gaussian, views: list[dataset.View], repeats: int) -> float:
    for view in views[:5]:  # warm-up
        renderer.render_view(g, view)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        for view in views:
            renderer.render_view(g, view)
    torch.cuda.synchronize()
    return repeats * len(views) / (time.perf_counter() - start)


parser = argparse.ArgumentParser(description="Benchmark render speed of the full and pruned maps.")
parser.add_argument("run_folder", type=pathlib.Path)
parser.add_argument("--tag", default="", help="same as prune_with_renders.py --tag")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--ply", action="store_true", help="also export each map to .ply (full map: RUN_FOLDER/gaussians.ply)")
args = parser.parse_args()
suffix = f"_{args.tag}" if args.tag else ""

config = json.loads((args.run_folder / "config.json").read_text())
data_folder = pathlib.Path(config["data_folder"])
_train_views, test_views = dataset.load_split(
    colmap.load(colmap.find(data_folder)), data_folder, config["test_every"], gaussian.DEVICE
)
maps = {"full": args.run_folder / "gaussians.pt"}
maps |= {path.stem: path for path in sorted((args.run_folder / f"pruned{suffix}").glob("*.pt"))}

rows = []
for name, path in maps.items():
    g = gaussian.Gaussian.load(path)
    rows.append({"map": name, "num_gaussians": len(g), "fps": frames_per_second(g, test_views, args.repeats)})
    print(f"{name:>20} {len(g):>9,} Gaussians {rows[-1]['fps']:8.1f} fps", flush=True)
    if args.ply:
        g.save_ply(path.with_suffix(".ply"))

width, height = test_views[0].width, test_views[0].height
output = args.run_folder / f"prune_fps{suffix}.json"
output.write_text(json.dumps({"resolution": [width, height], "rows": rows}, indent=2))
print(f"Wrote {output}")
