# Control for prune_with_renders.py: give the full map the same frozen-count fine-tuning the pruned maps get, without
# pruning, and evaluate it the same way. Pruned maps receive rounds x finetune extra photometric steps, so they should
# be compared against this map rather than the original full map.
#   uv run python scripts/prune_control.py runs/playroom_photometric_seed42 DSC05763 --rounds 2 --finetune 5000 --tag pup_protocol
# Writes RUN_FOLDER/control[_TAG].json, RUN_FOLDER/pruned[_TAG]/full_finetuned_100.pt and
# RUN_FOLDER/prune_renders[_TAG]/full_finetuned_100.png, next to prune_with_renders.py's outputs.

import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # to import compare_prune
import compare_prune as cp  # noqa: E402

import colmap  # noqa: E402
from gaussian import dataset, gaussian, localization, renderer  # noqa: E402

parser = argparse.ArgumentParser(description="Fine-tune the full map like the pruned maps, without pruning.")
parser.add_argument("run_folder", type=pathlib.Path)
parser.add_argument("view", help="test view stem to render, e.g. DSC05763")
parser.add_argument("--rounds", type=int, default=1, help="same as prune_with_renders.py --rounds")
parser.add_argument("--finetune", type=int, default=300, help="same as prune_with_renders.py --finetune")
parser.add_argument("--starts", type=int, default=3)
parser.add_argument("--perturb-pixels", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--tag", default="", help="same as prune_with_renders.py --tag")
args = parser.parse_args()
suffix = f"_{args.tag}" if args.tag else ""

config = json.loads((args.run_folder / "config.json").read_text())
data_folder = pathlib.Path(config["data_folder"])
full = gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
reconstruction = colmap.load(colmap.find(data_folder))
train_views, test_views = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)
steps = localization.pixel_steps(full, train_views)  # from the untouched full map, as in prune_with_renders.py

# Same loop as compare_prune.prune with nothing removed: a fresh trainer (fresh Adam) per round, seeded the same way.
control = cp.keep_top(full, torch.ones(len(full), device=full.means.device), len(full))  # detached copy
for round_index in range(args.rounds):
    torch.manual_seed(args.seed)
    cp.finetune(control, train_views, args.finetune, args.seed + round_index)

result = cp.evaluate(control, test_views, steps, (4, 2, 1), args.starts, args.perturb_pixels, args.seed)
row = {"method": "full_finetuned", "kept": 1.0, "num_gaussians": len(control), **result}
(args.run_folder / f"control{suffix}.json").write_text(json.dumps(row, indent=2))

(args.run_folder / f"pruned{suffix}").mkdir(exist_ok=True)
control.save(args.run_folder / f"pruned{suffix}" / "full_finetuned_100.pt")
render_folder = args.run_folder / f"prune_renders{suffix}"
render_folder.mkdir(exist_ok=True)
target = next(v for v in test_views if pathlib.Path(v.name).stem == args.view)
with torch.no_grad():
    renderer.tensor_to_image(renderer.render_view(control, target)[0][0]).save(render_folder / "full_finetuned_100.png")

print(
    f"control {len(control):,} Gaussians | test PSNR {result['test_psnr']:.2f} | "
    f"error median {result['error_median']:.5f} p75 {result['error_p75']:.5f}"
)
