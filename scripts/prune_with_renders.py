"""Run scripts/compare_prune.py's comparison unchanged, and also save a render of one test view per pruned map.

    uv run python scripts/prune_with_renders.py runs/playroom_photometric DSC05763 [--keep 0.25 0.1]
Writes RUN_FOLDER/compare_prune.json (same rows as compare_prune.py) and RUN_FOLDER/prune_renders/*.png
"""

import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # to import compare_prune
import compare_prune as cp  # noqa: E402

import colmap  # noqa: E402
from gaussian import dataset, gaussian, localization, renderer  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("run_folder", type=pathlib.Path)
parser.add_argument("view", help="test view stem to render, e.g. DSC05763")
parser.add_argument("--keep", type=float, nargs="+", default=[0.25, 0.1])
parser.add_argument("--finetune", type=int, default=300)
parser.add_argument("--starts", type=int, default=3)
parser.add_argument("--perturb-pixels", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
levels = (4, 2, 1)

config = json.loads((args.run_folder / "config.json").read_text())
data_folder = pathlib.Path(config["data_folder"])
full = cp.gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
reconstruction = colmap.load(colmap.find(data_folder))
train_views, test_views = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)
target = next(v for v in test_views if pathlib.Path(v.name).stem == args.view)
steps = localization.pixel_steps(full, train_views)

render_folder = args.run_folder / "prune_renders"
render_folder.mkdir(exist_ok=True)


@torch.no_grad()
def save_render(g: gaussian.Gaussian, name: str) -> None:
    renders, _, _ = renderer.render_view(g, target)
    renderer.tensor_to_image(renders[0]).save(render_folder / f"{name}.png")


visual = cp.visual_scores(full, train_views)
pose = cp.pose_scores(full, train_views, steps)
scores = {"opacity": full.opacities.detach(), "visual": visual, "pose": pose, "both": cp.ranks(visual) + cp.ranks(pose)}

rows = []
result = cp.evaluate(full, test_views, steps, levels, args.starts, args.perturb_pixels, args.seed)
rows.append({"method": "full", "kept": 1.0, "num_gaussians": len(full), **result})
save_render(full, "full_100")
print(f"{'full map':>8} {1:>5.0%} {len(full):>10,} | {result['test_psnr']:>9.2f} | {result['error_median']:>12.5f} {result['error_p75']:>8.5f} | {result['seconds_mean']:>7.3f}", flush=True)

for fraction in args.keep:
    count = max(1, round(fraction * len(full)))
    for method in cp.METHODS:
        torch.manual_seed(args.seed)
        pruned = cp.keep_top(full, scores[method], count)
        cp.finetune(pruned, train_views, args.finetune, args.seed)
        result = cp.evaluate(pruned, test_views, steps, levels, args.starts, args.perturb_pixels, args.seed)
        rows.append({"method": method, "kept": fraction, "num_gaussians": len(pruned), **result})
        save_render(pruned, f"{method}_{round(fraction * 100)}")
        print(f"{method:>8} {fraction:>5.0%} {len(pruned):>10,} | {result['test_psnr']:>9.2f} | {result['error_median']:>12.5f} {result['error_p75']:>8.5f} | {result['seconds_mean']:>7.3f}", flush=True)

(args.run_folder / "compare_prune.json").write_text(json.dumps(rows, indent=2))
print("done")
