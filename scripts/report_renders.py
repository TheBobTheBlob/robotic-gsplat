# The report's render strip (Fig. 4): one test view from the full map's control and from maps pruned to 1% with the
# visual, PUP and visual + pose scores (PUP protocol: 2 rounds x 5,000 fine-tuning steps), next to the test photo.
#   uv run python scripts/report_renders.py runs/playroom_photometric_seed42 DSC05763 --output renders_1pct.jpg
# The control render comes from prune_renders_pup_protocol/full_finetuned_100.png (prune_control.py --tag
# pup_protocol); pass --control-render to use another one. Individual renders are saved next to --output.

import argparse
import json
import pathlib
import sys

import torch
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # to import compare_prune
import compare_prune as cp

import colmap
from gaussian import dataset, gaussian, localization, renderer

parser = argparse.ArgumentParser(description="Render strip of one test view at a tight budget.")
parser.add_argument("run_folder", type=pathlib.Path)
parser.add_argument("view", help="test view stem, e.g. DSC05763")
parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("renders_1pct.jpg"))
parser.add_argument("--keep", type=float, default=0.01)
parser.add_argument("--methods", nargs="+", default=["visual", "pup", "both"])
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--finetune", type=int, default=5000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--control-render", type=pathlib.Path, default=None)
parser.add_argument("--width", type=int, default=520, help="width of each panel in pixels")
args = parser.parse_args()

config = json.loads((args.run_folder / "config.json").read_text())
data = pathlib.Path(config["data_folder"])
full = gaussian.Gaussian.load(args.run_folder / "gaussians.pt")
train, test = dataset.load_split(colmap.load(colmap.find(data)), data, config["test_every"], gaussian.DEVICE)
target = next(v for v in test if pathlib.Path(v.name).stem == args.view)
steps = localization.pixel_steps(full, train)
folder = args.output.parent
folder.mkdir(parents=True, exist_ok=True)

panels = [renderer.tensor_to_image(target.target())]
control = args.control_render or args.run_folder / "prune_renders_pup_protocol" / "full_finetuned_100.png"
panels.append(Image.open(control).convert("RGB"))
for method in args.methods:
    scores = cp.method_scores(method, full, train, steps)
    pruned = cp.prune(full, method, args.keep, train, steps, args.finetune, args.rounds, args.seed, scores)
    with torch.no_grad():
        image = renderer.tensor_to_image(renderer.render_view(pruned, target)[0][0])
    image.save(folder / f"{method}_{args.keep:g}.png")
    panels.append(image)
    print(f"{method}: {len(pruned):,} Gaussians", flush=True)

w = args.width
panels = [p.convert("RGB").resize((w, round(p.height * w / p.width)), Image.LANCZOS) for p in panels]
gap = 10
strip = Image.new("RGB", (len(panels) * w + (len(panels) - 1) * gap, panels[0].height), "white")
for k, p in enumerate(panels):
    strip.paste(p, (k * (w + gap), 0))
strip.save(args.output, quality=88)
print(f"Wrote {args.output}")
