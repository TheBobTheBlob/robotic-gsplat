# Shareable table and collage for a pruning study over several seeds.
#   uv run python scripts/prune_figures.py runs/playroom_photometric_seed{42,43,44} --view DSC05763 --tag pup_protocol
# Reads, from each run folder, compare_prune[_TAG].json (prune_with_renders.py), control[_TAG].json (prune_control.py)
# and prune_fps[_TAG].json (prune_fps.py). Several --tag values pool repeated runs (fine-tuning is not deterministic).
# Numbers are means ± standard errors over run folders x tags; FPS comes from the tags that have a prune_fps file; the
# collage shows the renders of the first run folder and tag. Writes OUTPUT/table_prune[_TAG].png and
# OUTPUT/collage_prune[_TAG]_VIEW.png, named after the first tag.

import argparse
import json
import pathlib
import statistics

from PIL import Image, ImageDraw, ImageFont

LABELS = {
    "opacity": "Opacity",
    "visual": "Visual",
    "pose": "Pose (JᵀJ)",
    "both": "Visual + pose",
    "pup": "PUP 3D-GS",
    "pup_pose": "PUP + pose",
}
GREEN, TEXT, GREY = (0, 110, 0), (20, 20, 20), (80, 80, 80)


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def load(run: pathlib.Path, suffix: str) -> tuple[dict, dict]:
    rows = {(r["method"], r["kept"]): r for r in json.loads((run / f"compare_prune{suffix}.json").read_text())}
    control = run / f"control{suffix}.json"
    if control.exists():
        rows[("control", 1.0)] = json.loads(control.read_text())
    fps_file = run / f"prune_fps{suffix}.json"
    fps = {r["map"]: r["fps"] for r in json.loads(fps_file.read_text())["rows"]} if fps_file.exists() else {}
    return rows, fps


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def se(values: list[float]) -> float:  # standard error of the mean
    return statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0


parser = argparse.ArgumentParser(description="Table and collage of a multi-seed pruning study.")
parser.add_argument("runs", type=pathlib.Path, nargs="+", help="run folders, one per seed")
parser.add_argument("--view", required=True, help="test view stem rendered by prune_with_renders.py")
parser.add_argument("--tag", nargs="+", default=[""], help="prune_with_renders.py --tag; several pool repeats")
parser.add_argument("--kept", type=float, default=0.1, help="budget to show (default: 0.1)")
parser.add_argument("--title", default=None, help="figure title")
parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("runs"))
args = parser.parse_args()
suffixes = [f"_{tag}" if tag else "" for tag in args.tag]
suffix = suffixes[0]
title = args.title or f"Pruning to {args.kept:.0%}" + (f" ({args.tag[0]})" if args.tag[0] else "")
results = [load(run, s) for run in args.runs for s in suffixes]
has_control = all(("control", 1.0) in rows for rows, _ in results)
methods = [m for m in LABELS if all((m, args.kept) in rows for rows, _ in results)]
pct = round(args.kept * 100)

# (label, results key, fps key, render file); the ground truth photo is added to the collage separately
entries = [("Full map (original)", ("full", 1.0), "full", "full_100.png")]
if has_control:
    entries.append(("Full map + same fine-tune (control)", ("control", 1.0), "full_finetuned_100", "full_finetuned_100.png"))
entries += [(f"{LABELS[m]}, keep {args.kept:.0%}", (m, args.kept), f"{m}_{pct}", f"{m}_{pct}.png") for m in methods]


def stats(key: tuple[str, float], fps_key: str) -> dict[str, float | None]:
    rows = [r[key] for r, _ in results]
    fps = [f[fps_key] for _, f in results if fps_key in f]
    base = [f["full"] for _, f in results if fps_key in f]
    return {
        "count": mean([r["num_gaussians"] for r in rows]),
        "psnr": mean([r["test_psnr"] for r in rows]),
        "median": mean([r["error_median"] for r in rows]),
        "median_se": se([r["error_median"] for r in rows]),
        "p75": mean([r["error_p75"] for r in rows]),
        "fps": mean(fps) if fps else None,
        "speedup": mean(fps) / mean(base) if fps and base else None,
    }


summary = [stats(key, fps_key) for _, key, fps_key, _ in entries]
pruned = range(len(entries) - len(methods), len(entries))
best_median = min(pruned, key=lambda i: summary[i]["median"]) if methods else -1
best_p75 = min(pruned, key=lambda i: summary[i]["p75"]) if methods else -1
repeats = f" x {len(suffixes)} repeats" if len(suffixes) > 1 else ""
subtitle = f"Mean ± standard error over {len(args.runs)} run folder(s){repeats} (n = {len(results)}): " + ", ".join(
    run.name.rsplit("_", 1)[-1] for run in args.runs
)
notes = [
    "Error = localization error from perturbed starts, lower is better. FPS at full test resolution.",
    "Control = full map given the same extra fine-tuning without pruning. Green = lowest among pruned maps (check",
    "the standard errors before calling it better: fine-tuning on the GPU is not deterministic).",
]

# ---- table ----
head = ["Map", "Gaussians", "PSNR (dB)", "Error median", "Error p75", "FPS", "Speed-up"]
cells = [
    [
        label,
        f"{s['count'] / 1e3:,.0f}k",
        f"{s['psnr']:.2f}",
        f"{s['median']:.4f} ± {s['median_se']:.4f}",
        f"{s['p75']:.4f}",
        f"{s['fps']:,.0f}" if s["fps"] is not None else "n/a",
        f"{s['speedup']:.1f}x" if s["speedup"] is not None else "n/a",
    ]
    for (label, *_), s in zip(entries, summary)
]
regular, bold = font(19), font(19, True)
widths = [max(bold.getlength(row[c]) for row in [head] + cells) + 34 for c in range(len(head))]
row_h, pad, top = 40, 20, 80
width = int(sum(widths)) + 2 * pad
height = top + row_h * (len(cells) + 1) + 40 + 24 * len(notes)
table = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(table)
draw.text((pad, 16), title, font=font(22, True), fill="black")
draw.text((pad, 48), subtitle, font=font(16), fill=GREY)
for i, row in enumerate([head] + cells):
    y = top + i * row_h
    if i == 0:
        draw.rectangle([pad, y, width - pad, y + row_h], fill=(235, 238, 245))
    elif i % 2 == 0:
        draw.rectangle([pad, y, width - pad, y + row_h], fill=(248, 248, 248))
    x = pad
    for c, cell in enumerate(row):
        best = i > 0 and ((i - 1 == best_median and c == 3) or (i - 1 == best_p75 and c == 4))
        draw.text((x + 12, y + 9), cell, font=bold if i == 0 or best else regular, fill=GREEN if best else TEXT)
        x += widths[c]
for j, note in enumerate(notes):
    draw.text((pad, top + (len(cells) + 1) * row_h + 12 + 24 * j), note, font=font(16), fill=GREY)
args.output.mkdir(parents=True, exist_ok=True)
table_path = args.output / f"table_prune{suffix}.png"
table.save(table_path)

# ---- collage ----
config = json.loads((args.runs[0] / "config.json").read_text())
photo = next(p for p in (pathlib.Path(config["data_folder"]) / "images").iterdir() if p.stem == args.view)
render_folder = args.runs[0] / f"prune_renders{suffix}"
tiles = [("Ground truth photo", photo, None)] + [
    (label, render_folder / render, s) for (label, _key, _fps, render), s in zip(entries, summary)
]
tile_w, cols = 600, 3
first = Image.open(photo)
tile_h = round(first.height * tile_w / first.width)
caption, head_h, foot_h = 92, 70, 20 + 24 * len(notes)
rows_n = -(-len(tiles) // cols)
canvas = Image.new("RGB", (cols * (tile_w + 14) + 14, head_h + rows_n * (tile_h + caption + 14) + foot_h), "white")
draw = ImageDraw.Draw(canvas)
draw.text((14, 14), title, font=font(24, True), fill="black")
draw.text((14, 44), f"Test view {args.view}, renders from {args.runs[0].name}. {subtitle}.", font=font(16), fill=GREY)
for i, (label, path, s) in enumerate(tiles):
    x, y = 14 + (i % cols) * (tile_w + 14), head_h + (i // cols) * (tile_h + caption + 14)
    canvas.paste(Image.open(path).convert("RGB").resize((tile_w, tile_h), Image.LANCZOS), (x, y))
    draw.text((x, y + tile_h + 6), label, font=font(18, True), fill="black")
    if s is None:
        continue
    fps = f"  |  {s['fps']:,.0f} FPS" if s["fps"] is not None else ""
    draw.text((x, y + tile_h + 32), f"{s['count'] / 1e3:,.0f}k Gaussians  |  PSNR {s['psnr']:.2f} dB{fps}", font=font(16), fill=TEXT)
    best = i - 1 == best_median
    line = f"error median {s['median']:.4f} ± {s['median_se']:.4f}  |  p75 {s['p75']:.4f}"
    draw.text((x, y + tile_h + 54), line, font=font(16), fill=GREEN if best else TEXT)
for j, note in enumerate(notes):
    draw.text((14, canvas.height - foot_h + 10 + 24 * j), note, font=font(16), fill=GREY)
collage_path = args.output / f"collage_prune{suffix}_{args.view}.png"
canvas.save(collage_path)
print(f"Wrote {table_path} and {collage_path}")
