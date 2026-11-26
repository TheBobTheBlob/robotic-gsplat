# Shareable table and chart for the hard pruning test (scripts/prune_hard.py) over several seeds and repeats.
#   uv run --with matplotlib python scripts/prune_hard_figures.py runs/playroom_photometric_seed{42,43,44} \
#       --tag hard hard_r2
# Reads RUN/prune_hard_TAG.json and, when present, the extra runs RUN/prune_hard_TAG'.json where TAG' replaces the
# first "hard" in TAG by "hard_VARIANT" for each --variants entry (default: mcmc, puppose, synth), e.g. hard_mcmc_r2.
# Success = translation and heading error both under the threshold, in pixel steps.
# Numbers are means ± standard errors over run folders x tags. Writes OUTPUT/table_prune_TAG.png and
# OUTPUT/chart_prune_TAG.png, named after the first tag.

import argparse
import json
import pathlib
import statistics

import matplotlib
from PIL import Image, ImageDraw, ImageFont
from scipy import stats

matplotlib.use("Agg")
from matplotlib import pyplot  # noqa: E402

# fixed order and colors (validated categorical palette, adjacent pairs); the control is a gray reference line
LABELS = {
    "both": "Visual + pose (ours)",
    "pup": "PUP 3D-GS",
    "pup_pose": "PUP + pose (ours)",
    "mcmc": "MCMC trained small",
    "visual": "Visual",
    "pose": "Pose (JᵀJ)",
}
COLORS = dict(zip(LABELS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")))
# maps scored on extra synthetic viewpoints (prune_hard.py --synthetic) share their method's color, drawn dotted
for _m in ("both", "pup", "pup_pose"):
    LABELS[f"{_m}_synth"], COLORS[f"{_m}_synth"] = f"{LABELS[_m]}, synthetic views", COLORS[_m]
GREEN, TEXT, GREY = (0, 110, 0), (20, 20, 20), (80, 80, 80)

parser = argparse.ArgumentParser(description="Table and chart of the hard pruning test.")
parser.add_argument("runs", type=pathlib.Path, nargs="+", help="run folders, one per seed")
parser.add_argument("--tag", nargs="+", default=["hard"], help="prune_hard.py --tag; several pool repeats")
parser.add_argument("--variants", nargs="+", default=["mcmc", "puppose", "synth"], help="extra prune_hard.py runs to merge")
parser.add_argument("--methods", nargs="+", default=None, help="maps to show (default: all found in every run)")
parser.add_argument("--name", default=None, help="output name suffix (default: the first tag)")
parser.add_argument("--title", default="Pruning to tight budgets, localization from far starts (playroom)")
parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("runs"))
args = parser.parse_args()

results = []
for run in args.runs:
    for tag in args.tag:
        rows = {}
        for name in [f"prune_hard_{tag}.json"] + [f"prune_hard_{tag.replace('hard', f'hard_{v}', 1)}.json" for v in args.variants]:
            if (run / name).exists():
                rows |= {(r["method"], r["kept"]): r for r in json.loads((run / name).read_text())}
        if ("control", 1.0) in rows:
            results.append(rows)
methods = [m for m in LABELS if all(any(k[0] == m for k in r) for r in results) and m in (args.methods or LABELS)]
budgets = sorted({k[1] for r in results for k in r if k[0] in methods}, reverse=True)
perturbs = sorted({p for r in results for v in r.values() for p in v if p.isdigit()}, key=int)


def success(rows: list[dict], threshold: float) -> float:
    return sum(r["error_px"] < threshold and r["heading_px"] < threshold for r in rows) / len(rows)


def values(key, fn) -> list[float]:
    return [fn(r[key]) for r in results if key in r]


def mean_se(v: list[float]) -> tuple[float, float]:
    return statistics.mean(v), statistics.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0.0


def paired_p(a, b, fn) -> float:  # paired t-test over runs: same full map and same starts
    common = [r for r in results if a in r and b in r]
    x, y = [fn(r[a]) for r in common], [fn(r[b]) for r in common]
    return stats.ttest_rel(x, y).pvalue if len(common) > 1 and x != y else 1.0


subtitle = f"Mean ± standard error over {len(args.runs)} seed(s) x {len(args.tag)} repeat(s) (n = {len(results)})"
mid = perturbs[len(perturbs) // 2]
ok5 = lambda p: lambda r: success(r[p], 5)  # noqa: E731
ok2 = lambda p: lambda r: success(r[p], 2)  # noqa: E731
med = lambda p: lambda r: statistics.median(x["error_px"] for x in r[p])  # noqa: E731
psnr = lambda r: r["test_psnr"]  # noqa: E731

# ---- table ----
head = ["Map", "Kept", "PSNR (dB)"] + [f"Within 5 px, {p} px starts" for p in perturbs]
head += [f"Within 2 px, {mid} px", f"Median error, {mid} px", f"vs PUP, {mid} px (p)"]
cells, best = [], set()
entries = [("control", 1.0)] + [(m, k) for k in budgets for m in methods if all((m, k) in r for r in results)]
for key in entries:
    label = "Full map + same fine-tune (control)" if key[0] == "control" else LABELS[key[0]]
    row = [label, f"{key[1]:.0%}", "{:.2f}".format(mean_se(values(key, psnr))[0])]
    row += ["{:.1%} ± {:.1%}".format(*mean_se(values(key, ok5(p)))) for p in perturbs]
    row += ["{:.1%}".format(mean_se(values(key, ok2(mid)))[0]), "{:.2f} px".format(mean_se(values(key, med(mid)))[0])]
    if key[0] in ("control", "pup") or not values(("pup", key[1]), psnr):
        row.append("")
    else:
        a, b = mean_se(values(key, ok5(mid)))[0], mean_se(values(("pup", key[1]), ok5(mid)))[0]
        row.append(f"{a - b:+.1%} ({paired_p(key, ('pup', key[1]), ok5(mid)):.3f})")
    cells.append(row)
for kept in budgets:  # best pruned value per budget and column, higher is better except the median error
    block = [i for i, k in enumerate(entries) if k[1] == kept and k[0] != "control"]
    for c in range(2, len(head) - 1):
        number = lambda i: float(cells[i][c].split()[0].rstrip("%"))  # noqa: E731
        best.add((min(block, key=number) if "Median" in head[c] else max(block, key=number), c))

font = lambda size, bold=False: ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)  # noqa: E731
notes = [
    "Success = translation and heading error both under the threshold, in pixel steps. Starts are random up to N px away.",
    "Pruned maps: 2 rounds x 5k fine-tuning steps (PUP protocol). MCMC: gsplat MCMCStrategy capped at the budget, trained",
    "from SfM for the same total steps, with our L1 loss (not gsplat's full recipe). Green = best per budget. Last column:",
    f"difference in within-5-px success vs PUP at the same budget, {mid} px starts, paired t-test over runs.",
]
regular, bold = font(18), font(18, True)
widths = [max(bold.getlength(r[c]) for r in [head] + cells) + 28 for c in range(len(head))]
row_h, pad, top = 36, 20, 80
width = int(sum(widths)) + 2 * pad
table = Image.new("RGB", (width, top + row_h * (len(cells) + 1) + 30 + 24 * len(notes)), "white")
draw = ImageDraw.Draw(table)
draw.text((pad, 16), args.title, font=font(22, True), fill="black")
draw.text((pad, 48), subtitle, font=font(16), fill=GREY)
for i, row in enumerate([head] + cells):
    y = top + i * row_h
    if i == 0:
        draw.rectangle([pad, y, width - pad, y + row_h], fill=(235, 238, 245))
    elif i > 1 and entries[i - 1][1] != entries[i - 2][1]:
        draw.line([pad, y, width - pad, y], fill=(150, 150, 150), width=2)  # budget separator
    x = pad
    for c, cell in enumerate(row):
        hit = i > 0 and (i - 1, c) in best
        draw.text((x + 10, y + 8), cell, font=bold if i == 0 or hit else regular, fill=GREEN if hit else TEXT)
        x += widths[c]
for j, note in enumerate(notes):
    draw.text((pad, top + (len(cells) + 1) * row_h + 12 + 24 * j), note, font=font(16), fill=GREY)
args.output.mkdir(parents=True, exist_ok=True)
stem = args.name or args.tag[0]
table_path = args.output / f"table_prune_{stem}.png"
table.save(table_path)

# ---- chart: one panel per start perturbation (within-5-px success) and one for PSNR, budget on a shared x axis ----
pyplot.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
panels = [(f"Within 5 px, starts up to {p} px", ok5(p), True) for p in perturbs] + [("Test PSNR (dB)", psnr, False)]
figure, axes = pyplot.subplots(1, len(panels), figsize=(4.2 * len(panels), 5.0), constrained_layout=True)
x = list(range(len(budgets)))
for ax, (name, fn, percent) in zip(axes, panels):
    scale = 100 if percent else 1
    control = mean_se(values(("control", 1.0), fn))[0] * scale
    ax.axhline(control, color="#8a8984", linestyle="--", linewidth=1.5)
    ax.text(x[-1] + 0.55, control, "control (full map)", color="#52514e", va="bottom", ha="right", fontsize=10)
    for m in methods:
        shown = [i for i, k in enumerate(budgets) if values((m, k), fn)]
        stats_ = [mean_se(values((m, budgets[i]), fn)) for i in shown]
        ys, es = [s[0] * scale for s in stats_], [s[1] * scale for s in stats_]
        width_ = 2.5 if "ours" in LABELS[m] else 2
        ax.errorbar([x[i] for i in shown], ys, yerr=es, color=COLORS[m], linewidth=width_,
                    linestyle=":" if m.endswith("_synth") else "-", marker="o", markersize=7, capsize=3,
                    markeredgecolor="white", markeredgewidth=1.5, label=LABELS[m], zorder=3 if "ours" in LABELS[m] else 2)
    ax.set_xticks(x, [f"{k:.0%}" for k in budgets])
    ax.set_xlim(-0.3, len(budgets) - 0.4)
    ax.set_xlabel("Gaussians kept")
    ax.set_title(name, fontsize=12, loc="left")
    ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
    ax.tick_params(colors="#52514e")
    if percent:
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
figure.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncol=3, fontsize=10)
figure.suptitle(f"{args.title}\n{subtitle}; error bars = standard error", fontsize=13, x=0.01, ha="left")
chart_path = args.output / f"chart_prune_{stem}.png"
figure.savefig(chart_path, dpi=150, facecolor="white")
print(f"Wrote {table_path} and {chart_path}")
