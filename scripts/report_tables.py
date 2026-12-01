# Numbers for the final report's tables and charts, pooled from the run folders.
#   uv run python scripts/report_tables.py runs [--output runs/report_tables.json]
# Reads, under RUNS:
#   Table 2 (training losses): playroom_{photometric,information,step}_seed{42,43,44} and playroom_uncertainty
#     (metrics.json, localization_test.json, gaussians.pt for the one-pixel step size).
#   Table 3 (pruning, PUP protocol): playroom_photometric_seed*/compare_prune_pup_protocol{,_r2,_r3}.json,
#     control_pup_protocol*.json and prune_fps_pup_protocol.json.
#   Table 4 and Fig. 2 (tight budgets): playroom_photometric_seed*/prune_hard_{hard,hard_r2,hard_puppose,
#     hard_puppose_r2,hard_mcmc,hard_mcmc_r2}.json.
#   Fig. 3 (speed-up): Table 3's FPS and estimator times, averaged over the six scores.
# Prints each table as markdown and writes all numbers (means and standard errors over runs) to --output.
# Success in Table 2: translation and heading error both below three one-pixel steps, from perturbed starts. NEES uses
# the raw covariance on successful trials; kappa follows calibrate-kappa: median NEES over all perturbed trials / median
# of chi-square(3). Success in Table 4: final translation error below 5 steps. Paired t-tests pair runs that share a
# seed and repeat.

import argparse
import json
import pathlib

import numpy as np
from scipy import stats

import colmap
from gaussian import dataset, gaussian, localization

SEEDS = (42, 43, 44)
LOSSES = ("photometric", "information", "step")
METHODS = ("opacity", "visual", "pose", "both", "pup", "pup_pose")
PERTURBATIONS = ("10", "30", "50")

parser = argparse.ArgumentParser(description="Pool run results into the report's tables.")
parser.add_argument("runs", type=pathlib.Path, help="folder holding the playroom_* run folders")
parser.add_argument("--output", type=pathlib.Path, default=None, help="JSON output (default: RUNS/report_tables.json)")
args = parser.parse_args()


def mean_se(values) -> list[float]:
    v = np.asarray(values, dtype=float)
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0]


def table(rows: list[list[str]], header: list[str]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def fmt(ms: list[float], spec: str = ".3g") -> str:
    return f"{ms[0]:{spec}} ± {ms[1]:{spec}}" if ms[1] else f"{ms[0]:{spec}}"


# ---- Table 2: training losses ----
def step_size(run: pathlib.Path) -> list[float]:
    config = json.loads((run / "config.json").read_text())
    data = pathlib.Path(config["data_folder"])
    g = gaussian.Gaussian.load(run / "gaussians.pt")
    train, _ = dataset.load_split(colmap.load(colmap.find(data)), data, config["test_every"], gaussian.DEVICE)
    return localization.pixel_steps(g, train).tolist()


def loss_run(run: pathlib.Path) -> dict[str, float]:
    metrics = json.loads((run / "metrics.json").read_text())
    trials = [t for t in json.loads((run / "localization_test.json").read_text()) if not t["from_reference"]]
    h = step_size(run)
    error = np.array([t["translation_error"] for t in trials])
    heading = np.array([t["heading_error"] for t in trials])
    success = (error < 3 * h[0]) & (heading < 3 * h[2])
    nees = []
    for t in trials:
        if t.get("covariance") is None:
            nees.append(np.nan)
            continue
        d = np.array(t["offset"])
        try:
            nees.append(float(d @ np.linalg.solve(np.array(t["covariance"]), d)))
        except np.linalg.LinAlgError:
            nees.append(np.nan)
    nees = np.array(nees)
    finite = np.isfinite(nees)
    ok = nees[success & finite]
    return {
        "psnr": metrics["test_psnr"],
        "gaussians": metrics["num_gaussians"],
        "train_seconds": metrics["training_seconds"],
        "error_median": float(np.median(error)),
        "error_p75": float(np.percentile(error, 75)),
        "success": float(success.mean()),
        "reported_sd_median": float(np.median([t["reported_sd"] for t in trials if t.get("reported_sd") is not None])),
        "seconds_mean": float(np.mean([t["seconds"] for t in trials])),
        "nees_median": float(np.median(ok)) if len(ok) else float("nan"),
        "nees_below_7.81": float((ok < 7.81).mean()) if len(ok) else float("nan"),
        "kappa": max(1.0, float(np.median(nees[finite])) / float(stats.chi2.median(3))),
        "spearman": float(stats.spearmanr([t["reported_sd"] for t in trials], error).statistic),
        "step": h[0],
    }


results: dict = {"losses": {}}
for loss in LOSSES:
    runs = [loss_run(args.runs / f"playroom_{loss}_seed{s}") for s in SEEDS]
    results["losses"][loss] = {k: mean_se([r[k] for r in runs]) for k in runs[0]}
uncertainty = args.runs / "playroom_uncertainty"
if uncertainty.exists():  # single seed
    results["losses"]["uncertainty"] = {k: [v, 0.0] for k, v in loss_run(uncertainty).items()}
keys = ["psnr", "gaussians", "train_seconds", "error_median", "error_p75", "success", "reported_sd_median",
        "seconds_mean", "nees_median", "nees_below_7.81", "kappa", "spearman"]
print("Table 2: training losses (errors in scene units)\n")
print(table([[loss] + [fmt(v[k]) for k in keys] for loss, v in results["losses"].items()], ["loss"] + keys))

# ---- Table 3: pruning under the PUP protocol ----
tags = ("pup_protocol", "pup_protocol_r2", "pup_protocol_r3")
rows: dict[str, list[dict]] = {}
fps: dict[str, list[float]] = {}
for s in SEEDS:
    run = args.runs / f"playroom_photometric_seed{s}"
    for tag in tags:
        for r in json.loads((run / f"compare_prune_{tag}.json").read_text()):
            rows.setdefault(f"{r['method']}_{r['kept']}", []).append(r)
        rows.setdefault("control_1.0", []).append(json.loads((run / f"control_{tag}.json").read_text()))
    for r in json.loads((run / "prune_fps_pup_protocol.json").read_text())["rows"]:
        fps.setdefault(r["map"], []).append(r["fps"])
fps_name = {"full_1.0": "full", "control_1.0": "full_finetuned_100"}
results["prune"] = {}
for key, rs in rows.items():
    method, kept = key.rsplit("_", 1)
    entry = {m: mean_se([r[m] for r in rs]) for m in ("test_psnr", "error_median", "error_p75", "seconds_mean")}
    name = fps_name.get(key, f"{method}_{round(float(kept) * 100)}")
    entry["fps"] = mean_se(fps[name]) if name in fps else None
    entry["runs"] = len(rs)
    results["prune"][key] = entry
print("\nTable 3: pruning, PUP protocol (3 seeds x 3 repeats; errors in scene units)\n")
print(table([[k, fmt(v["test_psnr"], ".4g"), fmt(v["error_median"]), fmt(v["error_p75"]), fmt(v["seconds_mean"]),
              fmt(v["fps"], ".4g") if v["fps"] else "-"] for k, v in results["prune"].items()],
            ["map", "PSNR", "error median", "error p75", "C (s)", "FPS"]))

# ---- Fig. 3: speed-up over the full map, averaged over the six scores ----
full = results["prune"]["full_1.0"]
results["speedup"] = {}
for kept in ("0.25", "0.1"):
    render = np.mean([results["prune"][f"{m}_{kept}"]["fps"][0] for m in METHODS]) / full["fps"][0]
    estimate = full["seconds_mean"][0] / np.mean([results["prune"][f"{m}_{kept}"]["seconds_mean"][0] for m in METHODS])
    results["speedup"][kept] = {"render": float(render), "estimate": float(estimate)}
print("\nFig. 3: speed-up over the full map\n")
print(table([[k, f"{v['render']:.2f}", f"{v['estimate']:.2f}"] for k, v in results["speedup"].items()],
            ["kept", "render (FPS)", "pose estimate (1/C)"]))

# ---- Table 4 and Fig. 2: tight budgets ----
hard: dict[str, dict[tuple, dict]] = {}
for group in (("hard", "hard_r2"), ("hard_puppose", "hard_puppose_r2"), ("hard_mcmc", "hard_mcmc_r2")):
    for s in SEEDS:
        for repeat, tag in enumerate(group):
            for r in json.loads((args.runs / f"playroom_photometric_seed{s}" / f"prune_hard_{tag}.json").read_text()):
                key = f"{r['method']}_{r['kept']}"
                if (s, repeat) in hard.get(key, {}):
                    continue  # the control appears in several files
                entry = {"psnr": r["test_psnr"]}
                for p in PERTURBATIONS:
                    e = np.array([x["error_px"] for x in r[p]])
                    entry[f"success5_{p}"] = float((e < 5).mean())
                    entry[f"success2_{p}"] = float((e < 2).mean())
                    entry[f"median_{p}"] = float(np.median(e))
                    entry[f"seconds_{p}"] = float(np.mean([x["seconds"] for x in r[p]]))
                hard.setdefault(key, {})[(s, repeat)] = entry
results["hard"] = {k: {m: mean_se([e[m] for e in v.values()]) for m in next(iter(v.values()))} | {"runs": len(v)}
                   for k, v in sorted(hard.items())}
print("\nTable 4: tight budgets (success = final error < 5 px, %)\n")
print(table([[k, f"{v['psnr'][0]:.1f}"] + [fmt([100 * x for x in v[f"success5_{p}"]], ".1f") for p in PERTURBATIONS]
             + [f"{v['median_10'][0]:.2f}"] for k, v in results["hard"].items()],
            ["map", "PSNR", "10 px", "30 px", "50 px", "median px (10)"]))

results["paired_tests"] = []
print("\nPaired t-tests, visual + pose minus other (success < 5 px, points)\n")
lines = []
for kept in ("0.05", "0.02", "0.01"):
    a = hard[f"both_{kept}"]
    for other in ("visual", "pup", "pup_pose", "mcmc", "control"):
        b = hard.get(f"{other}_{kept}") or (hard["control_1.0"] if other == "control" else None)
        if b is None:
            continue
        common = sorted(set(a) & set(b))
        for p in PERTURBATIONS:
            x = np.array([a[r][f"success5_{p}"] for r in common])
            y = np.array([b[r][f"success5_{p}"] for r in common])
            test = {"kept": kept, "other": other, "perturbation": p, "difference": float(100 * (x - y).mean()),
                    "wins": int((x > y).sum()), "runs": len(x), "p": float(stats.ttest_rel(x, y).pvalue)}
            results["paired_tests"].append(test)
            lines.append([kept, other, p, f"{test['difference']:+.1f}", f"{test['wins']}/{test['runs']}", f"{test['p']:.3f}"])
print(table(lines, ["kept", "vs", "start px", "difference", "wins", "p"]))

output = args.output or args.runs / "report_tables.json"
output.write_text(json.dumps(results, indent=1))
print(f"\nWrote {output}")
