# Train pipeline.py once per (loss, seed) and tabulate the results. Each run writes its own
# folder (runs/{dataset}_{loss}_seed{seed}); existing runs are skipped unless --force.
#   uv run python scripts/run_study.py --losses photometric information step --seeds 42 43 44

import argparse
import json
import os
import pathlib
import subprocess
import sys

# Must match DATASET in pipeline.py.
DATASET = "playroom"
LOSES = ("photometric", "uncertainty", "information", "step")
RUNS = pathlib.Path("runs")


def run_pipeline(loss: str, seed: int, iterations: int | None, regenerate: bool) -> None:
    env = {
        **os.environ,
        "LOSS": loss,
        "SEED": str(seed),
        "REGENERATE_COLMAP": "1" if regenerate else "0",
    }
    if iterations is not None:
        env["ITERATIONS"] = str(iterations)
    subprocess.run([sys.executable, "scripts/pipeline.py"], env=env, check=True)


def load_run(folder: pathlib.Path) -> dict:
    metrics = json.loads((folder / "metrics.json").read_text())
    loc_file = folder / "localization_test_summary.json"
    loc = json.loads(loc_file.read_text())["from_perturbed_pose"] if loc_file.exists() else {}
    return {"metrics": metrics, "loc": loc}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pipeline.py for several losses and seeds, then tabulate")
    parser.add_argument("--losses", nargs="+", choices=LOSES, default=list(LOSES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--iterations", type=int, default=None, help="override pipeline.py's ITERATIONS")
    parser.add_argument("--force", action="store_true", help="rerun runs that already have metrics.json")
    args = parser.parse_args()

    regenerate = not (pathlib.Path("datasets") / "local" / DATASET).is_dir()
    for loss in args.losses:
        for seed in args.seeds:
            folder = RUNS / f"{DATASET}_{loss}_seed{seed}"
            if not args.force and (folder / "metrics.json").exists():
                print(f"=== {loss} seed {seed}: already done ({folder}), skipping ===", flush=True)
                continue
            print(f"=== {loss} seed {seed} ===", flush=True)
            run_pipeline(loss, seed, args.iterations, regenerate)
            regenerate = False

    header = ["loss", "seed", "test PSNR", "Gaussians", "train s", "loc err rms", "loc sd med", "err/sd", "status"]
    rows: list[str] = []
    for loss in args.losses:
        for seed in args.seeds:
            folder = RUNS / f"{DATASET}_{loss}_seed{seed}"
            if not (folder / "metrics.json").exists():
                continue
            run = load_run(folder)
            metrics, loc = run["metrics"], run["loc"]
            status = ", ".join(f"{k}:{v}" for k, v in sorted(loc.get("status", {}).items())) or "n/a"
            rows.append(
                "| "
                + " | ".join(
                    (
                        loss,
                        str(seed),
                        f"{metrics['test_psnr']:.2f}" if metrics["test_psnr"] is not None else "n/a",
                        str(metrics["num_gaussians"]),
                        f"{metrics['training_seconds']:.0f}",
                        f"{loc.get('error_rms', float('nan')):.5f}" if loc else "n/a",
                        f"{loc.get('reported_sd_median', float('nan')):.5f}" if loc else "n/a",
                        f"{loc.get('error_over_reported_median', float('nan')):.2f}" if loc else "n/a",
                        status,
                    )
                )
                + " |"
            )
    print("\n| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
