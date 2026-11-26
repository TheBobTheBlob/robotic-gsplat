# Train pipeline.py once per (loss, seed) and tabulate the results. Each run writes its own
# folder (runs/{dataset}_{loss}_seed{seed}); existing runs are skipped unless --force.
#   uv run python scripts/run_study.py --losses photometric information step --seeds 42 43 44

import argparse
import os
import pathlib
import subprocess
import sys

from gaussian import evaluation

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

    folders = [RUNS / f"{DATASET}_{loss}_seed{seed}" for loss in args.losses for seed in args.seeds]
    columns = {
        "loss": "",
        "seed": "",
        "test_psnr": ".2f",
        "num_gaussians": "",
        "training_seconds": ".1f",
        "error_median": ".5f",
        "error_p75": ".5f",
        "error_rms": ".5f",
        "reported_sd_median": ".5f",
        "error_over_reported_median": ".1f",
        "seconds_mean": ".3f",
        "status": "",
    }
    print(evaluation.format_table(evaluation.collect_runs(folders), columns))


if __name__ == "__main__":
    main()
