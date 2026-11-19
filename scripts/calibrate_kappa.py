"""Calibrate the variance-inflation factor kappa of the Laplace pose covariance.

Photometric residuals are spatially correlated (model error, blur, exposure), so the Laplace
covariance sigma^2 (J^T J)^-1, which assumes independent residuals, is over-confident. If it is too
small by a factor kappa, the normalized estimation error squared (NEES) of successful localizations
has mean kappa * d (d = 3). This script localizes training views of a trained run from random
perturbations and reports kappa = max(1, mean NEES / 3), together with the NEES distribution.

Use a photometric (configuration A) run, training views only, and report evaluation on test views.

  uv run python scripts/calibrate_kappa.py runs/playroom --trials 10
"""

import argparse
import json
import math
import pathlib

import numpy as np
import torch

import colmap
from gaussian import dataset, evaluation, gaussian, trainer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_folder", type=pathlib.Path)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-views", type=int, default=20)
    parser.add_argument("--fd-step", type=float, default=1e-3)
    parser.add_argument("--perturbation", type=float, default=5.0, help="initial error std in FD-step units")
    args = parser.parse_args()

    config = json.loads((args.run_folder / "config.json").read_text())
    data_folder = pathlib.Path(config["data_folder"])
    reconstruction = colmap.load(colmap.find(data_folder))
    train_views, _ = dataset.load_split(reconstruction, data_folder, config["test_every"], gaussian.DEVICE)
    gaussians = gaussian.Gaussian.load(args.run_folder / "gaussians.pt").to(gaussian.DEVICE)

    scale = trainer.compute_scene_scale(train_views)
    steps = torch.tensor([args.fd_step * scale, args.fd_step * scale, args.fd_step], device=gaussian.DEVICE)
    views = train_views[:: max(1, len(train_views) // args.max_views)]
    trials = evaluation.monte_carlo_localization(
        gaussians,
        views,
        steps,
        tuple(args.perturbation * float(s) for s in steps.cpu()),
        args.trials,
        0,
        3 * float(steps[0]),
        math.degrees(3 * float(steps[2])),
    )
    kappa = evaluation.calibrate_variance_inflation(trials)
    nees = np.array([t.nees for t in trials if t.success and math.isfinite(t.nees)])
    report = {
        "kappa": kappa,
        "num_trials": len(trials),
        "num_successful": int(nees.size),
        "nees_mean": float(nees.mean()) if nees.size else None,
        "nees_median": float(np.median(nees)) if nees.size else None,
        "nees_quantiles_10_50_90": np.quantile(nees, [0.1, 0.5, 0.9]).tolist() if nees.size else None,
        "note": "chi-square(3): mean 3, median 2.37; kappa rescales the covariance so that mean NEES = 3",
    }
    (args.run_folder / "kappa.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
