# Aggregate JSON results of run_experiments.py into Markdown tables (mean and standard deviation
# over seeds per configuration; unmeasured values are "n/a", nothing is imputed).
#   python scripts/summarize_experiments.py runs/study_playroom > runs/study_playroom/summary.md

import json
import math
import pathlib
import statistics
import sys
from collections import defaultdict
from typing import Any

COLUMNS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "Reconstruction": [
        ("test PSNR", ("test", "psnr")),
        ("test SSIM", ("test", "ssim")),
        ("test LPIPS", ("test_lpips",)),
        ("novel PSNR", ("novel", "psnr")),
        ("Gaussians", ("geometry", "num_gaussians")),
        ("aniso p99", ("geometry", "aniso_p99")),
        ("opaque spikes", ("geometry", "frac_opaque_spikes")),
    ],
    "Localization": [
        ("success", ("localization", "success_rate")),
        ("t-RMSE", ("localization", "translation_rmse_success")),
        ("r-RMSE deg", ("localization", "rotation_rmse_deg_success")),
        ("success wide", ("localization_wide", "success_rate")),
        ("iterations", ("localization", "mean_iterations")),
    ],
    "Uncertainty": [
        ("mean NEES", ("localization", "mean_nees_success")),
        ("median NEES", ("localization", "median_nees_success")),
        ("NEES<7.81", ("localization", "frac_nees_within_95")),
        ("Spearman", ("localization", "spearman_pred_vs_actual")),
    ],
    "Cost": [
        ("train s", ("train_seconds",)),
        ("loc s", ("localization", "mean_seconds")),
        ("FPS", ("render_fps",)),
        ("GPU MB", ("peak_gpu_megabytes",)),
        ("model MB", ("geometry", "model_megabytes")),
    ],
}


def get(result: dict[str, Any], path: tuple[str, ...]) -> float | None:
    value = result
    for key in path:
        if not isinstance(value, dict) or key not in value or value[key] is None:
            return None
        value = value[key]
    return float(value) if isinstance(value, (int, float)) else None


def fmt(values: list[float | None]) -> str:
    measured = [v for v in values if v is not None and math.isfinite(v)]
    if not measured:
        return "n/a"
    mean = statistics.fmean(measured)
    digits = 4 if abs(mean) < 1 else 2
    if len(measured) == 1:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {statistics.stdev(measured):.{digits}f}"


def main() -> None:
    folder = pathlib.Path(sys.argv[1])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for file in sorted(folder.glob("*.json")):
        if file.name.endswith("_trials.json"):
            continue
        result = json.loads(file.read_text())
        if "config" not in result:  # e.g. diagnostic files without the standard layout
            continue
        grouped[result["config"]].append(result)
    for title, columns in COLUMNS.items():
        print(f"\n### {title}\n")
        print("| Config | " + " | ".join(c[0] for c in columns) + " |")
        print("|---|" + "---|" * len(columns))
        for name in sorted(grouped):
            cells = [fmt([get(r, path) for r in grouped[name]]) for _, path in columns]
            print(f"| {name} (n={len(grouped[name])}) | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
