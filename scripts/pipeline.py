import dataclasses
import json
import os
import pathlib
import random
import time
from typing import Literal

import torch

import colmap
from gaussian import dataset, gaussian, localization, losses, renderer, trainer

# Configuration
DATASET_FOLDER = pathlib.Path("datasets")
DATASET = "playroom"

SOURCE_FOLDER = DATASET_FOLDER / "db" / DATASET
COLMAP_EXPORT_FOLDER = DATASET_FOLDER / "local" / DATASET

COLMAP_MODE: Literal["exhaustive", "sequential"] = "exhaustive"
REGENERATE_COLMAP = os.getenv("REGENERATE_COLMAP", "1") == "1"

# Run_study.py sets these per run; the defaults here are a single baseline run.
ITERATIONS = int(os.getenv("ITERATIONS", "1000"))
TEST_EVERY = 8
SEED = int(os.getenv("SEED", "42"))

# "photometric" is the baseline. Train it with this same script so that the data folder, iteration count
# and seed match the run it is compared against.
LOSS = os.getenv("LOSS", "photometric")
if LOSS not in ("photometric", "uncertainty", "information", "step"):
    raise ValueError(f"Unknown loss {LOSS!r}")
LOSS_WEIGHT = 0.1
LOSS_START = ITERATIONS // 2  # photometric warm-up before the uncertainty term switches on

RAMP = ITERATIONS // 5  # iterations over which the weight rises linearly to NEW_LOSS_WEIGHT
NEW_LOSS_WEIGHT = 1.0  # effective strength is bounded by AUX_GRAD_RATIO
AUX_GRAD_RATIO = 0.5  # auxiliary gradient norm <= 0.5 x photometric gradient norm, per parameter group
VARIANCE_INFLATION = 1.0  # kappa for "information"; calibrate with `uv run calibrate-kappa`
STEP_PERTURBATION = 5.0  # "step": initial pose error std in units of the finite difference step
UNCERTAINTY_DOWNSCALE = 2  # evaluate the term at half resolution
ANISOTROPY_WEIGHT = 0.0  # > 0 adds the scale ratio penalty (config E)

# Each loss and seed gets its own folder, so one run never overwrites another's map.
RUN_FOLDER = pathlib.Path("runs") / f"{DATASET}_{LOSS}_seed{SEED}"

# Set True for a vehicle on flat ground whose camera is pitched or rolled: the planar pose is then defined
# in the plane the cameras move in. Leave False for a level camera, and for handheld data like playroom.
GROUND_PLANE_FROM_TRAJECTORY = False

RENDER_SPLIT: Literal["test", "train", "all"] = "test"
LOCALIZE_SPLIT: Literal["test", "train", "all"] = "test"
LOCALIZE_STARTS = 3  # perturbed starts per view, besides the reference pose
PERTURB_PIXELS = 10.0

torch.manual_seed(SEED)  # densification samples new Gaussians at random
RUN_FOLDER.mkdir(parents=True, exist_ok=True)


# 1. COLMAP
if REGENERATE_COLMAP:
    image_folder = SOURCE_FOLDER / "images" if (SOURCE_FOLDER / "images").is_dir() else SOURCE_FOLDER
    colmap.extract(image_folder, COLMAP_EXPORT_FOLDER, COLMAP_MODE)
reconstruction = colmap.load(colmap.find(COLMAP_EXPORT_FOLDER))

config = {
    "data_folder": str(COLMAP_EXPORT_FOLDER),
    "output_folder": str(RUN_FOLDER),
    "iterations": ITERATIONS,
    "test_every": TEST_EVERY,
    "seed": SEED,
    "loss": LOSS,
    "loss_weight": LOSS_WEIGHT,
    "loss_start": LOSS_START,
    "ramp": RAMP,
    "new_loss_weight": NEW_LOSS_WEIGHT,
    "aux_grad_ratio": AUX_GRAD_RATIO,
    "variance_inflation": VARIANCE_INFLATION,
    "step_perturbation": STEP_PERTURBATION,
    "uncertainty_downscale": UNCERTAINTY_DOWNSCALE,
    "anisotropy_weight": ANISOTROPY_WEIGHT,
}
(RUN_FOLDER / "config.json").write_text(json.dumps(config))

# 2. Initialize Gaussians and views
gaussians = gaussian.Gaussian.from_reconstruction(reconstruction).to(gaussian.DEVICE)
train_views, test_views = dataset.load_split(reconstruction, COLMAP_EXPORT_FOLDER, TEST_EVERY, gaussian.DEVICE)
if GROUND_PLANE_FROM_TRAJECTORY:
    dataset.set_ground_plane(train_views + test_views, dataset.estimate_ground_normal(train_views))

# 3. Training
steps = localization.pixel_steps(gaussians, train_views)

sx, sy, sz = (float(x) for x in steps)
step_tuple = (sx, sy, sz)

loss_terms: list[losses.LossTerm] = []
aux_grad_ratio: float | None = None
if LOSS == "uncertainty":
    loss_terms.append(losses.uncertainty_loss(weight=LOSS_WEIGHT, start=LOSS_START, steps=steps))
elif LOSS == "information":
    loss_terms.append(
        losses.pose_information_loss(
            losses.UncertaintyConfig(
                weight=NEW_LOSS_WEIGHT,
                start=LOSS_START,
                ramp=RAMP,
                steps=step_tuple,
                reference_scale=step_tuple,
                variance_inflation=VARIANCE_INFLATION,
                downscale=UNCERTAINTY_DOWNSCALE,
            )
        )
    )
    aux_grad_ratio = AUX_GRAD_RATIO
elif LOSS == "step":
    loss_terms.append(
        losses.LocalizationStepLoss(
            losses.StepLossConfig(
                weight=NEW_LOSS_WEIGHT,
                start=LOSS_START,
                ramp=RAMP,
                steps=step_tuple,
                reference_scale=(STEP_PERTURBATION * sx, STEP_PERTURBATION * sy, STEP_PERTURBATION * sz),
                downscale=UNCERTAINTY_DOWNSCALE,
                seed=SEED,
            )
        )
    )
    aux_grad_ratio = AUX_GRAD_RATIO
if ANISOTROPY_WEIGHT > 0:
    loss_terms.append(losses.anisotropy_loss(ANISOTROPY_WEIGHT))

model_trainer = trainer.Trainer(
    gaussians=gaussians, views=train_views, loss_terms=loss_terms, aux_grad_ratio=aux_grad_ratio
)

rng = random.Random(SEED)
view_order = list(range(len(train_views)))
history: list[trainer.TrainerStep] = []

start_time = time.perf_counter()

for step in range(ITERATIONS):
    if step % len(view_order) == 0:
        rng.shuffle(view_order)

    history.append(model_trainer.step(train_views[view_order[step % len(view_order)]]))

training_seconds = time.perf_counter() - start_time

metrics = {
    "train_psnr": model_trainer.evaluate(train_views),
    "test_psnr": model_trainer.evaluate(test_views) if test_views else None,
    "num_gaussians": len(gaussians),
    "training_seconds": training_seconds,
}


gaussians.save(RUN_FOLDER / "gaussians.pt")
(RUN_FOLDER / "history.json").write_text(json.dumps([dataclasses.asdict(item) for item in history]))
(RUN_FOLDER / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Training completed in {training_seconds:.2f}s")
print(f"Train PSNR: {metrics['train_psnr']:.2f}")
print(f"Test PSNR: {metrics['test_psnr']}")


# 4. Rendering
views = {
    "train": train_views,
    "test": test_views,
    "all": train_views + test_views,
}[RENDER_SPLIT]

RENDER_FOLDER = RUN_FOLDER / "renders" / RENDER_SPLIT
RENDER_FOLDER.mkdir(parents=True, exist_ok=True)

with torch.no_grad():
    for view in views:
        renders, _alphas, _info = renderer.render_view(gaussians, view)
        renderer.tensor_to_image(renders[0]).save(RENDER_FOLDER / f"{pathlib.Path(view.name).stem}.png")


# 5. Localization
views = {"train": train_views, "test": test_views, "all": train_views + test_views}[LOCALIZE_SPLIT]

localization.estimate_pose(gaussians, views[0], torch.zeros(3, device=gaussian.DEVICE), steps)

results = localization.localize_views(
    gaussians, views, steps, LOCALIZE_STARTS, PERTURB_PIXELS, SEED, variance_inflation=VARIANCE_INFLATION
)
summary = localization.summarize(results)

summary_dict = {name: stats for name, stats in dataclasses.asdict(summary).items() if stats is not None}
(RUN_FOLDER / f"localization_{LOCALIZE_SPLIT}.json").write_text(json.dumps([dataclasses.asdict(row) for row in results]))
(RUN_FOLDER / f"localization_{LOCALIZE_SPLIT}_summary.json").write_text(json.dumps(summary_dict, indent=2))

print(f"Localized {len(views)} views, {len(results)} runs")
print(localization.format_summary(summary))
