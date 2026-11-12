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
RUN_FOLDER = pathlib.Path("runs") / DATASET

COLMAP_MODE: Literal["exhaustive", "sequential"] = "exhaustive"
REGENERATE_COLMAP = False

ITERATIONS = 1_000
TEST_EVERY = 8
SEED = 42

RENDER_SPLIT = "test"
LOCALIZE_SPLIT = "test"


# 1. COLMAP
if REGENERATE_COLMAP:
    colmap.extract(SOURCE_FOLDER, COLMAP_EXPORT_FOLDER, COLMAP_MODE)
reconstruction = colmap.load(colmap.find(COLMAP_EXPORT_FOLDER))


# 2. Initialize Gaussians and views
gaussians = gaussian.Gaussian.from_reconstruction(reconstruction).to(gaussian.DEVICE)
train_views, test_views = dataset.load_split(reconstruction, COLMAP_EXPORT_FOLDER, TEST_EVERY, gaussian.DEVICE)


# 3. Training
scale = trainer.compute_scene_scale(train_views) 
steps = torch.tensor([1e-3 * scale, 1e-3 * scale, 1e-3], device=gaussian.DEVICE)

uncertain_loss = losses.uncertainty_loss(0.1, 1, steps)
model_trainer = trainer.Trainer(gaussians=gaussians, views=train_views, loss_terms=[uncertain_loss])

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
# (RUN_FOLDER / "history.json").write_text(json.dumps([dataclasses.asdict(item) for item in history]))
# (RUN_FOLDER / "metrics.json").write_text(json.dumps(metrics, indent=2))

# print(f"Training completed in {training_seconds:.2f}s")
# print(f"Train PSNR: {metrics['train_psnr']:.2f}")
# print(f"Test PSNR: {metrics['test_psnr']}")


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

scale = trainer.compute_scene_scale(train_views)
steps = torch.tensor([1e-3 * scale, 1e-3 * scale, 1e-3], device=gaussian.DEVICE)
start = torch.zeros(3, device=gaussian.DEVICE)

# Untimed warm-up (CUDA initialization)
# localization.estimate_pose(gaussians, views[0], start, steps)

# results = []

for view in views:
    estimate = localization.estimate_pose(gaussians, view, start, steps)

    # results.append(
    #     {
    #         "view": view.name,
    #         "offset": estimate.offset.tolist(),
    #         "viewmat": localization.offset_viewmat(view.viewmat, estimate.offset).tolist(),
    #         "covariance": estimate.covariance.tolist(),
    #         "iterations": estimate.iterations,
    #         "seconds": estimate.seconds,
    #         "converged": estimate.converged,
    #     }
    # )

# (RUN_FOLDER / f"localization_{LOCALIZE_SPLIT}.json").write_text(json.dumps(results))

# print(f"Localized {len(results)} views")
