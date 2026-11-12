from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from gsplat import DefaultStrategy
from torch.nn import functional

from gaussian import dataset, gaussian, losses, renderer


@dataclass
class TrainerStep:
    image: str
    iteration: int
    loss: float
    psnr: float
    alpha: float
    num_gaussians: int


def compute_scene_scale(views: list[dataset.View]) -> float:
    rotations = torch.stack([view.viewmat[:3, :3] for view in views])
    translations = torch.stack([view.viewmat[:3, 3] for view in views])
    centers = -(rotations.transpose(1, 2) @ translations.unsqueeze(-1)).squeeze(-1)

    return 1.1 * torch.linalg.norm(centers - centers.mean(dim=0), dim=1).max().item()


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = functional.mse_loss(prediction.clamp(0.0, 1.0), target)
    return -10.0 * torch.log10(mse.clamp_min(1e-10)).item()


class Trainer:
    def __init__(
        self, gaussians: gaussian.Gaussian, views: list[dataset.View], loss_terms: list[losses.LossTerm] | None = None
    ) -> None:
        self.gaussians = gaussians
        self.params = gaussians.params
        self.scene_scale = compute_scene_scale(views)
        self.loss_terms = loss_terms or []

        lrs = {"means": 1.6e-4 * self.scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
        self.optimizers: dict[str, torch.optim.Optimizer] = {
            name: torch.optim.Adam([p], lr=lrs[name], eps=1e-15) for name, p in self.params.items()
        }

        self.strategy = DefaultStrategy(
            prune_opa=0.005,
            grow_grad2d=0.0002,
            grow_scale3d=0.01,
            grow_scale2d=0.05,
            prune_scale3d=0.1,
            prune_scale2d=0.15,
            refine_start_iter=100,
            refine_every=100,
            reset_every=3000,
            absgrad=False,
            verbose=True,
            refine_stop_iter=100_000,
        )

        self.strategy.check_sanity(self.params, self.optimizers)
        self.strategy_state: dict[str, Any] = self.strategy.initialize_state(scene_scale=self.scene_scale)

        self.iteration = 0

    def step(self, view: dataset.View) -> TrainerStep:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        renders, alphas, info = renderer.render_view(self.gaussians, view)
        prediction = renders[0]
        target = view.target()

        loss = functional.l1_loss(prediction, target)

        for loss_term in self.loss_terms:
            loss += loss_term(self.gaussians, view, self.iteration)

        self.strategy.step_pre_backward(
            params=self.params,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=self.iteration,
            info=info,
        )
        loss.backward()

        for optimizer in self.optimizers.values():
            optimizer.step()

        self.strategy.step_post_backward(
            params=self.params,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=self.iteration,
            info=info,
            packed=False,
        )

        self.iteration += 1

        with torch.no_grad():
            mse = functional.mse_loss(prediction, target)
            psnr = -10.0 * torch.log10(mse.clamp_min(1e-10))

        return TrainerStep(
            image=view.name,
            iteration=self.iteration,
            loss=loss.item(),
            psnr=psnr.item(),
            alpha=alphas.mean().item(),
            num_gaussians=len(self.gaussians),
        )

    @torch.no_grad()
    def evaluate(self, views: list[dataset.View]) -> float:
        psnrs = []
        for view in views:
            renders, _, _ = renderer.render_view(self.gaussians, view)
            psnrs.append(psnr(renders[0], view.target()))
        return float(np.mean(psnrs))
