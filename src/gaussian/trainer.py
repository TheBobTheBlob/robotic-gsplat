import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from gsplat import DefaultStrategy
from gsplat.strategy.ops import reset_opa
from torch.nn import functional

from gaussian import dataset, gaussian, losses, renderer

logger = logging.getLogger(__name__)


# Densification settings (unchanged); ``Trainer(strategy=...)`` overrides individual entries.
DEFAULT_STRATEGY: dict[str, Any] = {
    "prune_opa": 0.005,
    "grow_grad2d": 0.0002,
    "grow_scale3d": 0.01,
    "grow_scale2d": 0.05,
    "prune_scale3d": 0.1,
    "prune_scale2d": 0.15,
    "refine_start_iter": 100,
    "refine_every": 100,
    "reset_every": 3000,
    "absgrad": False,
    "verbose": True,
    "refine_stop_iter": 100_000,
}


@dataclass
class TrainerStep:
    image: str
    iteration: int
    loss: float
    psnr: float
    alpha: float
    num_gaussians: int
    photometric_loss: float = math.nan
    diagnostics: dict[str, float] = field(default_factory=dict)


def compute_scene_scale(views: list[dataset.View]) -> float:
    centers = dataset.camera_centers(views)
    return 1.1 * torch.linalg.norm(centers - centers.mean(dim=0), dim=1).max().item()


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = functional.mse_loss(prediction.clamp(0.0, 1.0), target)
    return -10.0 * torch.log10(mse.clamp_min(1e-10)).item()


class Trainer:
    """Photometric 3DGS trainer with optional auxiliary loss terms.

    Loss terms may return a tensor (added to the loss, as before) or a ``losses.LossOutput``. Terms
    flagged ``balanced`` are differentiated separately. If ``aux_grad_ratio`` is set, their gradient
    for each parameter group is scaled by ``min(1, aux_grad_ratio * ||g_photo|| / ||g_aux||)`` before
    it is added, so the auxiliary term cannot dominate the photometric one. With
    ``aux_grad_mode="element"`` the bound is applied per element instead, which keeps the sign of
    the photometric gradient under Adam. Non finite auxiliary gradients are skipped and counted.
    """

    def __init__(
        self,
        gaussians: gaussian.Gaussian,
        views: list[dataset.View],
        loss_terms: list[losses.LossTerm] | None = None,
        aux_grad_ratio: float | None = None,
        aux_grad_mode: str = "group",
        strategy: dict[str, Any] | None = None,
    ) -> None:
        if aux_grad_mode not in ("group", "element"):
            raise ValueError(f"aux_grad_mode must be 'group' or 'element', got {aux_grad_mode!r}")
        self.gaussians = gaussians
        self.params = gaussians.params
        self.scene_scale = compute_scene_scale(views)
        self.loss_terms = loss_terms or []
        self.aux_grad_ratio = aux_grad_ratio
        self.aux_grad_mode = aux_grad_mode

        lrs = {"means": 1.6e-4 * self.scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "colors": 2.5e-3}
        self.optimizers: dict[str, torch.optim.Optimizer] = {
            name: torch.optim.Adam([p], lr=lrs[name], eps=1e-15) for name, p in self.params.items()
        }

        self.strategy = DefaultStrategy(**{**DEFAULT_STRATEGY, **(strategy or {})})

        self.strategy.check_sanity(self.params, self.optimizers)
        self.strategy_state: dict[str, Any] = self.strategy.initialize_state(scene_scale=self.scene_scale)

        self.iteration = 0
        self.nonfinite_aux_gradients = 0

    def _apply_balanced(self, aux: torch.Tensor, diagnostics: dict[str, float]) -> None:
        names = list(self.params.keys())
        params = [self.params[name] for name in names]
        grads = torch.autograd.grad(aux, params, allow_unused=True)
        for name, param, grad in zip(names, params, grads):
            if grad is None:
                continue
            if not bool(torch.isfinite(grad).all()):
                self.nonfinite_aux_gradients += 1
                diagnostics[f"aux_nonfinite/{name}"] = 1.0
                logger.warning(
                    "non-finite auxiliary gradient for %s at iteration %d; not applied", name, self.iteration
                )
                continue
            photo = param.grad if param.grad is not None else torch.zeros_like(grad)
            photo_norm = photo.norm()
            aux_norm = grad.norm()
            scale = 1.0
            if self.aux_grad_ratio is not None and self.aux_grad_mode == "element":
                bound = self.aux_grad_ratio * photo.abs()
                clipped = torch.maximum(torch.minimum(grad, bound), -bound)
                scale = float(clipped.norm() / aux_norm) if float(aux_norm) > 0 else 1.0
                grad = clipped
            elif self.aux_grad_ratio is not None and float(aux_norm) > 0:
                scale = min(1.0, float(self.aux_grad_ratio * photo_norm / aux_norm))
            diagnostics[f"aux_ratio/{name}"] = float(aux_norm / photo_norm.clamp_min(1e-30))
            diagnostics[f"aux_scale/{name}"] = scale
            step = grad if self.aux_grad_mode == "element" and self.aux_grad_ratio is not None else scale * grad
            if param.grad is None:
                param.grad = step
            else:
                param.grad.add_(step)

    def step(self, view: dataset.View) -> TrainerStep:
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)

        renders, alphas, info = renderer.render_view(self.gaussians, view)
        prediction = renders[0]
        target = view.target()

        photometric = functional.l1_loss(prediction, target)
        loss = photometric
        balanced: list[torch.Tensor] = []
        diagnostics: dict[str, float] = {}

        for loss_term in self.loss_terms:
            output = loss_term(self.gaussians, view, self.iteration)
            if isinstance(output, losses.LossOutput):
                diagnostics.update(output.diagnostics)
                if output.balanced:
                    if output.value.requires_grad:
                        balanced.append(output.value)
                    continue
                output = output.value
            loss = loss + output

        self.strategy.step_pre_backward(
            params=self.params,
            optimizers=self.optimizers,
            state=self.strategy_state,
            step=self.iteration,
            info=info,
        )
        loss.backward()

        total = float(loss.detach())
        if balanced:
            aux = torch.stack([value.reshape(()) for value in balanced]).sum()
            total += float(aux.detach())
            self._apply_balanced(aux, diagnostics)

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

        # gsplat 1.5.3 never resets opacities: its test `step % reset_every == 0 & step > 0` is always False
        # because `&` binds tighter than `==`. Do the reset here. It only clamps, so it is harmless if a
        # later gsplat release fixes the issue
        if 0 < self.iteration < self.strategy.refine_stop_iter and self.iteration % self.strategy.reset_every == 0:
            reset_opa(
                params=self.params,
                optimizers=self.optimizers,
                state=self.strategy_state,
                value=self.strategy.prune_opa * 2.0,
            )

        self.iteration += 1

        with torch.no_grad():
            mse = functional.mse_loss(prediction, target)
            psnr = -10.0 * torch.log10(mse.clamp_min(1e-10))

        return TrainerStep(
            image=view.name,
            iteration=self.iteration,
            loss=total,
            psnr=psnr.item(),
            alpha=alphas.mean().item(),
            num_gaussians=len(self.gaussians),
            photometric_loss=float(photometric.detach()),
            diagnostics=diagnostics,
        )

    @torch.no_grad()
    def evaluate(self, views: list[dataset.View]) -> float:
        psnrs = []
        for view in views:
            renders, _, _ = renderer.render_view(self.gaussians, view)
            psnrs.append(psnr(renders[0], view.target()))
        return float(np.mean(psnrs))
