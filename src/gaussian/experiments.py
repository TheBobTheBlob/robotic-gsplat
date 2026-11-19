"""Definitions of the experimental configurations A-E (shared by the synthetic and real-data scripts).

A      photometric only (original trainer)
B      existing uncertainty loss 0.1 * log(tr Sigma_tt) from main, active from iteration 1
Binfo  ablation of B: gradient only through the Jacobian J (sigma^2 detached)
Bsig   ablation of B: gradient only through sigma^2 (J detached)
C0     selected objective at B's weight (0.1) and schedule (start 1), no gradient balancing
C      selected objective, start 1, weight 1, gradient-norm balancing (ratio 0.5)
D      C + photometric warm-up (30 %) and linear ramp (20 %)
E      D + anisotropy regularizer (PhysGaussian form)
F      bias-aware replacement: expected one-step localization error, D's schedule and balancing
"""

from dataclasses import dataclass, replace

import torch

from gaussian import localization, losses

CONFIG_NAMES = ("A", "B", "Binfo", "Bsig", "C0", "C", "D", "E", "F")


@dataclass
class ExperimentSettings:
    iterations: int
    steps: tuple[float, float, float]
    kappa: float = 1.0
    grad_ratio: float = 0.5
    grad_mode: str = "group"
    objective: str = "bayes_a"
    warmup_fraction: float = 0.3
    ramp_fraction: float = 0.2
    aniso_weight: float = 0.1
    aniso_ratio: float = 10.0
    downscale: int = 1
    step_scale: tuple[float, float, float] | None = None  # perturbation std for F (default: steps)


def _legacy_ablation(part: str, steps: torch.Tensor) -> losses.LossTerm:
    def term(gaussians, view, iteration):  # type: ignore[no-untyped-def]
        if iteration < 1:
            return gaussians.means.new_zeros(())
        r, j = localization.pose_information(gaussians, view, steps)
        r, j = (r.detach(), j) if part == "info" else (r, j.detach())
        u = localization.covariance(r, j)[:2, :2].trace()
        return gaussians.means.new_zeros(()) if not torch.isfinite(u) else 0.1 * torch.log(u)

    return term


def build_loss_terms(name: str, s: ExperimentSettings, device: torch.device) -> tuple[list, float | None]:
    """Return (loss_terms, aux_grad_ratio) for configuration ``name``."""
    if name not in CONFIG_NAMES:
        raise ValueError(f"Unknown configuration {name!r}; expected one of {CONFIG_NAMES}")
    steps = torch.tensor(s.steps, device=device)
    if name == "A":
        return [], None
    if name == "B":
        return [losses.uncertainty_loss(0.1, 1, steps, s.downscale)], None
    if name == "Binfo":
        return [_legacy_ablation("info", steps)], None
    if name == "Bsig":
        return [_legacy_ablation("sig", steps)], None

    base = losses.UncertaintyConfig(
        steps=s.steps,
        reference_scale=s.steps,
        variance_inflation=s.kappa,
        objective=s.objective,
        downscale=s.downscale,
    )
    if name == "C0":
        return [losses.pose_information_loss(replace(base, weight=0.1, start=1, ramp=0))], None
    if name == "C":
        return [losses.pose_information_loss(replace(base, weight=1.0, start=1, ramp=0))], s.grad_ratio
    warm, ramp = int(s.warmup_fraction * s.iterations), int(s.ramp_fraction * s.iterations)
    if name == "F":
        step_cfg = losses.StepLossConfig(
            weight=1.0,
            start=warm,
            ramp=ramp,
            steps=s.steps,
            reference_scale=s.step_scale or s.steps,
            downscale=s.downscale,
        )
        return [losses.LocalizationStepLoss(step_cfg)], s.grad_ratio
    terms: list = [losses.pose_information_loss(replace(base, weight=1.0, start=warm, ramp=ramp))]
    if name == "E":
        terms.append(losses.anisotropy_loss(s.aniso_weight, s.aniso_ratio))
    return terms, s.grad_ratio
