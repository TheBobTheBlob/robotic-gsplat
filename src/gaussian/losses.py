import logging
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from gaussian import dataset, gaussian, localization

logger = logging.getLogger(__name__)


@dataclass
class LossOutput:
    value: torch.Tensor
    diagnostics: dict[str, float] = field(default_factory=dict)
    balanced: bool = False


type LossTerm = Callable[[gaussian.Gaussian, dataset.View, int], "torch.Tensor | LossOutput"]

OBJECTIVES = ("bayes_a", "a_optimal", "d_optimal", "log_information", "bounded_logdet")


def uncertainty_loss(weight: float, start: int, steps: torch.Tensor, downscale: int = 1) -> LossTerm:
    def term(gaussians: gaussian.Gaussian, view: dataset.View, iteration: int) -> torch.Tensor:
        if iteration < start:
            return gaussians.means.new_zeros(())

        uncertainty = localization.pose_uncertainty(gaussians, view, steps, downscale)
        if not torch.isfinite(uncertainty) or uncertainty <= 0:
            warnings.warn(f"uncertainty loss skipped at iteration {iteration}: covariance is not finite", stacklevel=2)
            return gaussians.means.new_zeros(())
        return weight * torch.log(uncertainty)

    return term


@dataclass
class ObjectiveResult:
    value: torch.Tensor
    status: str
    eigenvalues: list[float]


def _cholesky(h: torch.Tensor) -> tuple[torch.Tensor, int]:
    chol, info = torch.linalg.cholesky_ex(h)
    return chol, int(info)


def information_objective(
    m: torch.Tensor, objective: str = "bayes_a", lam: float = 1.0, num_residuals: int = 1
) -> ObjectiveResult:
    d = m.shape[-1]
    eye = torch.eye(d, dtype=m.dtype, device=m.device)
    m = 0.5 * (m + m.T)
    with torch.no_grad():
        eigenvalues = [float(v) for v in torch.linalg.eigvalsh(m)] if bool(torch.isfinite(m).all()) else []

    if objective == "bayes_a":
        h = eye + m
    elif objective == "a_optimal" or objective == "d_optimal":
        h = m + lam * eye
    elif objective == "log_information":
        h = eye + m / lam
    elif objective == "bounded_logdet":
        h = eye + m / (num_residuals * lam)
    else:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {OBJECTIVES}")

    if not bool(torch.isfinite(h).all()):
        return ObjectiveResult(h.new_full((), math.nan), "non_finite_information", eigenvalues)
    chol, code = _cholesky(h)
    if code != 0:
        return ObjectiveResult(h.new_full((), math.nan), f"cholesky_failed_at_{code}", eigenvalues)

    if objective in ("bayes_a", "a_optimal", "bounded_logdet"):
        chol_inv = torch.linalg.solve_triangular(chol, eye, upper=False)
        if objective == "a_optimal":
            value = (chol_inv**2).sum()
        elif objective == "bayes_a":
            value = (chol_inv**2).sum() / d
        else:
            p = chol_inv.T @ chol_inv
            chol_p, code_p = _cholesky(eye + 0.5 * (p + p.T))
            if code_p != 0:
                return ObjectiveResult(h.new_full((), math.nan), f"cholesky_failed_at_{code_p}", eigenvalues)
            value = 2.0 * torch.log(chol_p.diagonal()).sum() / d
    else:
        value = -2.0 * torch.log(chol.diagonal()).sum()
    return ObjectiveResult(value, "ok", eigenvalues)


@dataclass
class UncertaintyConfig:
    weight: float = 1.0
    start: int = 0
    ramp: int = 0
    every: int = 1
    steps: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)
    reference_scale: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)
    variance_inflation: float = 1.0
    robust: str = "cauchy"  # "cauchy", "huber" or "none": IRLS weighting of residuals
    robust_c: float = 2.3849
    sigma_floor: float = 1.0 / 255.0
    downscale: int = 1
    objective: str = "bayes_a"  # one of OBJECTIVES
    lam: float = 1.0

    def beta(self, iteration: int) -> float:
        if iteration < self.start:
            return 0.0
        if self.ramp <= 0:
            return self.weight
        return self.weight * min(1.0, (iteration - self.start + 1) / self.ramp)


class PoseInformationLoss:
    def __init__(self, config: UncertaintyConfig) -> None:
        if config.objective not in OBJECTIVES:
            raise ValueError(f"Unknown objective {config.objective!r}")
        if config.variance_inflation < 1.0:
            raise ValueError("variance_inflation must be >= 1")
        self.config = config
        self.failures: dict[str, int] = {}

    def _record_failure(self, status: str, iteration: int) -> None:
        self.failures[status] = self.failures.get(status, 0) + 1
        logger.warning("pose information loss skipped at iteration %d: %s", iteration, status)

    def __call__(self, gaussians: gaussian.Gaussian, view: dataset.View, iteration: int) -> LossOutput:
        cfg = self.config
        beta = cfg.beta(iteration)
        zero = gaussians.means.new_zeros(())
        if beta <= 0.0 or (iteration - cfg.start) % max(cfg.every, 1) != 0:
            return LossOutput(zero, {"unc/beta": beta}, balanced=True)

        device = gaussians.means.device
        steps = torch.tensor(cfg.steps, device=device, dtype=gaussians.means.dtype)
        r, j = localization.pose_information(gaussians, view, steps, cfg.downscale)

        nonfinite = int((~torch.isfinite(j)).sum()) + int((~torch.isfinite(r)).sum())
        if nonfinite:
            self._record_failure("non_finite_jacobian", iteration)
            return LossOutput(zero, {"unc/beta": beta, "unc/failed": 1.0, "unc/nonfinite": float(nonfinite)}, True)

        sigma = localization.robust_scale(r, cfg.sigma_floor)
        weights = localization.robust_weights(r, sigma, cfg.robust, cfg.robust_c)
        fisher = localization.information_matrix(j, weights) / (sigma.to(torch.float64) ** 2)
        s = torch.tensor(cfg.reference_scale, dtype=torch.float64, device=device)
        m = fisher * s[:, None] * s[None, :] / cfg.variance_inflation

        result = information_objective(m, cfg.objective, cfg.lam, num_residuals=int(r.numel()))
        if result.status != "ok" or not bool(torch.isfinite(result.value)):
            self._record_failure(result.status, iteration)
            return LossOutput(zero, {"unc/beta": beta, "unc/failed": 1.0}, True)

        eig = result.eigenvalues
        diagnostics = {
            "unc/beta": beta,
            "unc/value": float(result.value.detach()),
            "unc/sigma": float(sigma),
            "unc/mean_weight": float(weights.mean()),
            "unc/eig_min": eig[0],
            "unc/eig_max": eig[-1],
            "unc/condition": eig[-1] / max(eig[0], 1e-300),
            "unc/failed": 0.0,
        }
        return LossOutput((beta * result.value).to(gaussians.means.dtype), diagnostics, balanced=True)


def pose_information_loss(config: UncertaintyConfig) -> PoseInformationLoss:
    return PoseInformationLoss(config)


@dataclass
class StepLossConfig:
    weight: float = 1.0
    start: int = 0
    ramp: int = 0
    every: int = 1
    steps: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)
    reference_scale: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)
    robust: str = "cauchy"
    robust_c: float = 2.3849
    error_c: float = 3.0
    sigma_floor: float = 1.0 / 255.0
    downscale: int = 1
    seed: int = 0

    def beta(self, iteration: int) -> float:
        return UncertaintyConfig(weight=self.weight, start=self.start, ramp=self.ramp).beta(iteration)


def whitened_step_error(
    r: torch.Tensor,
    j: torch.Tensor,
    delta: torch.Tensor,
    scale: torch.Tensor,
    weights: torch.Tensor,
    sigma: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    js = j.to(torch.float64) * scale[None, :]
    w = weights.to(torch.float64)
    sigma2 = sigma.to(torch.float64) ** 2
    h = torch.eye(3, dtype=torch.float64, device=j.device) + (js * w[:, None]).T @ js / sigma2
    g = (js * w[:, None]).T @ r.to(torch.float64) / sigma2
    chol, code = torch.linalg.cholesky_ex(0.5 * (h + h.T))
    if int(code) != 0:
        return delta.new_full((3,), math.nan), f"cholesky_failed_at_{int(code)}"
    step_whitened = -torch.cholesky_solve(g[:, None], chol)[:, 0]
    return delta / scale + step_whitened, "ok"


class LocalizationStepLoss:
    def __init__(self, config: StepLossConfig) -> None:
        self.config = config
        self.failures: dict[str, int] = {}
        self.generator = torch.Generator().manual_seed(config.seed)

    def _record_failure(self, status: str, iteration: int) -> None:
        self.failures[status] = self.failures.get(status, 0) + 1
        logger.warning("localization step loss skipped at iteration %d: %s", iteration, status)

    def __call__(self, gaussians: gaussian.Gaussian, view: dataset.View, iteration: int) -> LossOutput:
        cfg = self.config
        beta = cfg.beta(iteration)
        zero = gaussians.means.new_zeros(())
        if beta <= 0.0 or (iteration - cfg.start) % max(cfg.every, 1) != 0:
            return LossOutput(zero, {"step/beta": beta}, balanced=True)

        device, dtype = gaussians.means.device, gaussians.means.dtype
        s = torch.tensor(cfg.reference_scale, dtype=torch.float64)
        delta64 = torch.randn(3, generator=self.generator, dtype=torch.float64) * s
        delta = delta64.to(device=device, dtype=dtype)
        small = dataset.downscale(view, cfg.downscale)
        steps = torch.tensor(cfg.steps, device=device, dtype=dtype)
        steps = steps * cfg.downscale
        viewmat = localization.offset_viewmat(small.viewmat, delta, small.plane_normal)
        r = localization.residuals(gaussians, viewmat, small)
        j = localization.jacobian(gaussians, small.viewmat, delta, small, steps)
        if not (bool(torch.isfinite(r).all()) and bool(torch.isfinite(j).all())):
            self._record_failure("non_finite_jacobian", iteration)
            return LossOutput(zero, {"step/beta": beta, "step/failed": 1.0}, True)

        sigma = localization.robust_scale(r, cfg.sigma_floor).to(torch.float64)
        w = localization.robust_weights(r, sigma.to(r.dtype), cfg.robust, cfg.robust_c).to(torch.float64)
        e, status = whitened_step_error(r, j, delta64.to(device), s.to(device), w, sigma)
        if status != "ok":
            self._record_failure(status, iteration)
            return LossOutput(zero, {"step/beta": beta, "step/failed": 1.0}, True)
        c = cfg.error_c
        value = (0.5 * c**2 * torch.log1p((e / c) ** 2)).mean()
        diagnostics = {
            "step/beta": beta,
            "step/value": float(value.detach()),
            "step/err_before": float((delta64 / s).norm()),
            "step/err_after": float(e.detach().norm()),
            "step/sigma": float(sigma),
            "step/failed": 0.0,
        }
        return LossOutput((beta * value).to(dtype), diagnostics, balanced=True)


def anisotropy_loss(weight: float, max_ratio: float = 10.0, start: int = 0) -> LossTerm:

    def term(gaussians: gaussian.Gaussian, view: dataset.View, iteration: int) -> LossOutput:
        if iteration < start or weight <= 0:
            return LossOutput(gaussians.means.new_zeros(()))
        scales = gaussians.scales
        ratio = scales.max(dim=-1).values / scales.min(dim=-1).values.clamp_min(1e-12)
        excess = torch.clamp(ratio, min=max_ratio) - max_ratio
        value = weight * excess.mean()
        return LossOutput(
            value, {"reg/aniso": float(value.detach()), "reg/frac_violating": float((ratio > max_ratio).float().mean())}
        )

    return term
