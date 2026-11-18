import warnings
from collections.abc import Callable

import torch

from gaussian import dataset, gaussian, localization

type LossTerm = Callable[[gaussian.Gaussian, dataset.View, int], torch.Tensor]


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
