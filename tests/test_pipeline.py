"""End-to-end tests through the renderer: gradient propagation, numerical gradient checks,
localization, gradient balancing and a small stable optimization. CPU reference rasterizer unless
marked ``gpu``."""

import math

import pytest
import torch
from conftest import DEVICES, tiny_map, tiny_view

from gaussian import evaluation, localization, losses, reference, renderer, synthetic, trainer

PARAMS = ("means", "scales", "quats", "opacities", "colors")
STEPS = (0.02, 0.02, 0.01)


# ---------------------------------------------------------------- reference renderer ------------


def test_reference_renderer_shapes_and_center_pixel():
    g = tiny_map()
    view = tiny_view()
    renders, alphas, info = renderer.render_view(g, view)
    assert renders.shape == (1, view.height, view.width, 3) and alphas.shape == (1, view.height, view.width, 1)
    assert info["means2d"].shape == (1, 4, 2) and info["radii"].shape == (1, 4, 2)
    assert bool(((alphas >= 0) & (alphas <= 1)).all())
    # a single opaque Gaussian rendered at its own center gives opacity * color
    one = synthetic.SyntheticScene(
        means=torch.tensor([[0.0, 0.0, 2.0]]),
        scales=torch.full((1, 3), 0.2),
        quats=torch.tensor([[1.0, 0, 0, 0]]),
        opacities=torch.tensor([0.8]),
        colors=torch.tensor([[0.2, 0.4, 0.6]]),
    )
    K = torch.tensor([[20.0, 0, 10], [0, 20.0, 8], [0, 0, 1]])
    img, _, _ = reference.rasterization(
        one.means, one.quats, one.scales, one.opacities, one.colors, torch.eye(4)[None], K[None], 20, 16
    )
    center = img[0, 7:9, 9:11].mean(dim=(0, 1))  # four pixels around the projected center (10, 8)
    assert torch.allclose(center, 0.8 * one.colors[0], atol=0.03)


def test_default_strategy_runs_on_reference_backend(small_scene, small_views):
    g = synthetic.initial_map(small_scene, num_points=150)
    model = trainer.Trainer(g, small_views, strategy={"verbose": False, "refine_start_iter": 2, "refine_every": 3})
    n0 = len(g)
    for i in range(7):
        model.step(small_views[i % len(small_views)])
    assert len(g) != n0  # densification or pruning happened
    assert all(bool(torch.isfinite(p).all()) for p in g.params.values())


# ---------------------------------------------------------------- gradient propagation ----------


@pytest.mark.parametrize("device", DEVICES)
def test_uncertainty_gradient_reaches_every_parameter_group(device):
    if device == "cuda":
        pytest.skip("CPU reference path; see test_gsplat_backend_gradient_flow for CUDA")
    g, view = tiny_map(device=device), tiny_view(device=device)
    cfg = losses.UncertaintyConfig(weight=1.0, steps=STEPS, reference_scale=STEPS, robust="cauchy")
    out = losses.pose_information_loss(cfg)(g, view, 0)
    assert out.diagnostics["unc/failed"] == 0.0
    grads = torch.autograd.grad(out.value, [g.params[n] for n in PARAMS])
    for name, grad in zip(PARAMS, grads):
        assert bool(torch.isfinite(grad).all()), name
        assert float(grad.abs().max()) > 0.0, f"no gradient reaches {name}"


@pytest.mark.parametrize("name", ["means", "colors", "scales", "opacities"])
def test_numerical_gradient_check_full_chain(name):
    """gradcheck of loss(theta) = bayes_a(J(theta)) through renderer + finite-difference Jacobian.

    Robust weights and sigma_hat are frozen by design (IRLS); for the check they are made exactly
    constant (robust='none', sigma floor dominating) so that the numerical derivative sees the same
    function as autograd.
    """
    base = tiny_map()
    view = tiny_view()
    cfg = losses.UncertaintyConfig(weight=1.0, steps=STEPS, reference_scale=STEPS, robust="none", sigma_floor=0.5)
    loss = losses.pose_information_loss(cfg)
    others = {k: v.detach() for k, v in base.params.items() if k != name}

    class FunctionalMap:
        """Duck-typed Gaussian whose raw parameters are plain tensors (keeps x in the graph)."""

        def __init__(self, raw: dict[str, torch.Tensor]) -> None:
            self.means, self.quats, self.colors = raw["means"], raw["quats"], raw["colors"]
            self.scales, self.opacities = raw["scales"].exp(), raw["opacities"].sigmoid()

    def fn(x: torch.Tensor) -> torch.Tensor:
        return loss(FunctionalMap({**others, name: x}), view, 0).value

    x = base.params[name].detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (x,), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_legacy_loss_gradient_also_reaches_parameters():
    """Answers 'does the original uncertainty gradient propagate?' - yes, through J and sigma^2."""
    # float32, as in production: pose_uncertainty on main builds its zero offset in the default dtype
    g, view = tiny_map(torch.float32), tiny_view(torch.float32)
    value = losses.uncertainty_loss(0.1, 0, torch.tensor(STEPS))(g, view, 0)
    assert value.requires_grad
    grads = torch.autograd.grad(value, [g.params[n] for n in PARAMS])
    assert all(float(gr.abs().max()) > 0 for gr in grads)


# ---------------------------------------------------------------- trainer balancing -------------


def test_gradient_balancing_bounds_auxiliary_gradient(small_scene, small_views):
    g = synthetic.initial_map(small_scene, num_points=120)
    scale = trainer.compute_scene_scale(small_views)
    steps = (0.045 * scale, 0.045 * scale, 0.0174)
    cfg = losses.UncertaintyConfig(weight=10.0, steps=steps, reference_scale=steps)
    model = trainer.Trainer(
        g, small_views, [losses.pose_information_loss(cfg)], aux_grad_ratio=0.5, strategy={"verbose": False}
    )
    view = small_views[1]
    renders, _, _ = renderer.render_view(g, view)
    torch.nn.functional.l1_loss(renders[0], view.target()).backward()
    photo = {k: p.grad.clone() for k, p in g.params.items()}
    out = model.loss_terms[0](g, view, 0)
    diag: dict[str, float] = {}
    model._apply_balanced(out.value, diag)
    for k, p in g.params.items():
        added = p.grad - photo[k]
        assert float(added.norm()) <= 0.5 * float(photo[k].norm()) * (1 + 1e-5) + 1e-12, k
        if float(photo[k].norm()) > 0:
            assert float((p.grad * photo[k]).sum()) > 0, f"combined gradient must stay a descent direction for {k}"
        else:  # e.g. quaternions of isotropic Gaussians: no photometric gradient, so no auxiliary step
            assert float(added.norm()) == 0.0
        assert 0.0 <= diag[f"aux_scale/{k}"] <= 1.0


def test_elementwise_balancing_preserves_photometric_sign(small_scene, small_views):
    """Element mode: |g_aux,i| <= rho |g_photo,i|, hence sign(g_total,i) = sign(g_photo,i) wherever g_photo,i != 0."""
    g = synthetic.initial_map(small_scene, num_points=120)
    scale = trainer.compute_scene_scale(small_views)
    steps = (0.045 * scale, 0.045 * scale, 0.0174)
    cfg = losses.UncertaintyConfig(weight=10.0, steps=steps, reference_scale=steps)
    model = trainer.Trainer(
        g,
        small_views,
        [losses.pose_information_loss(cfg)],
        aux_grad_ratio=0.5,
        strategy={"verbose": False},
        aux_grad_mode="element",
    )
    view = small_views[2]
    renders, _, _ = renderer.render_view(g, view)
    torch.nn.functional.l1_loss(renders[0], view.target()).backward()
    photo = {k: p.grad.clone() for k, p in g.params.items()}
    model._apply_balanced(model.loss_terms[0](g, view, 0).value, {})
    for k, p in g.params.items():
        added = p.grad - photo[k]
        assert bool((added.abs() <= 0.5 * photo[k].abs() * (1 + 1e-5) + 1e-12).all()), k
        nonzero = photo[k] != 0
        assert bool((torch.sign(p.grad[nonzero]) == torch.sign(photo[k][nonzero])).all()), k
    with pytest.raises(ValueError):
        trainer.Trainer(g, small_views, aux_grad_mode="bogus")


def test_nonfinite_auxiliary_gradient_is_recorded_and_not_applied(small_scene, small_views):
    g = synthetic.initial_map(small_scene, num_points=50)
    model = trainer.Trainer(g, small_views, strategy={"verbose": False})
    for p in g.params.values():
        p.grad = torch.zeros_like(p)
    bad = sum((p * math.nan).sum() for p in g.params.values())
    diag: dict[str, float] = {}
    model._apply_balanced(bad, diag)
    assert model.nonfinite_aux_gradients == 5
    assert all(bool((p.grad == 0).all()) for p in g.params.values())
    assert all(diag[f"aux_nonfinite/{k}"] == 1.0 for k in PARAMS)


# ---------------------------------------------------------------- localization ------------------


def test_estimate_pose_recovers_perturbation_with_consistent_covariance(small_scene):
    """Localize against the ground-truth Gaussians: the estimate must return to the true pose."""
    views = synthetic.make_views(small_scene, num_views=4, width=48, height=36, noise_std=0.005)
    from gaussian import gaussian

    gt = gaussian.Gaussian(
        small_scene.means,
        small_scene.scales.log(),
        small_scene.quats,
        torch.logit(small_scene.opacities),
        small_scene.colors,
    )
    steps = torch.tensor([0.03, 0.03, 0.015])
    est = localization.estimate_pose(
        gt, views[1], torch.tensor([0.04, -0.03, 0.02]), steps, downscale_levels=(2, 1), max_iterations=15
    )
    assert est.diagnostics.status == "ok"
    assert float(est.offset[:2].norm()) < 0.02 and abs(float(est.offset[2])) < 0.01
    cov = est.covariance.double()
    assert torch.allclose(cov, cov.T) and bool((torch.linalg.eigvalsh(cov) > 0).all())


def test_blank_view_is_unobservable():
    g = tiny_map()
    view = tiny_view()
    far = view.viewmat.clone()
    far[2, 3] = -100.0  # everything behind the camera: blank render, zero Jacobian
    view = type(view)(view.name, far, view.intrinsics, view.width, view.height, view.image)
    r, j = localization.pose_information(g, view, torch.tensor(STEPS, dtype=torch.float64))
    cov, diag = localization.covariance_with_diagnostics(r, j)
    assert diag.status == "zero_information_direction" and bool(torch.isinf(cov).all())
    cfg = losses.UncertaintyConfig(steps=STEPS, reference_scale=STEPS)
    out = losses.pose_information_loss(cfg)(g, view, 0)
    assert float(out.value.detach()) == pytest.approx(1.0)  # no information: normalized posterior = prior


def test_monte_carlo_evaluation_runs(small_scene, small_views):
    from gaussian import gaussian

    gt = gaussian.Gaussian(
        small_scene.means,
        small_scene.scales.log(),
        small_scene.quats,
        torch.logit(small_scene.opacities),
        small_scene.colors,
    )
    trials = evaluation.monte_carlo_localization(
        gt, small_views[:2], torch.tensor([0.03, 0.03, 0.015]), (0.03, 0.03, 0.02), 2, 0, 0.05, 2.0, (2, 1), 10
    )
    summary = evaluation.summarize_trials(trials)
    assert summary["trials"] == 4 and 0.0 <= summary["success_rate"] <= 1.0


# ---------------------------------------------------------------- small stable optimization -----


@pytest.mark.slow
def test_training_with_selected_objective_is_stable(small_scene, small_views):
    torch.manual_seed(0)
    g = synthetic.initial_map(small_scene, num_points=150)
    scale = trainer.compute_scene_scale(small_views)
    steps = (0.045 * scale, 0.045 * scale, 0.0174)
    cfg = losses.UncertaintyConfig(weight=1.0, start=20, ramp=20, steps=steps, reference_scale=steps)
    term = losses.pose_information_loss(cfg)
    model = trainer.Trainer(g, small_views, [term], aux_grad_ratio=0.5, strategy={"verbose": False})
    hist = [model.step(small_views[i % len(small_views)]) for i in range(80)]
    assert all(math.isfinite(h.loss) for h in hist)
    assert all(bool(torch.isfinite(p).all()) for p in g.params.values())
    assert term.failures == {}
    first = sum(h.photometric_loss for h in hist[:10]) / 10
    last = sum(h.photometric_loss for h in hist[-10:]) / 10
    assert last < first
    active = [h.diagnostics["unc/value"] for h in hist if "unc/value" in h.diagnostics]
    assert active and all(0.0 < v <= 1.0 for v in active)


# ---------------------------------------------------------------- GPU (user environment) --------


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and gsplat kernels (user GPU environment)")
def test_gsplat_backend_matches_reference_and_propagates_gradients():
    renderer.use_gsplat_backend()
    g, view = tiny_map(torch.float32, "cuda"), tiny_view(torch.float32, "cuda")
    cuda_img, _, _ = renderer.render_view(g, view)
    renderer.use_reference_backend()
    ref_img, _, _ = renderer.render_view(g, view)
    assert torch.allclose(cuda_img, ref_img, atol=2e-2)
    renderer.use_gsplat_backend()
    cfg = losses.UncertaintyConfig(steps=STEPS, reference_scale=STEPS)
    out = losses.pose_information_loss(cfg)(g, view, 0)
    grads = torch.autograd.grad(out.value, [g.params[n] for n in PARAMS])
    assert all(bool(torch.isfinite(gr).all()) and float(gr.abs().max()) > 0 for gr in grads)


@pytest.mark.parametrize("name", ["colors", "means"])
def test_numerical_gradient_check_step_loss(name):
    """gradcheck through renderer, finite-difference Jacobian at a perturbed pose and the damped GN step."""
    base, view = tiny_map(), tiny_view()
    cfg = losses.StepLossConfig(steps=STEPS, reference_scale=(0.03, 0.03, 0.02), robust="none", sigma_floor=0.5)
    loss = losses.LocalizationStepLoss(cfg)
    others = {k: v.detach() for k, v in base.params.items() if k != name}

    class FunctionalMap:
        def __init__(self, raw: dict[str, torch.Tensor]) -> None:
            self.means, self.quats, self.colors = raw["means"], raw["quats"], raw["colors"]
            self.scales, self.opacities = raw["scales"].exp(), raw["opacities"].sigmoid()

    def fn(x: torch.Tensor) -> torch.Tensor:
        loss.generator.manual_seed(5)  # same perturbation on every call
        return loss(FunctionalMap({**others, name: x}), view, 0).value

    x = base.params[name].detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (x,), eps=1e-6, atol=1e-6, rtol=1e-4)
    out = loss(FunctionalMap({**others, name: x}), view, 0)
    assert out.diagnostics["step/failed"] == 0.0 and math.isfinite(float(out.value.detach()))
