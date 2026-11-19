"""Mathematical unit tests of the information matrix, covariance and design objectives (no renderer)."""

import itertools
import math

import pytest
import torch

from gaussian import localization, losses

OBJECTIVES = losses.OBJECTIVES


@pytest.fixture(autouse=True)
def float64_default():
    """Use float64 inside this module only (restored afterwards so other modules are unaffected)."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def random_jacobian(n: int = 500, seed: int = 0, scales=(1.0, 1.0, 1.0)) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, generator=g, dtype=torch.float64) * torch.tensor(scales, dtype=torch.float64)


def whitened(j: torch.Tensor, sigma: float = 0.1) -> torch.Tensor:
    return localization.information_matrix(j) / sigma**2 * 1e-4  # moderate magnitudes


# ---------------------------------------------------------------- information / covariance -------


def test_information_matrix_is_symmetric_positive_definite():
    j = random_jacobian()
    info = localization.information_matrix(j)
    assert info.dtype == torch.float64 and info.shape == (3, 3)
    assert torch.equal(info, info.T)
    assert bool((torch.linalg.eigvalsh(info) > 0).all())


def test_weighted_information_matches_definition():
    j = random_jacobian(50)
    w = torch.rand(50, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    expected = j.T @ torch.diag(w) @ j
    assert torch.allclose(localization.information_matrix(j, w), expected, atol=1e-12)


def test_covariance_matches_inverse_and_is_symmetric():
    j = random_jacobian(400, scales=(1.0, 3.0, 0.2))
    r = torch.randn(400, generator=torch.Generator().manual_seed(2), dtype=torch.float64) * 0.05
    cov, diag = localization.covariance_with_diagnostics(r, j)
    expected = (r @ r) / (r.numel() - 3) * torch.linalg.inv(j.T @ j)
    assert diag.status == "ok"
    assert torch.allclose(cov, expected, rtol=1e-10)
    assert torch.equal(cov, cov.T)
    assert bool((torch.linalg.eigvalsh(cov) > 0).all())


def test_variance_inflation_scales_covariance():
    j, r = random_jacobian(100), torch.full((100,), 0.1, dtype=torch.float64)
    c1, _ = localization.covariance_with_diagnostics(r, j)
    c5, _ = localization.covariance_with_diagnostics(r, j, variance_inflation=5.0)
    assert torch.allclose(c5, 5.0 * c1)


@pytest.mark.parametrize("kind", ["zero_column", "collinear"])
def test_rank_deficient_jacobian_reports_cause(kind):
    j = random_jacobian(200)
    if kind == "zero_column":
        j[:, 2] = 0.0
    else:
        j[:, 2] = 2.0 * j[:, 0]
    r = torch.full((200,), 0.1, dtype=torch.float64)
    cov, diag = localization.covariance_with_diagnostics(r, j)
    assert bool(torch.isinf(cov).all())
    assert diag.status in ("zero_information_direction", "ill_conditioned", "cholesky_failed_at_3")
    assert diag.status != "ok"


def test_non_finite_jacobian_reports_cause():
    j = random_jacobian(10)
    j[3, 1] = math.nan
    cov, diag = localization.covariance_with_diagnostics(torch.zeros(10, dtype=torch.float64), j)
    assert diag.status == "non_finite_input" and diag.nonfinite_jacobian == 1
    assert bool(torch.isinf(cov).all())


def test_conditioning_test_is_unit_invariant():
    """Changing pose units (e.g. metres -> millimetres) must not change the observability verdict."""
    j = random_jacobian(300)
    r = torch.full((300,), 0.1, dtype=torch.float64)
    _, d1 = localization.covariance_with_diagnostics(r, j)
    _, d2 = localization.covariance_with_diagnostics(r, j * torch.tensor([1e-3, 1e-3, 1.0]))
    assert d1.status == d2.status == "ok"
    assert math.isclose(d1.condition, d2.condition, rel_tol=1e-8)


# ---------------------------------------------------------------- objectives ---------------------


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_objectives_finite_on_positive_definite(objective):
    m = whitened(random_jacobian())
    res = losses.information_objective(m, objective, lam=1.0, num_residuals=500)
    assert res.status == "ok" and math.isfinite(float(res.value))


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_objectives_finite_on_rank_deficient(objective):
    j = random_jacobian()
    j[:, 1] = 0.0
    j[:, 2] = j[:, 0]
    m = whitened(j)  # rank 1
    res = losses.information_objective(m, objective, lam=1e-3, num_residuals=500)
    assert res.status == "ok" and math.isfinite(float(res.value))


def test_selected_objective_value_range_and_closed_form():
    # M = diag(mu) -> L = (1/3) sum 1/(1+mu)
    mu = torch.tensor([0.0, 1.0, 9.0])
    res = losses.information_objective(torch.diag(mu), "bayes_a")
    assert math.isclose(float(res.value), (1 + 0.5 + 0.1) / 3, rel_tol=1e-12)
    assert float(losses.information_objective(torch.zeros(3, 3), "bayes_a").value) == pytest.approx(1.0)


def test_bounded_logdet_range():
    for scale in (0.0, 1e-3, 1.0, 1e3, 1e9):
        m = scale * torch.eye(3)
        v = float(losses.information_objective(m, "bounded_logdet", lam=1.0, num_residuals=1).value)
        assert 0.0 < v <= math.log(2.0) + 1e-12


def test_candidate_c_equals_b_up_to_constant():
    m = whitened(random_jacobian())
    lam = 0.37
    b = float(losses.information_objective(m, "d_optimal", lam).value)
    c = float(losses.information_objective(m, "log_information", lam).value)
    assert c == pytest.approx(b + 3 * math.log(lam), rel=1e-12)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_gradcheck_objective_through_jacobian(objective):
    """Analytic gradients of every objective w.r.t. J match central finite differences (float64)."""
    j = random_jacobian(40, seed=3).requires_grad_(True)
    s = torch.tensor([0.05, 0.05, 0.02])

    def fn(jac: torch.Tensor) -> torch.Tensor:
        f = localization.information_matrix(jac) / 0.01**2
        m = f * s[:, None] * s[None, :] / 4.0
        return losses.information_objective(m, objective, lam=0.5, num_residuals=40).value

    assert torch.autograd.gradcheck(fn, (j,), eps=1e-6, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_more_information_never_increases_loss(objective):
    """Loewner monotonicity: adding residual rows (more information) cannot increase any criterion."""
    j = random_jacobian(300)
    m_small = whitened(j[:150])
    m_large = whitened(j)
    a = float(losses.information_objective(m_small, objective, 1.0, 300).value)
    b = float(losses.information_objective(m_large, objective, 1.0, 300).value)
    assert b <= a + 1e-12


def test_selected_objective_decreases_with_scaled_information():
    m = whitened(random_jacobian())
    values = [float(losses.information_objective(a * m, "bayes_a").value) for a in (0.01, 0.1, 1, 10, 100)]
    assert all(x > y for x, y in itertools.pairwise(values))


def test_saturation_selected_vs_legacy():
    """d L / d log(alpha) for information alpha*M.

    Legacy log-trace: constant -1 for every alpha (never saturates -> unbounded incentive to sharpen).
    Selected: tends to 0 as alpha grows (no reward for information far beyond the reference scale).
    """
    m = whitened(random_jacobian())

    def legacy(a: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.linalg.inv(a * m)[:2, :2].trace())

    def selected(a: torch.Tensor) -> torch.Tensor:
        return losses.information_objective(a * m, "bayes_a").value

    slopes_legacy, slopes_selected = [], []
    for alpha in (1.0, 1e2, 1e4, 1e6):
        a = torch.tensor(alpha, requires_grad=True)
        (g,) = torch.autograd.grad(legacy(a), a)
        slopes_legacy.append(float(g) * alpha)
        a = torch.tensor(alpha, requires_grad=True)
        (g,) = torch.autograd.grad(selected(a), a)
        slopes_selected.append(float(g) * alpha)
    assert all(s == pytest.approx(-1.0, rel=1e-6) for s in slopes_legacy)
    assert abs(slopes_selected[-1]) < 1e-3 * abs(slopes_selected[0])


def test_gradient_bounded_near_singular_selected_vs_legacy():
    """As two pose directions become collinear, the legacy gradient norm grows like 1/eps, the selected stays bounded."""
    base = random_jacobian(200, seed=5)
    legacy_norms, selected_norms = [], []
    s = torch.tensor([0.05, 0.05, 0.02])
    for eps in (1e-1, 1e-3, 1e-5):
        j = base.clone()
        j[:, 2] = j[:, 0] + eps * base[:, 2]
        j.requires_grad_(True)
        info = localization.information_matrix(j)
        u = (0.01 * torch.linalg.inv(info))[:2, :2].trace()
        (gl,) = torch.autograd.grad(torch.log(u), j)
        legacy_norms.append(float(gl.norm()))
        j2 = j.detach().clone().requires_grad_(True)
        m = localization.information_matrix(j2) / 0.01**2 * s[:, None] * s[None, :]
        (gs,) = torch.autograd.grad(losses.information_objective(m, "bayes_a").value, j2)
        selected_norms.append(float(gs.norm()))
    assert legacy_norms[-1] > 100 * legacy_norms[0]
    # selected: never grows as the matrix approaches singularity (the gradient of the unobservable
    # eigen-direction is proportional to J v, which vanishes with it)
    assert all(b <= a * (1 + 1e-9) for a, b in itertools.pairwise(selected_norms))
    print(f"\nlegacy |grad| {legacy_norms}  selected |grad| {selected_norms}")


def test_objective_failure_is_reported_not_silent():
    m = torch.full((3, 3), math.nan)
    res = losses.information_objective(m, "bayes_a")
    assert res.status == "non_finite_information" and math.isnan(float(res.value))
    res = losses.information_objective(-10.0 * torch.eye(3), "bayes_a")
    assert res.status.startswith("cholesky_failed")


def test_existing_covariance_versus_cholesky_float64():
    """Existing ``covariance`` (rank test + inverse) on float32 inputs. Count failures on near-singular matrices.

    The new path (float64 Cholesky on I + M) must always be finite and in (0, 1].
    """
    g = torch.Generator().manual_seed(0)
    legacy_bad, legacy_inf, trials = 0, 0, 200
    for k in range(trials):
        j = torch.randn(300, 3, generator=g, dtype=torch.float64)
        j[:, 2] = j[:, 0] + 10 ** (-1.0 - 3.0 * k / trials) * j[:, 2]  # condition sweep
        j32 = j.float()
        r32 = torch.full((300,), 0.05)
        u = localization.covariance(r32, j32)[:2, :2].trace()
        if torch.isinf(u):
            legacy_inf += 1
            continue
        exact = (0.05**2 * 300 / 297 * torch.linalg.inv(j.T @ j))[:2, :2].trace()
        if not (u > 0) or abs(float(u) - float(exact)) / float(exact) > 0.01:
            legacy_bad += 1
        m = localization.information_matrix(j) / 0.05**2 * 1e-4
        v = float(losses.information_objective(m, "bayes_a").value)
        assert 0.0 < v <= 1.0
    print(
        f"\nexisting covariance: {legacy_inf} returned inf (silently skipped), {legacy_bad} inaccurate by >1% of {trials}"
    )


# ---------------------------------------------------------------- robust weights / schedule ------


def test_robust_scale_and_weights():
    r = torch.cat([torch.randn(1000, generator=torch.Generator().manual_seed(0)) * 0.02, torch.tensor([5.0, -4.0])])
    sigma = localization.robust_scale(r, floor=1e-6)
    assert 0.015 < float(sigma) < 0.025  # outliers do not inflate the robust scale
    for kind in ("cauchy", "huber"):
        w = localization.robust_weights(r, sigma, kind, 2.3849 if kind == "cauchy" else 1.345)
        assert bool(((w > 0) & (w <= 1)).all())
        assert float(w[-1]) < 0.01 and float(w[-2]) < 0.01
    assert bool((localization.robust_weights(r, sigma, "none") == 1).all())
    with pytest.raises(ValueError):
        localization.robust_weights(r, sigma, "unknown")


def test_beta_schedule():
    cfg = losses.UncertaintyConfig(weight=2.0, start=10, ramp=4)
    assert [cfg.beta(i) for i in (0, 9, 10, 11, 12, 13, 50)] == [0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.0]
    assert losses.UncertaintyConfig(weight=1.0, start=0, ramp=0).beta(0) == 1.0


def test_config_validation():
    with pytest.raises(ValueError):
        losses.PoseInformationLoss(losses.UncertaintyConfig(objective="nope"))
    with pytest.raises(ValueError):
        losses.PoseInformationLoss(losses.UncertaintyConfig(variance_inflation=0.5))


# ---------------------------------------------------------------- one-step localization error (F) -


def test_step_error_exact_for_noiseless_linear_model():
    j = random_jacobian(400)
    s = torch.tensor([0.1, 0.1, 0.05])
    delta = torch.tensor([0.05, -0.08, 0.02])
    e, status = losses.whitened_step_error(j @ delta, j, delta, s, torch.ones(400), torch.tensor(1e-3))
    assert status == "ok"
    assert float(e.norm()) < 1e-4  # strong data: the step returns to the true pose


def test_step_error_expectation_equals_bayes_a_criterion():
    """E||S^-1(delta + Delta)||^2 = tr (I + M)^-1 = d * L_unc for delta ~ N(0,S^2), r = J delta + eps."""
    g = torch.Generator().manual_seed(7)
    j = random_jacobian(60, seed=8) * 0.05
    s = torch.tensor([0.3, 0.2, 0.1])
    sigma = torch.tensor(0.02)
    m = localization.information_matrix(j) / sigma**2 * s[:, None] * s[None, :]
    expected = 3 * float(losses.information_objective(m, "bayes_a").value)
    total, n = 0.0, 4000
    for _ in range(n):
        delta = torch.randn(3, generator=g) * s
        r = j @ delta + sigma * torch.randn(60, generator=g)
        e, _ = losses.whitened_step_error(r, j, delta, s, torch.ones(60), sigma)
        total += float(e @ e)
    assert total / n == pytest.approx(expected, rel=0.06)


def test_step_error_penalizes_model_bias():
    """A systematic residual (map renders something the observation does not contain) increases the error,
    although the information matrix, and hence every information criterion, is unchanged."""
    g = torch.Generator().manual_seed(3)
    j = random_jacobian(200, seed=4) * 0.05
    s = torch.tensor([0.3, 0.2, 0.1])
    sigma = torch.tensor(0.02)
    bias = 0.05 * j[:, 0] / j[:, 0].norm() * 10  # mismatch aligned with a pose direction
    clean, biased = 0.0, 0.0
    for _ in range(500):
        delta = torch.randn(3, generator=g) * s
        eps = sigma * torch.randn(200, generator=g)
        e0, _ = losses.whitened_step_error(j @ delta + eps, j, delta, s, torch.ones(200), sigma)
        e1, _ = losses.whitened_step_error(j @ delta + eps + bias, j, delta, s, torch.ones(200), sigma)
        clean += float(e0 @ e0)
        biased += float(e1 @ e1)
    assert biased > 2 * clean
