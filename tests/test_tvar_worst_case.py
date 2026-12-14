import numpy as np
import pytest

from data.generate_synthetic import make_rng, sample_copula
from src import marginals as mg
from src import tvar_worst_case as tw
from src.hidden_dependence import reference_vector

N, G = 200_000, 0.95


@pytest.fixture(scope="module")
def ref():
    rng = make_rng(1)
    marg = [("exp", {})] * 3
    y = reference_vector(marg, sample_copula("gaussian", N, 3, rng, rho=0.5))
    x_star, a = tw.extremal_swap(y, G, rng)
    return rng, y, x_star, a


def test_two_uniform_closed_forms():
    assert tw.tvar_sum_two_uniforms(0.99) == pytest.approx(1.90572, abs=1e-5)
    assert tw.critical_radius(1.99, tw.tvar_sum_two_uniforms(0.99), 2, 0.99) == pytest.approx(0.000843, abs=1e-6)


def test_extremal_swap_properties(ref):
    rng, y, x, a = ref
    for i in range(3):
        assert np.array_equal(np.sort(x[:, i]), np.sort(y[:, i]))
    assert (x[a] >= y[a]).all() and (x[~a] <= y[~a]).all()
    sum_tvar = 3 * mg.tvar_analytic("exp", G)
    k = int((1 - G) * N)
    sum_tvar_sample = sum(np.sort(y[:, i])[-k:].mean() for i in range(3))
    assert tw.tvar_of_sum(x, G) == pytest.approx(sum_tvar_sample, rel=1e-6)
    eps_crit = tw.critical_radius(sum_tvar_sample, tw.tvar_of_sum(y, G), 3, G)
    assert tw.coupling_cost_w1(x, y) == pytest.approx(eps_crit, rel=1e-6)
    assert tw.tvar_of_sum(x, G) <= sum_tvar * 1.02


def test_mixture_linear_growth(ref):
    rng, y, x, _ = ref
    t0, t1 = tw.tvar_of_sum(y, G), tw.tvar_of_sum(x, G)
    for theta in (0.25, 0.5, 0.75):
        m = tw.mixture(y, x, theta, rng)
        assert tw.tvar_of_sum(m, G) == pytest.approx(t0 + theta * (t1 - t0), rel=0.02)
        eps = tw.critical_radius(t1, t0, 3, G) * theta
        assert tw.coupling_cost_w1(m, y) == pytest.approx(eps, rel=0.05)


@pytest.mark.parametrize("mode", ["shuffle", "comonotone"])
def test_upper_bound_25_on_random_couplings(ref, mode):
    rng, y, _, _ = ref
    t0 = tw.tvar_of_sum(y, G)
    sum_tvar = tw.tvar_of_sum(ref[2], G)
    for theta in (0.1, 0.5, 1.0):
        x = tw.random_admissible_coupling(y, theta, rng, mode)
        cost = tw.coupling_cost_w1(x, y)
        assert tw.tvar_of_sum(x, G) <= tw.worst_case_tvar_w1(sum_tvar, t0, 3, G, cost) + 1e-6
