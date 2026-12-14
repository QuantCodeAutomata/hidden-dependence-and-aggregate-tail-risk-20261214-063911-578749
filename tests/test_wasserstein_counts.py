import numpy as np
import pytest

from data.generate_synthetic import (make_rng, nested_default_counts, simulate_default_counts,
                                     simulate_default_indicators, simulate_scenarios)
from src.risk import cdf_from_histogram, count_tvar, count_var, tvar
from src import wasserstein_counts as wc


def small_laws(n=12, m=200_000, nu=5):
    r = simulate_default_counts(n, 0.05, 0.2, 0.2, nu, m, 1)
    return r["freq_X"] / m, r["freq_Y"] / m


def test_lp_equals_cdf_formula():
    px, py = small_laws()
    lp = wc.transport_lp_cost(px, py)
    fx, fy = np.cumsum(px), np.cumsum(py)
    assert lp == pytest.approx(wc.wasserstein_p_power(fx, fy), abs=1e-9)


def test_coupling_has_correct_marginals_and_cost():
    n, m = 10, 100_000
    rng = make_rng(2)
    sc = simulate_scenarios(0.1, 0.2, 0.2, 5, m, rng)
    s_x, s_y = nested_default_counts(sc["P_X"], sc["P_Y"], n, rng)
    s_x, s_y = np.sort(s_x), np.sort(s_y)  # comonotone (quantile) coupling of the count laws
    x, y = wc.exchangeable_vector_coupling(s_x, s_y, n, rng)
    assert (x.sum(1) == s_x).all() and (y.sum(1) == s_y).all()
    cost = np.abs(x - y).mean()
    fx, fy = cdf_from_histogram(np.bincount(s_x, minlength=n + 1)), cdf_from_histogram(np.bincount(s_y, minlength=n + 1))
    assert cost == pytest.approx(wc.wasserstein_p_power(fx, fy), abs=1e-12)
    assert x.mean() == pytest.approx(0.1, abs=0.005)
    assert np.allclose(x.mean(0), x.mean(), atol=0.01)  # exchangeability


def test_nesting_identities():
    rng = make_rng(4)
    n = 20
    sc = simulate_scenarios(0.05, 0.3, 0.2, 5, 5, rng)
    ind = simulate_default_indicators(n, 0.05, 0.3, 0.2, 5, 4000, 9)
    both = ((ind["X"] & ind["Y"]).mean(1)).mean()
    one = ((ind["X"] ^ ind["Y"]).mean(1)).mean()
    assert both + one / 2 == pytest.approx(0.05, abs=0.01)
    assert (ind["X"] & ~ind["Y"]).any(axis=1).mean() == 0.0 or (ind["Y"] & ~ind["X"]).any(axis=1).mean() > 0


def test_shortcut_matches_brute_force_marginals_and_distance():
    n, m = 30, 150_000
    fast = simulate_default_counts(n, 0.05, 0.25, 0.25, 5, m, 3)
    brute = simulate_default_indicators(n, 0.05, 0.25, 0.25, 5, m, 4)
    bx, by = brute["X"].sum(1), brute["Y"].sum(1)
    fb = [cdf_from_histogram(np.bincount(s, minlength=n + 1)) for s in (bx, by)]
    ff = [cdf_from_histogram(fast["freq_X"]), cdf_from_histogram(fast["freq_Y"])]
    for a, b in zip(fb, ff):
        assert np.abs(a - b).max() < 0.01
    assert wc.wasserstein_radius(*fb) == pytest.approx(wc.wasserstein_radius(*ff), abs=0.01)
    assert brute["X"].mean() == pytest.approx(0.05, abs=0.003) and brute["Y"].mean() == pytest.approx(0.05, abs=0.003)


def test_gamma_hidden_identity_and_ordering():
    n = 100
    r = simulate_default_counts(n, 0.01, 0.1, 0.1, 10, 300_000, 5)
    fx, fy = cdf_from_histogram(r["freq_X"]), cdf_from_histogram(r["freq_Y"])
    eps = wc.wasserstein_radius(fx, fy)
    assert wc.gamma_hidden(fx, fy, 0.01) == pytest.approx(1 - eps ** 2 / (2 * 0.99))
    assert wc.gamma_star(fx, fy) == pytest.approx(wc.gamma_star_bisection(fx, fy), abs=1e-10)
    assert wc.gamma_star(fx, fy) <= wc.gamma_hidden(fx, fy, 0.01)


def test_worst_case_tvar_and_var_formulas():
    n = 500
    fy = np.cumsum(np.bincount(np.random.default_rng(0).binomial(n, 0.01, 400_000), minlength=n + 1)) / 400_000
    base = count_tvar(fy, 0.99)
    assert wc.worst_case_tvar(fy, 0.01, 0.99, 0.0)["worst_case"] == pytest.approx(base)
    assert wc.worst_case_tvar(fy, 0.01, 0.99, 10.0)["worst_case"] == pytest.approx(500.0)
    wc_small = wc.worst_case_tvar(fy, 0.01, 0.99, 0.001)
    assert wc_small["worst_case"] == pytest.approx(base + 500 * 0.001 / 0.02)
    assert wc.worst_case_var(fy, 0.999, 0.0) == count_var(fy, 0.999)
    assert wc.worst_case_var(fy, 0.999, 1.0) == n


def test_tvar_estimators_agree():
    z = np.random.default_rng(1).integers(0, 40, 100_000)
    cdf = np.cumsum(np.bincount(z, minlength=41)) / z.size
    assert count_tvar(cdf, 0.95) == pytest.approx(tvar(z.astype(float), 0.95), abs=1e-9)
