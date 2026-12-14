import numpy as np
import pytest
from scipy import stats

from data.generate_synthetic import draw_event_uniform, make_rng, sample_copula
from src import marginals as mg
from src.copulas import copula_cdf, kendall_tau_copula, spearman_rho_copula
from src.hidden_dependence import (conditional_copula_gap, dominance_vector, empirical_copula_cdf,
                                   hidden_vector, lemma2_gaps, patchwork_copula_cdf,
                                   reference_vector, tail_event, tail_event_check)
from src.risk import tvar, var_left

N = 200_000
GAMMA = 0.9
MARG = [("exp", {}), ("uniform", {}), ("exp", {"lam": 2.0})]


@pytest.fixture(scope="module")
def sample():
    rng = make_rng(7)
    w = draw_event_uniform(N, rng)
    a = tail_event(w, GAMMA)
    u = sample_copula("gaussian", N, 3, rng, rho=0.3)
    v = sample_copula("comonotonic", N, 3, rng)
    return a, u, v, hidden_vector(MARG, a, u, v, GAMMA), reference_vector(MARG, u)


def test_marginals_are_preserved(sample):
    _, _, _, x, _ = sample
    for i, (f, p) in enumerate(MARG):
        assert stats.kstest(x[:, i], mg.frozen(f, **p).cdf).pvalue > 1e-3


def test_event_probability_and_common_tail_event(sample):
    a, _, _, x, _ = sample
    assert abs(a.mean() - (1 - GAMMA)) < 0.005
    chk = tail_event_check(x, a, MARG, GAMMA)
    assert np.all(chk["min_on_A"] >= chk["ess_sup_Ac"] - 1e-9)
    assert np.allclose(chk["ess_sup_Ac"], chk["var_gamma_mu"], rtol=2e-3)


def test_conditional_copula_identity(sample):
    a, _, _, x, _ = sample
    rng = np.random.default_rng(0)
    th = np.column_stack([np.quantile(x[:, i], rng.uniform(0.05, 0.85, 30)) for i in range(3)])
    assert conditional_copula_gap(x, a, lambda u: copula_cdf("gaussian", u, rho=0.3), th) < 0.01


def test_lemma2(sample):
    a, _, _, x, _ = sample
    z = x.sum(axis=1)
    g = lemma2_gaps(z, a, GAMMA, np.linspace(0.5, 8, 40), np.array([0.2, 0.5, 0.8]))
    assert g["cdf_gap_Ac"] < 0.01 and g["cdf_gap_A"] < 0.05


def test_corollary9_comonotone_tail_attains_sum_of_tvars(sample):
    a, _, _, x, _ = sample
    target = sum(mg.tvar_analytic(f, GAMMA, **p) for f, p in MARG)
    assert tvar(x.sum(axis=1), GAMMA) == pytest.approx(target, rel=0.02)


def test_corollary7_dominance_for_every_tail_copula():
    rng = make_rng(3)
    u = sample_copula("gaussian", N, 3, rng, rho=0.3)
    y_ref = reference_vector(MARG, u)
    base = tvar(y_ref.sum(axis=1), GAMMA)
    for tail in ("independence", "comonotonic"):
        w = draw_event_uniform(N, rng)
        a = tail_event(w, GAMMA)
        v = sample_copula(tail, N, 3, rng)
        x = hidden_vector(MARG, a, u, v, GAMMA)
        # hidden model built on the same U: tail-copula only affects A; TVaR of the reference sum is a lower bound
        assert tvar(x.sum(axis=1), GAMMA) >= base - 0.05


def test_proposition6_dominance_on_A():
    rng = make_rng(11)
    u = sample_copula("gaussian", N, 3, rng, rho=0.3)
    u_c = sample_copula("gaussian", N, 3, rng, rho=0.3)
    y = reference_vector(MARG, u)
    a = np.zeros(N, dtype=bool)
    a[np.argsort(y.sum(axis=1))[-int((1 - GAMMA) * N):]] = True
    y2, x = dominance_vector(MARG, a, u, u_c, GAMMA)
    assert (x[a] >= y2[a]).all()
    assert tvar(x.sum(axis=1), GAMMA) >= tvar(y2.sum(axis=1), GAMMA)


def test_patchwork_copula_matches_empirical():
    rng = make_rng(5)
    n = 300_000
    a = tail_event(draw_event_uniform(n, rng), GAMMA)
    u = sample_copula("clayton", n, 2, rng, theta=2.0)
    v = sample_copula("countermonotonic", n, 2, rng)
    x = hidden_vector([("exp", {}), ("exp", {})], a, u, v, GAMMA)
    pts = np.array([[0.3, 0.4], [0.5, 0.5], [0.8, 0.95], [0.95, 0.95], [0.97, 0.99]])
    theo = patchwork_copula_cdf(lambda q: copula_cdf("clayton", q, theta=2.0),
                                lambda q: copula_cdf("countermonotonic", q), pts, GAMMA)
    assert np.max(np.abs(empirical_copula_cdf(x, pts) - theo)) < 0.01


def test_invalid_inputs():
    with pytest.raises(ValueError):
        tail_event(np.array([0.5]), 1.2)
    with pytest.raises(ValueError):
        mg.frozen("bernoulli", p=1.5)


def test_copula_measures():
    assert spearman_rho_copula("gaussian", rho=0.5) == pytest.approx(6 / np.pi * np.arcsin(0.25))
    assert kendall_tau_copula("clayton", theta=2.0) == pytest.approx(0.5)
    assert spearman_rho_copula("clayton", theta=2.0) == pytest.approx(
        stats.spearmanr(*sample_copula("clayton", 300_000, 2, make_rng(1), theta=2.0).T)[0], abs=0.01)


def test_var_convention():
    assert var_left(np.arange(1, 101), 0.9) == 90
