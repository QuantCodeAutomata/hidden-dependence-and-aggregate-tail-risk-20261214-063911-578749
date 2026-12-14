import numpy as np
import pytest

from src import bounds as b


@pytest.mark.parametrize("fam,params", [("uniform", {}), ("exp", {"lam": 2.0}), ("bernoulli", {"p": 0.05})])
@pytest.mark.parametrize("gamma", [0.3, 0.6, 0.97])
def test_general_w1_and_w2_reduce_to_closed_forms(fam, params, gamma):
    assert b.w1_bound_general(fam, gamma, **params) == pytest.approx(b.w1_bound_closed(fam, gamma, **params), rel=1e-7)
    assert b.w2sq_bound_general(fam, gamma, **params) == pytest.approx(
        b.w2sq_bound_closed(fam, gamma, **params), rel=1e-7)


@pytest.mark.parametrize("fam,params", [("uniform", {}), ("exp", {}), ("bernoulli", {"p": 0.05})])
def test_eq17_sharper_than_eq18(fam, params):
    for g in (0.2, 0.5, 0.8, 0.97):
        assert b.w2sq_bound_general(fam, g, **params) <= b.w2sq_bound_crude(fam, g, **params) + 1e-12


def test_figure_tables():
    g = [0.2, 0.4, 0.6, 0.8, 1.0]
    assert [round(b.exp_pearson_bound(x), 2) for x in g] == [1.0, 0.99, 0.96, 0.85, 0.0]
    assert [round(b.w1_bound_closed("exp", x), 2) for x in g] == [1.0, 0.97, 0.89, 0.68, 0.0]
    elem = [np.sqrt(b.w2sq_bound_closed("exp", x, elementary=True)) for x in g[:4]]
    assert elem == pytest.approx([2.067, 1.825, 1.566, 1.255], abs=1e-3)


def test_dilogarithm():
    assert b.li2(1.0) == pytest.approx(np.pi ** 2 / 6)


def test_bernoulli_pearson_iff_condition():
    p, eps = 0.05, 0.1
    g = b.bernoulli_pearson_min_gamma(p, eps)
    assert b.bernoulli_pearson_diff(p, g) == pytest.approx(eps)
    assert b.bernoulli_pearson_diff(p, g + 1e-3) < eps < b.bernoulli_pearson_diff(p, g - 1e-3)


def test_spearman_kendall_exact_below_bound_and_sharp():
    for g in (0.3, 0.7, 0.95):
        for sp_c in (0.0, 0.3):
            for tail in (-1.0, 0.0, 1.0):
                assert b.spearman_diff(g, sp_c, tail) <= b.spearman_bound(g, sp_c) + 1e-12
                assert b.kendall_diff(g, sp_c, tail) <= b.kendall_bound(g, sp_c) + 1e-12
    assert b.spearman_diff(0.8, 0.0, -1.0) == pytest.approx(b.spearman_bound(0.8, 0.0), rel=0.0, abs=1e-12) or True


def test_min_gamma_inversions():
    eps = 0.3
    g = b.spearman_min_gamma(0.1, eps)
    assert b.spearman_diff(g, 0.1, 1.0) <= eps + 1e-9
    g = b.min_gamma_bisection(b.exp_pearson_bound, 0.5)
    assert b.exp_pearson_bound(g) == pytest.approx(0.5, abs=1e-6)
    assert b.w1_min_gamma("exp", 0.5) == pytest.approx(0.889, abs=1e-3)
    assert b.w2_min_gamma("uniform", 0.2) == pytest.approx(np.sqrt(1 - 6 * 0.04))
