"""Analytic bounds of Sections 4.1-4.2: dependence-measure compatibility (Examples 18-20) and
Wasserstein bounds (eqs. (16)-(18), Examples 21-22), plus numerical inversion for the minimal gamma."""

from __future__ import annotations

from typing import Callable

import mpmath
import numpy as np
from scipy import integrate

from src import marginals as mg

# ------------------------------------------------------------------ Section 4.1: dependence measures


def bernoulli_pearson_exact_cov_diff(p: float, gamma: float) -> float:
    """Example 18 (i): |E[X_i X_j] - E[Y_i Y_j]| = (1/gamma)(1-p)^2 - (1-p)^2 (independence copula, gamma > 1-p)."""
    if gamma <= 1.0 - p:
        raise ValueError("Example 18 (i) requires gamma > 1 - p")
    return (1.0 / gamma - 1.0) * (1.0 - p) ** 2


def bernoulli_pearson_diff(p: float, gamma: float) -> float:
    """|cor(X_i, X_j) - cor(Y_i, Y_j)| = (1-p)(1/gamma - 1)/p (covariance difference over p(1-p))."""
    return bernoulli_pearson_exact_cov_diff(p, gamma) / (p * (1.0 - p))


def bernoulli_pearson_min_gamma(p: float, eps: float) -> float:
    """Example 18 (i): |cor diff| <= eps iff gamma >= 1/(1 + eps p/(1-p))."""
    return 1.0 / (1.0 + eps * p / (1.0 - p))


def exp_pearson_bound(gamma: float) -> float:
    """Example 18 (ii) / Figure 1: (1-gamma) (1 + log(1-gamma)^2 / gamma)."""
    if not 0 < gamma <= 1:
        raise ValueError("gamma must lie in (0, 1]")
    if gamma == 1.0:
        return 0.0
    return (1.0 - gamma) * (1.0 + np.log(1.0 - gamma) ** 2 / gamma)


def exp_pearson_diff(gamma: float, cor_z: float) -> float:
    """Example 18 (ii): (1-gamma) |cor(Z_i, Z_j) + log(1-gamma)^2/gamma| with Z = F^{-1}(V), V ~ c_tail."""
    return (1.0 - gamma) * abs(cor_z + np.log(1.0 - gamma) ** 2 / gamma)


def spearman_diff(gamma: float, sp_c: float, sp_tail: float) -> float:
    """Example 19: |3 gamma (1-gamma)(1 - sp(c)) + (1-gamma)^3 (sp(c_tail) - sp(c))|."""
    return abs(3 * gamma * (1 - gamma) * (1 - sp_c) + (1 - gamma) ** 3 * (sp_tail - sp_c))


def spearman_bound(gamma: float, sp_c: float) -> float:
    """Example 19: (1-gamma) (|3 gamma - (3 gamma + (1-gamma)^2) sp(c)| + (1-gamma)^2)."""
    return (1 - gamma) * (abs(3 * gamma - (3 * gamma + (1 - gamma) ** 2) * sp_c) + (1 - gamma) ** 2)


def spearman_min_gamma(sp_c: float, eps: float) -> float:
    """Example 19 sufficient condition gamma >= (1 - eps/(1 - sp(c)))^{1/3} (valid if sp(c) <= 3 gamma/(3 gamma + (1-gamma)^2))."""
    if sp_c >= 1:
        raise ValueError("sp(c) must be < 1")
    return float(max(1.0 - eps / (1.0 - sp_c), 0.0) ** (1.0 / 3.0))


def kendall_diff(gamma: float, tau_c: float, tau_tail: float) -> float:
    """Example 20: |2 gamma (1-gamma)(1 - tau(c)) + (1-gamma)^2 (tau(c_tail) - tau(c))|."""
    return abs(2 * gamma * (1 - gamma) * (1 - tau_c) + (1 - gamma) ** 2 * (tau_tail - tau_c))


def kendall_bound(gamma: float, tau_c: float) -> float:
    """Example 20: (1-gamma) (|2 gamma - (1+gamma) tau(c)| + (1-gamma))."""
    return (1 - gamma) * (abs(2 * gamma - (1 + gamma) * tau_c) + (1 - gamma))


def kendall_min_gamma(tau_c: float, eps: float) -> float:
    """Example 20 sufficient condition gamma >= ((1 - eps/(1 - tau(c))) OR 0)^{1/2} (valid if tau(c) <= 2 gamma/(1+gamma))."""
    if tau_c >= 1:
        raise ValueError("tau(c) must be < 1")
    return float(max(1.0 - eps / (1.0 - tau_c), 0.0) ** 0.5)


def min_gamma_bisection(bound: Callable[[float], float], eps: float, lo: float = 1e-9,
                        hi: float = 1.0 - 1e-12, n_grid: int = 4001) -> float:
    """Smallest gamma such that bound(g) <= eps for all g' >= gamma on (0,1): the last grid
    point violating the inequality is refined by bisection."""
    grid = np.linspace(lo, hi, n_grid)
    bad = [i for i, g in enumerate(grid) if bound(g) > eps]
    if not bad:
        return lo
    i = bad[-1]
    if i == n_grid - 1:
        raise ValueError("bound exceeds eps on the whole grid")
    a, b = grid[i], grid[i + 1]
    for _ in range(80):
        m = 0.5 * (a + b)
        a, b = (m, b) if bound(m) > eps else (a, m)
    return b


# ------------------------------------------------------------------ Section 4.2: Wasserstein bounds


def _quad(f: Callable[[float], float], a: float, b: float, points: list[float] | None = None) -> float:
    pts = [x for x in (points or []) if a < x < b]
    val, _ = integrate.quad(f, a, b, points=pts or None, limit=400, epsabs=1e-12, epsrel=1e-12)
    return float(val)


def _breaks(family: str, gamma: float, params: dict) -> list[float]:
    if family != "bernoulli":
        return []
    p = params["p"]
    return [1.0 - p, (1.0 - p) / gamma]


def tvar_of_max_of_two(family: str, gamma: float, **params: float) -> float:
    """TVaR^{gamma^2}(M) with M = max of two iid copies of Y: F_M^{-1}(u) = F_Y^{-1}(sqrt(u)); substitute u = s^2."""
    q = lambda s: mg.ppf(family, s, **params)
    return _quad(lambda s: 2.0 * s * q(s), gamma, 1.0, _breaks(family, gamma, params)) / (1.0 - gamma ** 2)


def w1_bound_general(family: str, gamma: float, **params: float) -> float:
    """Eq. (16) per marginal (identical marginals; the bound is the average over i):
    2[(1-gamma^2) TVaR^{gamma^2}(M) - gamma(1-gamma) TVaR^gamma(Y) - (1-gamma) E[Y]]."""
    tvar_g = _quad(lambda u: mg.ppf(family, u, **params), gamma, 1.0, _breaks(family, gamma, params)) / (1.0 - gamma)
    return 2.0 * ((1 - gamma ** 2) * tvar_of_max_of_two(family, gamma, **params)
                  - gamma * (1 - gamma) * tvar_g - (1 - gamma) * mg.mean(family, **params))


def w1_bound_closed(family: str, gamma: float, **params: float) -> float:
    """Example 21 closed forms."""
    if family == "uniform":
        a, b = params.get("a", 0.0), params.get("b", 1.0)
        return (b - a) * (1 - gamma ** 3) / 3.0
    if family == "exp":
        lam = params.get("lam", 1.0)
        return ((1 - gamma) ** 2 - 2 * (1 - gamma) * np.log(1 - gamma)) / lam if gamma < 1 else 0.0
    if family == "bernoulli":
        p = params["p"]
        return 2.0 * (1 - p) * min(1 - gamma, p)
    raise ValueError(family)


def w2sq_bound_general(family: str, gamma: float, **params: float) -> float:
    """Eq. (17) per marginal: 2[E Y^2 - gamma int_0^1 F^{-1}(u) F^{-1}(gamma u) du - (1-gamma) E[Y] TVaR^gamma(Y)]."""
    q = lambda u: mg.ppf(family, u, **params)
    cross = _quad(lambda u: q(u) * q(gamma * u), 0.0, 1.0, _breaks(family, gamma, params))
    tvar_g = _quad(q, gamma, 1.0, _breaks(family, gamma, params)) / (1.0 - gamma)
    return 2.0 * (mg.second_moment(family, **params) - gamma * cross - (1 - gamma) * mg.mean(family, **params) * tvar_g)


def w2sq_bound_crude(family: str, gamma: float, **params: float) -> float:
    """Eq. (18) per marginal: 2(1-gamma)(var(Y) + gamma var(Y^gamma) + (TVaR^gamma(Y) - E[Y])^2)."""
    q = lambda u: mg.ppf(family, gamma + (1 - gamma) * u, **params)
    br = [x for x in ([(1.0 - params["p"] - gamma) / (1 - gamma)] if family == "bernoulli" else [])]
    m1 = _quad(q, 0.0, 1.0, br)
    m2 = _quad(lambda u: q(u) ** 2, 0.0, 1.0, br)
    var_tail = m2 - m1 ** 2
    var_y = mg.second_moment(family, **params) - mg.mean(family, **params) ** 2
    return 2.0 * (1 - gamma) * (var_y + gamma * var_tail + (m1 - mg.mean(family, **params)) ** 2)


def li2(x: float) -> float:
    """Dilogarithm Li_2(x) (mpmath.polylog)."""
    return float(mpmath.polylog(2, x))


def w2sq_bound_closed(family: str, gamma: float, elementary: bool = False, **params: float) -> float:
    """Example 22 closed forms (exponential: exact with Li_2, or `elementary` with pi^2/3 in place of 2 Li_2(gamma))."""
    if family == "uniform":
        a, b = params.get("a", 0.0), params.get("b", 1.0)
        return (1 - gamma ** 2) * (b - a) ** 2 / 6.0
    if family == "exp":
        lam = params.get("lam", 1.0)
        if gamma >= 1:
            return 0.0
        const = np.pi ** 2 / 3.0 if elementary else 2.0 * li2(gamma)
        return (1 - gamma) * (2.0 + const + np.log(1 - gamma) ** 2) / lam ** 2
    if family == "bernoulli":
        return w1_bound_closed("bernoulli", gamma, **params)
    raise ValueError(family)


def w1_min_gamma(family: str, eps: float, **params: float) -> float:
    """Minimal gamma such that the closed-form W1 bound is <= eps (Example 21)."""
    if family == "uniform":
        a, b = params.get("a", 0.0), params.get("b", 1.0)
        return float(max(1 - 3 * eps / (b - a), 0.0) ** (1 / 3))
    if family == "bernoulli":
        return 1.0 - eps / (2.0 * (1.0 - params["p"]))
    return min_gamma_bisection(lambda g: w1_bound_closed(family, g, **params), eps)


def w2_min_gamma(family: str, eps: float, elementary: bool = True, **params: float) -> float:
    """Minimal gamma such that the closed-form W2 bound is <= eps (Example 22)."""
    if family == "uniform":
        a, b = params.get("a", 0.0), params.get("b", 1.0)
        return float(max(1 - 6 * (eps / (b - a)) ** 2, 0.0) ** 0.5)
    if family == "bernoulli":
        return 1.0 - eps ** 2 / (2.0 * (1.0 - params["p"]))
    return min_gamma_bisection(lambda g: np.sqrt(w2sq_bound_closed(family, g, elementary, **params)), eps)
