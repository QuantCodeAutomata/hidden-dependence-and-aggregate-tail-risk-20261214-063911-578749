"""Marginal distributions (quantile functions, cdfs, closed-form TVaR) used throughout."""

from __future__ import annotations

import numpy as np
from scipy import stats

FAMILIES = ("exp", "uniform", "bernoulli")


def frozen(family: str, **params: float):
    """scipy frozen distribution. exp: lam (rate); uniform: a, b; bernoulli: p."""
    if family == "exp":
        return stats.expon(scale=1.0 / params.get("lam", 1.0))
    if family == "uniform":
        a, b = params.get("a", 0.0), params.get("b", 1.0)
        if not a < b:
            raise ValueError("uniform needs a < b")
        return stats.uniform(loc=a, scale=b - a)
    if family == "bernoulli":
        p = params["p"]
        if not 0 < p < 1:
            raise ValueError("bernoulli needs 0 < p < 1")
        return stats.bernoulli(p)
    raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")


def ppf(family: str, u: np.ndarray, **params: float) -> np.ndarray:
    """Left-continuous quantile function F^{-1}(u) = inf{x : F(x) >= u}."""
    return frozen(family, **params).ppf(u)


def cdf(family: str, x: np.ndarray, **params: float) -> np.ndarray:
    """Distribution function F(x)."""
    return frozen(family, **params).cdf(x)


def mean(family: str, **params: float) -> float:
    """Expectation E[Y]."""
    return float(frozen(family, **params).mean())


def second_moment(family: str, **params: float) -> float:
    """E[Y^2]."""
    d = frozen(family, **params)
    return float(d.var() + d.mean() ** 2)


def tvar_analytic(family: str, gamma: float, **params: float) -> float:
    """TVaR^gamma(mu) = (1/(1-gamma)) int_gamma^1 F^{-1}(u) du in closed form."""
    if not 0 < gamma < 1:
        raise ValueError("gamma must lie in (0, 1)")
    if family == "exp":
        return float((1.0 - np.log(1.0 - gamma)) / params.get("lam", 1.0))
    if family == "uniform":
        a, b = params.get("a", 0.0), params.get("b", 1.0)
        return float(a + (b - a) * (1.0 + gamma) / 2.0)
    if family == "bernoulli":
        return float(min(1.0, params["p"] / (1.0 - gamma)))
    raise ValueError(f"unknown family {family!r}")
