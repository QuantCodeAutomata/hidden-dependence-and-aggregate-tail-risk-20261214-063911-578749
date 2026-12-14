"""Analytic copula distribution functions and concordance measures (Spearman's rho, Kendall's tau)."""

from __future__ import annotations

import numpy as np
from scipy import integrate
from scipy.stats import norm

_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite_e.hermegauss(120)
_GH_WEIGHTS = _GH_WEIGHTS / np.sqrt(2.0 * np.pi)


def copula_cdf(name: str, u: np.ndarray, rho: float = 0.3, theta: float = 2.0) -> np.ndarray:
    """C(u) for points u of shape (N, dim) (or (dim,)) of the named copula."""
    u = np.atleast_2d(np.asarray(u, dtype=float))
    dim = u.shape[1]
    if name == "independence":
        return u.prod(axis=1)
    if name == "comonotonic":
        return u.min(axis=1)
    if name == "countermonotonic":
        if dim != 2:
            raise ValueError("countermonotonic copula needs dim = 2")
        return np.maximum(u.sum(axis=1) - 1.0, 0.0)
    if name == "gaussian":
        with np.errstate(divide="ignore"):
            z = norm.ppf(np.clip(u, 0.0, 1.0))
        # one-factor integral over the common factor R (Gauss-Hermite)
        arg = (z[:, :, None] - np.sqrt(rho) * _GH_NODES[None, None, :]) / np.sqrt(1.0 - rho)
        return (norm.cdf(arg).prod(axis=1) * _GH_WEIGHTS[None, :]).sum(axis=1)
    if name == "clayton":
        with np.errstate(divide="ignore"):
            inner = (u ** (-theta)).sum(axis=1) - dim + 1.0
        return np.where((u > 0).all(axis=1), np.maximum(inner, 1e-300) ** (-1.0 / theta), 0.0)
    raise ValueError(f"unknown copula {name!r}")


def kendall_tau_copula(name: str, rho: float = 0.3, theta: float = 2.0) -> float:
    """Kendall's tau of a bivariate copula (closed forms)."""
    if name == "independence":
        return 0.0
    if name == "comonotonic":
        return 1.0
    if name == "countermonotonic":
        return -1.0
    if name == "gaussian":
        return float(2.0 / np.pi * np.arcsin(rho))
    if name == "clayton":
        return float(theta / (theta + 2.0))
    raise ValueError(f"unknown copula {name!r}")


def spearman_rho_copula(name: str, rho: float = 0.3, theta: float = 2.0) -> float:
    """Spearman's rho of a bivariate copula; closed form where available, otherwise
    sp = 12 * int int C(u, v) du dv - 3 by numerical integration."""
    if name == "independence":
        return 0.0
    if name == "comonotonic":
        return 1.0
    if name == "countermonotonic":
        return -1.0
    if name == "gaussian":
        return float(6.0 / np.pi * np.arcsin(rho / 2.0))
    if name == "clayton":
        f = lambda v, u: copula_cdf("clayton", np.array([[u, v]]), theta=theta)[0]
        val, _ = integrate.dblquad(f, 0.0, 1.0, 0.0, 1.0, epsabs=1e-9)
        return float(12.0 * val - 3.0)
    raise ValueError(f"unknown copula {name!r}")
