"""Value-at-Risk and Tail Value-at-Risk with the left-continuous convention of the paper."""

from __future__ import annotations

import numpy as np


def var_left(z: np.ndarray, alpha: float) -> float:
    """VaR^alpha(Z) = inf{a : P(Z > a) <= 1 - alpha} of an empirical sample."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return float(np.quantile(np.asarray(z), alpha, method="inverted_cdf"))


def tvar(z: np.ndarray, gamma: float) -> float:
    """TVaR^gamma(Z) = (1/(1-gamma)) int_gamma^1 F_Z^{-1}(u) du of an empirical sample:
    mean of the largest (1-gamma)N order statistics, with a fractional weight on the boundary one."""
    if not 0 < gamma < 1:
        raise ValueError("gamma must lie in (0, 1)")
    z = np.asarray(z, dtype=float).ravel()
    if z.size == 0:
        raise ValueError("empty sample")
    tail = (1.0 - gamma) * z.size
    k = max(1, int(np.ceil(tail - 1e-9)))
    top = np.sort(np.partition(z, z.size - k)[z.size - k:])[::-1]
    weights = np.ones(k)
    weights[-1] = tail - (k - 1)
    return float(top @ weights / tail)


def count_var(count_cdf: np.ndarray, alpha: float) -> int:
    """Lower alpha-quantile inf{k : F(k) >= alpha} of an integer-valued law given by its cdf on 0..n."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    return int(np.searchsorted(np.asarray(count_cdf), alpha, side="left"))


def count_tvar(count_cdf: np.ndarray, alpha: float) -> float:
    """TVaR^alpha of an integer-valued law with cdf on 0..n: v + sum_{k>=v} (1 - F(k)) / (1 - alpha)
    with v = VaR^alpha (accounts for the atom at the quantile)."""
    cdf = np.asarray(count_cdf, dtype=float)
    v = count_var(cdf, alpha)
    return float(v + np.sum(1.0 - cdf[v:-1]) / (1.0 - alpha))


def cdf_from_histogram(freq: np.ndarray) -> np.ndarray:
    """Empirical cdf over {0,...,n} from integer counts."""
    freq = np.asarray(freq)
    return np.cumsum(freq) / freq.sum()
