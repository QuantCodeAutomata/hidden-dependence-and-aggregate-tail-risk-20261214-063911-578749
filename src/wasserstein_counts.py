"""Exchangeable Bernoulli portfolios: Wasserstein distance via default-count cdfs (eq. (20)),
radii/levels of Table 1 (eqs. (21), (32), (33)), worst-case TVaR (Corollary 26) and
worst-case VaR (Theorem 27, eqs. (27)-(29))."""

from __future__ import annotations

import numpy as np

from src.risk import count_tvar, count_var


def _check_cdf_pair(f_x: np.ndarray, f_y: np.ndarray) -> None:
    if f_x.shape != f_y.shape or f_x.ndim != 1 or f_x.size < 2:
        raise ValueError("count cdfs must be 1-d arrays of equal length n + 1 >= 2")


def abs_cdf_gap_sum(f_x: np.ndarray, f_y: np.ndarray) -> float:
    """sum_{k=0}^{n-1} |F_{S_X}(k) - F_{S_Y}(k)|."""
    _check_cdf_pair(f_x, f_y)
    return float(np.abs(f_x[:-1] - f_y[:-1]).sum())


def wasserstein_p_power(f_x: np.ndarray, f_y: np.ndarray) -> float:
    """W_p(P_X, P_Y)^p = (1/n) sum_{k=0}^{n-1} |F_{S_X}(k) - F_{S_Y}(k)| (eq. (20)); identical for all p >= 1."""
    return abs_cdf_gap_sum(f_x, f_y) / (f_x.size - 1)


def wasserstein_radius(f_x: np.ndarray, f_y: np.ndarray, p: float = 2.0) -> float:
    """W_p(P_X, P_Y) = ((1/n) sum_k |Delta F(k)|)^{1/p} (eq. (20))."""
    return wasserstein_p_power(f_x, f_y) ** (1.0 / p)


def gamma_hidden(f_x: np.ndarray, f_y: np.ndarray, p_default: float) -> float:
    """Eq. (21): 1 - sum_k |Delta F(k)| / (2 n P(Y_1 = 0)), P(Y_1 = 0) = 1 - p_default."""
    n = f_x.size - 1
    return 1.0 - abs_cdf_gap_sum(f_x, f_y) / (2.0 * n * (1.0 - p_default))


def gamma_star(f_x: np.ndarray, f_y: np.ndarray) -> float:
    """Eq. (33): max_{m=0..n-1} (1/(n-m)) (sum_{k=m}^{n-1} F_{S_Y}(k) - (1/2) sum_k |Delta F(k)|), clipped to [0, 1)."""
    n = f_y.size - 1
    c = 0.5 * abs_cdf_gap_sum(f_x, f_y)
    suffix = np.cumsum(f_y[:-1][::-1])[::-1]  # sum_{k=m}^{n-1} F(k)
    m = np.arange(n)
    val = float(np.max((suffix - c) / (n - m)))
    return float(min(max(val, 0.0), np.nextafter(1.0, 0.0)))


def gamma_star_bisection(f_x: np.ndarray, f_y: np.ndarray, tol: float = 1e-14) -> float:
    """Solution of eq. (32): sum_k (F_{S_Y}(k) - gamma)_+ = (1/2) sum_k |Delta F(k)| (cross-check of eq. (33))."""
    c = 0.5 * abs_cdf_gap_sum(f_x, f_y)
    fy = f_y[:-1]
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if np.maximum(fy - mid, 0.0).sum() > c:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def worst_case_tvar(f_y: np.ndarray, p_default: float, gamma: float, eps_p: float) -> dict[str, float]:
    """Corollary 26 with p-th power radius eps_p = epsilon^p:
    min{ n min{1, P(Y_1=1)/(1-gamma)}, TVaR^gamma(S_Y) + n eps_p / (2 (1-gamma)) }."""
    n = f_y.size - 1
    unrestricted = n * min(1.0, p_default / (1.0 - gamma))
    base = count_tvar(f_y, gamma)
    linear = base + n * eps_p / (2.0 * (1.0 - gamma))
    critical = 2.0 * (1.0 - gamma) * (unrestricted - base) / n  # epsilon_gamma^{TVaR} (Theorem 25)
    return {"unrestricted": unrestricted, "tvar_reference": base, "linear": linear,
            "worst_case": min(unrestricted, linear), "critical_radius": critical}


def d_gamma(f_y: np.ndarray, gamma: float) -> np.ndarray:
    """Eq. (27): d_gamma(k) = (2/n) sum_{j=0}^{k-1} (F_{S_Y}(j) - gamma)_+, for k = 0..n."""
    n = f_y.size - 1
    return np.concatenate([[0.0], np.cumsum(np.maximum(f_y[:-1] - gamma, 0.0))]) * 2.0 / n


def worst_case_var(f_y: np.ndarray, gamma: float, eps_p: float) -> int:
    """Eq. (28): max({VaR^gamma(S_Y)} U {k in {VaR+1..n} : d_gamma(k) < epsilon^p})."""
    v = count_var(f_y, gamma)
    d = d_gamma(f_y, gamma)
    ks = np.arange(v + 1, f_y.size)
    ok = ks[d[ks] < eps_p]
    return int(max(v, ok.max())) if ok.size else v


def full_loss_condition(f_y: np.ndarray, gamma: float, eps_p: float) -> bool:
    """Eq. (29): epsilon^p > d_gamma(n) = 2(1-gamma)(1 - TVaR^gamma(S_Y)/n) (the latter equality for exact cdfs)."""
    return bool(eps_p > d_gamma(f_y, gamma)[-1])


def transport_lp_cost(pmf_x: np.ndarray, pmf_y: np.ndarray) -> float:
    """Exact optimal transport cost between count laws with ground cost |k - l|/n (POT, network simplex)."""
    import ot

    n = pmf_x.size - 1
    k = np.arange(n + 1, dtype=float)
    cost = np.abs(k[:, None] - k[None, :]) / n
    return float(ot.emd2(np.asarray(pmf_x, float), np.asarray(pmf_y, float), cost))


def exchangeable_vector_coupling(s_x: np.ndarray, s_y: np.ndarray, n: int,
                                 rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Coupling of the proof of eq. (20): given (comonotone-coupled) counts (k, l), the smaller set of
    defaults is placed uniformly among the positions of the larger set, and the larger set is a uniform
    random k-subset. Returns binary vectors X, Y of shape (N, n) with X - Y >= 0 whenever k >= l."""
    m = s_x.size
    order = rng.random((m, n)).argsort(axis=1).argsort(axis=1)  # uniform random permutation ranks
    big = np.maximum(s_x, s_y)
    small = np.minimum(s_x, s_y)
    big_vec = order < big[:, None]
    # the 'small' defaults are the first `small` of the big set (ranks are uniform => uniform subset)
    small_vec = order < small[:, None]
    x = np.where((s_x >= s_y)[:, None], big_vec, small_vec)
    y = np.where((s_x >= s_y)[:, None], small_vec, big_vec)
    return x.astype(np.int8), y.astype(np.int8)
