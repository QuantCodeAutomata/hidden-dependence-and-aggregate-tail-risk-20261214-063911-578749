"""Theorem 25: worst-case TVaR under a 1-Wasserstein constraint (normalized norm |x| = (1/n) sum |x_i|),
its extremal tail-swap construction, mixtures with the reference law and admissible random couplings."""

from __future__ import annotations

import numpy as np

from src.risk import tvar


def worst_case_tvar_w1(sum_tvar_marginals: float, tvar_sum_ref: float, n: int, gamma: float, eps: float) -> float:
    """Eq. (22): min{ sum_i TVaR^gamma(Y_i), TVaR^gamma(S_Y) + n eps / (2 (1-gamma)) }."""
    if eps < 0:
        raise ValueError("eps must be non-negative")
    return min(sum_tvar_marginals, tvar_sum_ref + n * eps / (2.0 * (1.0 - gamma)))


def critical_radius(sum_tvar_marginals: float, tvar_sum_ref: float, n: int, gamma: float) -> float:
    """epsilon_gamma^{TVaR} = (2 (1-gamma) / n) (sum_i TVaR^gamma(Y_i) - TVaR^gamma(S_Y))."""
    return 2.0 * (1.0 - gamma) / n * (sum_tvar_marginals - tvar_sum_ref)


def tvar_sum_two_uniforms(gamma: float) -> float:
    """TVaR^gamma of the sum of two independent U(0,1) (triangular law), gamma >= 1/2."""
    if gamma < 0.5:
        raise ValueError("closed form requires gamma >= 1/2")
    return 2.0 - 2.0 * np.sqrt(2.0) / 3.0 * np.sqrt(1.0 - gamma)


def top_set(values: np.ndarray, gamma: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask of the round((1-gamma) N) largest values, ties broken uniformly at random
    (an atomless randomisation of the sample space)."""
    k = int(round((1.0 - gamma) * values.size))
    order = np.lexsort((rng.random(values.size), values))
    mask = np.zeros(values.size, dtype=bool)
    mask[order[values.size - k:]] = True
    return mask


def extremal_swap(y: np.ndarray, gamma: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Extremal construction of the proof of Theorem 25 on a sample y of shape (N, n).

    A = gamma-tail event of S_Y, A_i = gamma-tail event of Y_i, L_i = A \\ A_i, H_i = A_i \\ A.
    The H_i- and L_i-samples are paired at random and their Y_i-values exchanged (X_i takes the
    L_i-law on H_i and the H_i-law on L_i), X_i = Y_i elsewhere. Returns (X*, A mask)."""
    a = top_set(y.sum(axis=1), gamma, rng)
    x = y.copy()
    for i in range(y.shape[1]):
        a_i = top_set(y[:, i], gamma, rng)
        low, high = np.flatnonzero(a & ~a_i), np.flatnonzero(a_i & ~a)
        assert low.size == high.size
        high = rng.permutation(high)
        x[low, i], x[high, i] = y[high, i], y[low, i]
    return x, a


def mixture(y: np.ndarray, x_star: np.ndarray, theta: float, rng: np.random.Generator) -> np.ndarray:
    """Sample of pi_theta = theta P_{X*} + (1-theta) P_Y: each row is taken from X* with probability theta."""
    if not 0 <= theta <= 1:
        raise ValueError("theta must lie in [0, 1]")
    take = rng.random(y.shape[0]) < theta
    return np.where(take[:, None], x_star, y)


def random_admissible_coupling(y: np.ndarray, theta: float, rng: np.random.Generator,
                              mode: str = "shuffle") -> np.ndarray:
    """Marginal-preserving alternative coupling: on a random fraction theta of the rows the values of every
    component i >= 1 are re-assigned among those rows, either by independent random permutation
    ("shuffle") or comonotonically with component 0 ("comonotone"); each X_i keeps the law of Y_i."""
    if mode not in ("shuffle", "comonotone"):
        raise ValueError("mode must be 'shuffle' or 'comonotone'")
    x = y.copy()
    rows = np.flatnonzero(rng.random(y.shape[0]) < theta)
    ranks0 = y[rows, 0].argsort().argsort()
    for i in range(1, y.shape[1]):
        vals = y[rows, i]
        x[rows, i] = rng.permutation(vals) if mode == "shuffle" else np.sort(vals)[ranks0]
    return x


def coupling_cost_w1(x: np.ndarray, y: np.ndarray) -> float:
    """(1/n) sum_i E|X_i - Y_i| of the explicit coupling (X, Y); an upper bound of W_1(P_X, P_Y)."""
    return float(np.abs(x - y).mean())


def tvar_of_sum(x: np.ndarray, gamma: float) -> float:
    """TVaR^gamma(sum_i X_i) of a sample."""
    return tvar(x.sum(axis=1), gamma)
