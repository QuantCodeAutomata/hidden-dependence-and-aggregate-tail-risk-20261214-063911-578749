"""(c, gamma)-hidden dependence: construction (Lemma 4 (ii)/(iv)), dominance construction
(Proposition 6), patchwork copula (eq. (12)) and empirical checks of Definition 3 and Lemma 2.

A marginal specification ``marg`` is a list of ``(family, params)`` pairs, see ``src.marginals``.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from src import marginals as mg
from src.risk import var_left

Marginals = Sequence[tuple[str, dict]]


def apply_ppf(marg: Marginals, v: np.ndarray) -> np.ndarray:
    """Column-wise quantile transform F_{mu_i}^{-1}(v[:, i])."""
    if v.shape[1] != len(marg):
        raise ValueError("number of columns must equal number of marginals")
    return np.column_stack([mg.ppf(f, v[:, i], **p) for i, (f, p) in enumerate(marg)])


def apply_cdf(marg: Marginals, x: np.ndarray) -> np.ndarray:
    """Column-wise distribution function F_{mu_i}(x[:, i])."""
    return np.column_stack([mg.cdf(f, x[:, i], **p) for i, (f, p) in enumerate(marg)])


def reference_vector(marg: Marginals, u: np.ndarray) -> np.ndarray:
    """Reference losses Y_i = F_{mu_i}^{-1}(U_i), U ~ c."""
    return apply_ppf(marg, u)


def tail_event(w: np.ndarray, gamma: float) -> np.ndarray:
    """A = {W <= 1 - gamma}, P(A) = 1 - gamma, independent of (U, V)."""
    if not 0 < gamma < 1:
        raise ValueError("gamma must lie in (0, 1)")
    return w <= 1.0 - gamma


def hidden_vector(marg: Marginals, a_mask: np.ndarray, u: np.ndarray, v: np.ndarray,
                  gamma: float) -> np.ndarray:
    """Lemma 4 (iv), eq. (11): X_i = F^{-1}(gamma U_i 1_{A^c} + (gamma + (1-gamma) V_i) 1_A)."""
    arg = np.where(a_mask[:, None], gamma + (1.0 - gamma) * v, gamma * u)
    return apply_ppf(marg, arg)


def dominance_vector(marg: Marginals, a_mask: np.ndarray, u: np.ndarray, u_c: np.ndarray,
                     gamma: float) -> tuple[np.ndarray, np.ndarray]:
    """Proposition 6 on a finite sample of size N. Given U (N, n) with Y_i = F^{-1}(U_i), a tail
    event A with P(A) = 1 - gamma and fresh U^c ~ c, set V_i = gamma U^c_i 1_{A^c} +
    (gamma + (1-gamma) F_i(U_i)) 1_A with F_i the conditional cdf of U_i given A, and X_i = F^{-1}(V_i).

    Finite-sample form: U is replaced by its rank pseudo-observations rank/(N+1) and on A
    gamma + (1-gamma) F_i(U_i) by (N_c + rank_A)/(N+1) (N_c = |A^c|, rank_A = rank within A),
    which satisfies V >= U exactly because rank <= N_c + rank_A.
    Returns (Y, X) with Y_i = F^{-1}(rank_i/(N+1)).
    """
    n_obs = u.shape[0]
    n_c = int((~a_mask).sum())
    if abs(n_c - gamma * n_obs) > 1.0:
        raise ValueError("A must have probability 1 - gamma (up to one observation)")
    u_grid = (u.argsort(axis=0).argsort(axis=0) + 1.0) / (n_obs + 1.0)
    rank_a = u[a_mask].argsort(axis=0).argsort(axis=0) + 1.0
    v = gamma * u_c
    v[a_mask] = (n_c + rank_a) / (n_obs + 1.0)
    assert (v[a_mask] >= u_grid[a_mask]).all()
    return apply_ppf(marg, u_grid), apply_ppf(marg, v)


def patchwork_copula_cdf(c_fn: Callable[[np.ndarray], np.ndarray],
                         c_tail_fn: Callable[[np.ndarray], np.ndarray],
                         u: np.ndarray, gamma: float) -> np.ndarray:
    """Copula c_X of eq. (12) at points u of shape (N, n)."""
    u = np.atleast_2d(np.asarray(u, dtype=float))
    inside = (u > gamma).all(axis=1)
    out = gamma * c_fn(np.minimum(u, gamma) / gamma)
    if inside.any():
        out[inside] = gamma + (1.0 - gamma) * c_tail_fn((u[inside] - gamma) / (1.0 - gamma))
    return out


def empirical_copula_cdf(x: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Empirical copula of a sample x (N, n) built from ranks, evaluated at points (M, n):
    C_N(u) = (1/N) sum_k 1{R_ki / N <= u_i for all i}."""
    n_obs = x.shape[0]
    pseudo = (x.argsort(axis=0).argsort(axis=0) + 1.0) / n_obs
    return np.array([(pseudo <= pt[None, :] + 1e-12).all(axis=1).mean() for pt in points])


def conditional_copula_gap(x: np.ndarray, a_mask: np.ndarray, c_fn: Callable[[np.ndarray], np.ndarray],
                           thresholds: np.ndarray) -> float:
    """Definition 3, eq. (10): max over threshold vectors a (rows) of
    |P(X <= a | A^c) - c(P(X_1 <= a_1 | A^c), ..., P(X_n <= a_n | A^c))| from the A^c subsample."""
    xc = x[~a_mask]
    joint = np.array([(xc <= a[None, :]).all(axis=1).mean() for a in thresholds])
    margins = np.column_stack([(xc[:, i][:, None] <= thresholds[:, i][None, :]).mean(axis=0)
                               for i in range(x.shape[1])])
    return float(np.max(np.abs(joint - c_fn(margins))))


def tail_event_check(x: np.ndarray, a_mask: np.ndarray, marg: Marginals, gamma: float) -> dict[str, np.ndarray]:
    """Common gamma-tail event: ess sup of X_i over A^c (sample maximum), VaR^gamma(mu_i) and the
    minimum of X_i over A, all per component."""
    ess_sup = x[~a_mask].max(axis=0)
    var_gamma = np.array([mg.ppf(f, gamma, **p) for f, p in marg], dtype=float)
    min_on_a = x[a_mask].min(axis=0)
    return {"ess_sup_Ac": ess_sup, "var_gamma_mu": var_gamma, "min_on_A": min_on_a}


def lemma2_gaps(z: np.ndarray, a_mask: np.ndarray, gamma: float, grid: np.ndarray,
                alphas: np.ndarray) -> dict[str, float]:
    """Lemma 2 b)-c) for Z = f(X): sup-norm gaps between the empirical conditional cdfs / VaRs and
    (F_Z AND gamma)/gamma, ((F_Z - gamma)/(1-gamma)) OR 0, F_Z^{-1}(gamma alpha), F_Z^{-1}(gamma + (1-gamma) alpha)."""
    z_sorted = np.sort(z)
    f_z = np.searchsorted(z_sorted, grid, side="right") / z.size
    zc, za = z[~a_mask], z[a_mask]
    cdf_c = np.searchsorted(np.sort(zc), grid, side="right") / zc.size
    cdf_a = np.searchsorted(np.sort(za), grid, side="right") / za.size
    gap_c = np.max(np.abs(cdf_c - np.minimum(f_z, gamma) / gamma))
    gap_a = np.max(np.abs(cdf_a - np.maximum((f_z - gamma) / (1.0 - gamma), 0.0)))
    var_c = np.array([var_left(zc, al) - var_left(z, gamma * al) for al in alphas])
    var_a = np.array([var_left(za, al) - var_left(z, gamma + (1 - gamma) * al) for al in alphas])
    return {"cdf_gap_Ac": float(gap_c), "cdf_gap_A": float(gap_a),
            "var_gap_Ac": float(np.max(np.abs(var_c))), "var_gap_A": float(np.max(np.abs(var_a)))}
