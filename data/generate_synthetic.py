"""Synthetic inputs for all experiments: copula samples, event uniforms and
default-count simulations (Remark 24 of the paper)."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, t as student_t

COPULAS = ("independence", "gaussian", "clayton", "comonotonic", "countermonotonic")


def make_rng(seed: int) -> np.random.Generator:
    """Return a numpy Generator for the given seed."""
    return np.random.default_rng(seed)


def draw_event_uniform(n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """W ~ U(0,1); the tail event is A = {W <= 1 - gamma} (paper Lemma 4 (iv))."""
    return rng.random(n_samples)


def sample_copula(name: str, n_samples: int, dim: int, rng: np.random.Generator,
                  rho: float = 0.3, theta: float = 2.0) -> np.ndarray:
    """Sample (n_samples, dim) uniforms from a named copula.

    independence: iid uniforms; comonotonic: U_1 = ... = U_dim;
    countermonotonic (dim = 2 only): U_2 = 1 - U_1;
    gaussian: equicorrelated one-factor construction U_i = Phi(sqrt(rho) R + sqrt(1-rho) T_i);
    clayton: Marshall-Olkin gamma-frailty construction with parameter theta > 0.
    """
    if name not in COPULAS:
        raise ValueError(f"unknown copula {name!r}; choose from {COPULAS}")
    if dim < 2 or n_samples < 1:
        raise ValueError("dim must be >= 2 and n_samples >= 1")
    if name == "independence":
        return rng.random((n_samples, dim))
    if name == "comonotonic":
        return np.repeat(rng.random((n_samples, 1)), dim, axis=1)
    if name == "countermonotonic":
        if dim != 2:
            raise ValueError("the countermonotonic copula exists only for dim = 2")
        u = rng.random(n_samples)
        return np.column_stack([u, 1.0 - u])
    if name == "gaussian":
        if not 0 <= rho < 1:
            raise ValueError("rho must lie in [0, 1)")
        r = rng.standard_normal((n_samples, 1))
        e = rng.standard_normal((n_samples, dim))
        return norm.cdf(np.sqrt(rho) * r + np.sqrt(1.0 - rho) * e)
    if theta <= 0:
        raise ValueError("theta must be positive")
    g = rng.gamma(1.0 / theta, 1.0, size=(n_samples, 1))
    e = rng.exponential(1.0, size=(n_samples, dim))
    return (1.0 + e / g) ** (-1.0 / theta)


def simulate_scenarios(p: float, rho_Y: float, rho_X: float, nu: float, n_scenarios: int,
                       rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Common factor R, chi-square S and conditional default probabilities
    P_X (Student-t copula) and P_Y (Gaussian copula) of Remark 24."""
    r = rng.standard_normal(n_scenarios)
    s = rng.chisquare(nu, n_scenarios)
    p_y = norm.cdf((norm.ppf(p) - np.sqrt(rho_Y) * r) / np.sqrt(1.0 - rho_Y))
    p_x = norm.cdf((student_t.ppf(p, df=nu) * np.sqrt(s / nu) - np.sqrt(rho_X) * r)
                   / np.sqrt(1.0 - rho_X))
    return {"R": r, "S": s, "P_X": p_x, "P_Y": p_y}


def nested_default_counts(p_x: np.ndarray, p_y: np.ndarray, n: int,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Count-level shortcut of Remark 24: D_both ~ Bin(n, min), D_one ~ Bin(n - D_both,
    |P_X - P_Y| / (1 - min)); returns (S_X, S_Y)."""
    both_p = np.minimum(p_x, p_y)
    d_both = rng.binomial(n, both_p)
    one_p = np.divide(np.abs(p_x - p_y), 1.0 - both_p,
                      out=np.zeros_like(both_p), where=both_p < 1.0)
    d_one = rng.binomial(n - d_both, np.clip(one_p, 0.0, 1.0))
    return d_both + d_one * (p_x > p_y), d_both + d_one * (p_y > p_x)


def simulate_default_counts(n: int, p: float, rho_Y: float, rho_X: float, nu: float,
                            n_scenarios: int, seed: int, batch_size: int = 100_000,
                            joint: bool = False) -> dict[str, np.ndarray]:
    """Joint simulation of the default counts under the Gaussian reference (Y) and the
    Student-t alternative (X) with the nested binomial scheme of Remark 24.

    Returns integer histograms ``freq_X``, ``freq_Y`` over {0,...,n} (and, if ``joint``,
    the (n+1, n+1) joint histogram ``freq_XY`` indexed [S_X, S_Y]). Batches keep memory small.
    """
    if n < 1 or n_scenarios < 1 or batch_size < 1:
        raise ValueError("n, n_scenarios and batch_size must be positive")
    rng = make_rng(seed)
    freq_x = np.zeros(n + 1, dtype=np.int64)
    freq_y = np.zeros(n + 1, dtype=np.int64)
    freq_xy = np.zeros((n + 1) ** 2, dtype=np.int64) if joint else None
    for start in range(0, n_scenarios, batch_size):
        m = min(batch_size, n_scenarios - start)
        sc = simulate_scenarios(p, rho_Y, rho_X, nu, m, rng)
        s_x, s_y = nested_default_counts(sc["P_X"], sc["P_Y"], n, rng)
        freq_x += np.bincount(s_x, minlength=n + 1)
        freq_y += np.bincount(s_y, minlength=n + 1)
        if joint:
            freq_xy += np.bincount(s_x * (n + 1) + s_y, minlength=(n + 1) ** 2)
    out = {"freq_X": freq_x, "freq_Y": freq_y, "n_scenarios": n_scenarios}
    if joint:
        out["freq_XY"] = freq_xy.reshape(n + 1, n + 1)
    return out


def simulate_default_indicators(n: int, p: float, rho_Y: float, rho_X: float, nu: float,
                                n_scenarios: int, seed: int) -> dict[str, np.ndarray]:
    """Brute-force per-obligor simulation of Remark 24: X_i = 1{Z_i^X <= t_nu^{-1}(p)
    sqrt(S/nu)} and Y_i = 1{Z_i^Y <= Phi^{-1}(p)} with shared R, T_i, S."""
    rng = make_rng(seed)
    r = rng.standard_normal((n_scenarios, 1))
    s = rng.chisquare(nu, (n_scenarios, 1))
    t_i = rng.standard_normal((n_scenarios, n))
    z_x = np.sqrt(rho_X) * r + np.sqrt(1.0 - rho_X) * t_i
    z_y = np.sqrt(rho_Y) * r + np.sqrt(1.0 - rho_Y) * t_i
    x = z_x <= student_t.ppf(p, df=nu) * np.sqrt(s / nu)
    y = z_y <= norm.ppf(p)
    return {"X": x, "Y": y, "R": r[:, 0], "S": s[:, 0]}
