"""Credit-portfolio calibration shared by Tables 1-3 (Section 5.2): one joint simulation per row,
then radius, gamma_hidden, gamma*, TVaR and VaR summaries from the same empirical count laws."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from data.generate_synthetic import simulate_default_counts
from src import wasserstein_counts as wc
from src.risk import cdf_from_histogram, count_tvar, count_var


def calibrate_row(n: int, p: float, rho: float, nu: float, n_scenarios: int, seed: int,
                  tvar_level: float = 0.99, var_level: float = 0.999) -> dict[str, float | np.ndarray]:
    """Simulate (S_X, S_Y) with Gaussian reference (asset correlation rho) and t_nu alternative (same rho).

    Returns the empirical cdfs ``F_X``, ``F_Y`` over {0..n} and the scalars: epsilon (W_2 radius,
    eq. (20) with p = 2), epsilon_sq, gamma_hidden (eq. (21)), gamma_star (eq. (33)),
    TVaR/VaR of both laws, and the worst-case TVaR (Corollary 26) and VaR (Theorem 27) over the W_2 ball."""
    sim = simulate_default_counts(n, p, rho, rho, nu, n_scenarios, seed)
    f_x, f_y = cdf_from_histogram(sim["freq_X"]), cdf_from_histogram(sim["freq_Y"])
    eps_sq = wc.wasserstein_p_power(f_x, f_y)
    wc_tvar = wc.worst_case_tvar(f_y, p, tvar_level, eps_sq)
    return {
        "F_X": f_x, "F_Y": f_y, "n": n, "p": p, "rho": rho, "nu": nu, "n_scenarios": n_scenarios,
        "epsilon": float(np.sqrt(eps_sq)), "epsilon_sq": eps_sq,
        "gamma_hidden": wc.gamma_hidden(f_x, f_y, p), "gamma_star": wc.gamma_star(f_x, f_y),
        "gamma_star_bisection": wc.gamma_star_bisection(f_x, f_y),
        "tvar_Y": count_tvar(f_y, tvar_level), "tvar_X": count_tvar(f_x, tvar_level),
        "tvar_worst_case": wc_tvar["worst_case"], "tvar_unrestricted": wc_tvar["unrestricted"],
        "critical_radius_tvar": wc_tvar["critical_radius"],
        "var_Y": count_var(f_y, var_level), "var_X": count_var(f_x, var_level),
        "var_worst_case": wc.worst_case_var(f_y, var_level, eps_sq),
        "var_tvar_Y": count_tvar(f_y, var_level),
        "full_loss_condition": wc.full_loss_condition(f_y, var_level, eps_sq),
    }


def vasicek_quantile(p: float, rho: float, alpha: float = 0.999) -> float:
    """Eq. (34): lim VaR^alpha((1/n) sum Y_i) = Phi((Phi^{-1}(p) + sqrt(rho) Phi^{-1}(alpha)) / sqrt(1 - rho))."""
    return float(norm.cdf((norm.ppf(p) + np.sqrt(rho) * norm.ppf(alpha)) / np.sqrt(1.0 - rho)))


def crr_asset_correlation(p: float) -> float:
    """CRR Article 153 corporate asset correlation R(p) = 0.12 w + 0.24 (1 - w), w = (1 - e^{-50p})/(1 - e^{-50})."""
    w = (1.0 - np.exp(-50.0 * p)) / (1.0 - np.exp(-50.0))
    return float(0.12 * w + 0.24 * (1.0 - w))


def hidden_model_count_cdf(n: int, p: float, rho: float, gamma_h: float, n_scenarios: int,
                           seed: int) -> np.ndarray:
    """Count cdf of the (Gaussian-c, gamma_h)-hidden model of Section 5.2 with comonotonic tail (Lemma 4 (iv)):
    on A (P(A) = 1 - gamma_h) all loans default; on A^c, X_i = 1{gamma_h U_i > 1 - p} with U from the
    one-factor Gaussian copula, i.e. defaults are conditionally Bin(n, q(R')) with
    q = Phi((sqrt(rho) R' - Phi^{-1}((1-p)/gamma_h)) / sqrt(1-rho)). Requires gamma_h > 1 - p."""
    if gamma_h <= 1.0 - p:
        raise ValueError("gamma_hidden must exceed 1 - p so that X_i = 1 a.s. on A")
    rng = np.random.default_rng(seed)
    z = norm.ppf((1.0 - p) / gamma_h)
    freq = np.zeros(n + 1, dtype=np.int64)
    for start in range(0, n_scenarios, 1_000_000):
        m = min(1_000_000, n_scenarios - start)
        in_a = rng.random(m) <= 1.0 - gamma_h
        q = norm.cdf((np.sqrt(rho) * rng.standard_normal(m) - z) / np.sqrt(1.0 - rho))
        counts = np.where(in_a, n, rng.binomial(n, q))
        freq += np.bincount(counts, minlength=n + 1)
    return cdf_from_histogram(freq)


def hidden_model_indicators(n: int, p: float, rho: float, gamma_h: float, n_scenarios: int,
                            seed: int) -> np.ndarray:
    """Per-obligor simulation of the same hidden model (W, U, V with V_i = V comonotonic), shape (N, n)."""
    rng = np.random.default_rng(seed)
    in_a = rng.random(n_scenarios) <= 1.0 - gamma_h
    u = norm.cdf(np.sqrt(rho) * rng.standard_normal((n_scenarios, 1))
                 + np.sqrt(1.0 - rho) * rng.standard_normal((n_scenarios, n)))
    v = np.repeat(rng.random((n_scenarios, 1)), n, axis=1)
    arg = np.where(in_a[:, None], gamma_h + (1.0 - gamma_h) * v, gamma_h * u)
    return arg > 1.0 - p  # F^{-1}(a) = 1{a > 1 - p} for Bernoulli(p)
