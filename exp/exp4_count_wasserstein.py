"""Exact Wasserstein distance between exchangeable Bernoulli laws via default counts and verification of the
nested Gaussian/Student-t simulation scheme (Section 4.3, eq. (20), Remark 24)."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import binom, chi2, norm
from scipy.stats import t as student_t

from data.generate_synthetic import (make_rng, nested_default_counts, simulate_default_counts,
                                     simulate_default_indicators, simulate_scenarios)
from src import config as cfg
from src import wasserstein_counts as wc
from src.reporting import save_table
from src.risk import cdf_from_histogram

CASES = [(0.05, 0.10, 0.10, 5.0), (0.05, 0.20, 0.10, 3.0), (0.01, 0.10, 0.10, 20.0), (0.05, 0.10, 0.30, 10.0)]  # (p, rho_Y, rho_X, nu)


def exact_count_pmfs(n: int, p: float, rho_y: float, rho_x: float, nu: float,
                     n_r: int = 200, n_s: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Count laws of S_Y and S_X by quadrature over (R, S): Gauss-Hermite in R, chi^2 mid-quantile grid in S."""
    z, w = np.polynomial.hermite_e.hermegauss(n_r)
    w = w / w.sum()
    s = chi2.ppf((np.arange(n_s) + 0.5) / n_s, nu)
    k = np.arange(n + 1)
    p_y = norm.cdf((norm.ppf(p) - np.sqrt(rho_y) * z) / np.sqrt(1 - rho_y))
    pmf_y = (w[:, None] * binom.pmf(k[None, :], n, p_y[:, None])).sum(axis=0)
    thr = student_t.ppf(p, nu) * np.sqrt(s / nu)
    p_x = norm.cdf((thr[None, :] - np.sqrt(rho_x) * z[:, None]) / np.sqrt(1 - rho_x))
    pmf_x = np.zeros(n + 1)
    for j in range(n + 1):
        pmf_x[j] = (w[:, None] * binom.pmf(j, n, p_x)).sum() / n_s
    return pmf_x, pmf_y


def lp_check() -> pd.DataFrame:
    """(c) transportation LP over count couplings vs eq. (20), on quadrature-exact count laws."""
    rows = []
    for n in cfg.EXP4_SMALL_N:
        for p, ry, rx, nu in CASES:
            px, py = exact_count_pmfs(n, p, ry, rx, nu)
            fx, fy = np.cumsum(px), np.cumsum(py)
            lp, formula = wc.transport_lp_cost(px, py), wc.wasserstein_p_power(fx, fy)
            rows.append({"n": n, "p": p, "rho_Y": ry, "rho_X": rx, "nu": nu, "lp_cost": lp, "eq20": formula,
                         "abs_diff": abs(lp - formula)})
    return pd.DataFrame(rows)


def coupling_check(seed: int) -> pd.DataFrame:
    """(a)-(b) Explicit coupling of the proof: comonotone count coupling + uniform placement of defaults."""
    rows, rng = [], make_rng(seed)
    m = cfg.EXP4_COUPLING_SAMPLES
    for n in cfg.EXP4_SMALL_N:
        for p, ry, rx, nu in CASES:
            px, py = exact_count_pmfs(n, p, ry, rx, nu)
            fx, fy = np.cumsum(px), np.cumsum(py)
            u = rng.random(m)
            s_x, s_y = np.minimum(np.searchsorted(fx, u), n), np.minimum(np.searchsorted(fy, u), n)
            x, y = wc.exchangeable_vector_coupling(s_x, s_y, n, rng)
            cost = np.abs(s_x - s_y).mean() / n
            mask = (s_x >= s_y)
            rows.append({
                "n": n, "p": p, "nu": nu,
                "max_abs_pmf_gap_X": float(np.abs(np.bincount(x.sum(1), minlength=n + 1) / m - px).max()),
                "max_abs_pmf_gap_Y": float(np.abs(np.bincount(y.sum(1), minlength=n + 1) / m - py).max()),
                "max_dev_default_freq_X": float(np.abs(x.mean(0) - x.mean()).max()),
                "dominance_violations": int((x[mask] - y[mask] < 0).sum() + (y[~mask] - x[~mask] < 0).sum()),
                "pointwise_cost_pth": float(np.abs(x - y).mean()), "coupling_cost_counts": float(cost),
                "eq20": wc.wasserstein_p_power(fx, fy)})
    return pd.DataFrame(rows)


def nesting_check(seed: int) -> pd.DataFrame:
    """Nesting identities and per-obligor simulation vs count-level shortcut (objectives 2-5)."""
    rows, n = [], cfg.EXP4_BRUTE_N
    m = cfg.EXP4_VERIFY_SCENARIOS
    for p, ry, rx, nu in CASES:
        ind = simulate_default_indicators(n, p, ry, rx, nu, m, seed)
        x, y, r, s = ind["X"], ind["Y"], ind["R"], ind["S"]
        p_y = norm.cdf((norm.ppf(p) - np.sqrt(ry) * r) / np.sqrt(1 - ry))
        p_x = norm.cdf((student_t.ppf(p, nu) * np.sqrt(s / nu) - np.sqrt(rx) * r) / np.sqrt(1 - rx))
        both, one = (x & y).mean(1), (x ^ y).mean(1)
        nested = ~((x & ~y).any(1) & (y & ~x).any(1))
        s_x_b, s_y_b = x.sum(1), y.sum(1)
        f_xb, f_yb = (cdf_from_histogram(np.bincount(v, minlength=n + 1)) for v in (s_x_b, s_y_b))
        sh = simulate_default_counts(n, p, ry, rx, nu, m, seed + 1, joint=True)
        f_xs, f_ys = cdf_from_histogram(sh["freq_X"]), cdf_from_histogram(sh["freq_Y"])
        pmf_xy = sh["freq_XY"] / m
        d_sh = np.bincount((np.arange(n + 1)[:, None] - np.arange(n + 1)[None, :]).ravel() + n,
                           weights=pmf_xy.ravel(), minlength=2 * n + 1)
        d_br = np.bincount(s_x_b - s_y_b + n, minlength=2 * n + 1) / m
        rows.append({
            "n": n, "p": p, "rho_Y": ry, "rho_X": rx, "nu": nu, "scenarios": m,
            "marg_freq_X_brute": float(x.mean()), "marg_freq_Y_brute": float(y.mean()), "target_p": p,
            "nested_scenario_fraction": float(nested.mean()),
            "E_both_brute": float(both.mean()), "E_min_PXPY": float(np.minimum(p_x, p_y).mean()),
            "E_one_brute": float(one.mean()), "E_abs_PXPY": float(np.abs(p_x - p_y).mean()),
            "TV_count_X": float(0.5 * np.abs(np.diff(np.r_[0, f_xb]) - np.diff(np.r_[0, f_xs])).sum()),
            "TV_count_Y": float(0.5 * np.abs(np.diff(np.r_[0, f_yb]) - np.diff(np.r_[0, f_ys])).sum()),
            "TV_count_diff_SX_minus_SY": float(0.5 * np.abs(d_sh - d_br).sum()),
            "Wpp_brute": wc.wasserstein_p_power(f_xb, f_yb), "Wpp_shortcut": wc.wasserstein_p_power(f_xs, f_ys),
            "E_absdiff_over_n_brute": float(np.abs(s_x_b - s_y_b).mean() / n),
            "E_absdiff_over_n_shortcut": float((np.abs(np.arange(n + 1)[:, None] - np.arange(n + 1)[None, :]) * pmf_xy).sum() / n)})
    return pd.DataFrame(rows)


def benchmark(seed: int) -> pd.DataFrame:
    """Runtime of the count shortcut vs per-obligor simulation (scaled by scenario count)."""
    rows, m = [], cfg.EXP4_BENCH_SCENARIOS
    for n in cfg.EXP4_BENCH_N:
        t0 = time.perf_counter()
        simulate_default_counts(n, 0.01, 0.1, 0.1, 20.0, m, seed)
        t_short = time.perf_counter() - t0
        m_b = max(200, min(m, int(2e7 // n)))
        t0 = time.perf_counter()
        simulate_default_indicators(n, 0.01, 0.1, 0.1, 20.0, m_b, seed)
        t_brute = (time.perf_counter() - t0) * m / m_b
        rows.append({"n": n, "scenarios": m, "shortcut_seconds": t_short, "per_obligor_seconds_scaled": t_brute,
                     "speedup": t_brute / t_short})
    return pd.DataFrame(rows)


def run(full: bool = False) -> dict[str, pd.DataFrame]:
    seed = cfg.SEED + 40_000
    out = {"lp": lp_check(), "coupling": coupling_check(seed), "nesting": nesting_check(seed + 10),
           "benchmark": benchmark(seed + 20)}
    for k, v in out.items():
        save_table(v, f"exp4_{k}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="accepted for interface uniformity (verification sizes are fixed)")
    res = run(ap.parse_args().full)
    pd.set_option("display.width", 250)
    for k, v in res.items():
        print(k); print(v.to_string(index=False))
