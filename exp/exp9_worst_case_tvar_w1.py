"""Exact worst-case TVaR under 1-Wasserstein constraints (Theorem 25): linear growth, critical radius, extremal
tail-swap construction, mixtures with the reference law, upper bound (25) on admissible couplings, and the
two-independent-uniforms case."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kstest

from data.generate_synthetic import make_rng, sample_copula
from src import config as cfg
from src import hidden_dependence as hd
from src import marginals as mg
from src import tvar_worst_case as tw
from src.reporting import save_figure, save_table

MARGINALS = {"uniform": ("uniform", {"a": 0.0, "b": 1.0}), "exp": ("exp", {"lam": 1.0}),
             "bernoulli": ("bernoulli", {"p": 0.05})}
RANDOM_COUPLINGS = [(0.3, "shuffle"), (1.0, "shuffle"), (0.5, "comonotone"), (1.0, "comonotone")]
TOL = 1e-6  # tolerance for sample-wise dominance checks


def reference_sample(fam: str, par: dict, n: int, ref: str, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Y_i = F^{-1}(U_i) with (U_i) ~ reference copula."""
    u = sample_copula(ref, n_samples, n, rng, rho=cfg.EXP9_RHO)
    return hd.reference_vector([(fam, par)] * n, u)


def run_config(fam: str, n: int, ref: str, gamma: float, n_samples: int, seed: int) -> list[dict]:
    """One (marginal, n, reference copula, gamma) configuration; returns one row per tested model."""
    f, par = MARGINALS[fam]
    rng = make_rng(seed)
    y = reference_sample(f, par, n, ref, n_samples, rng)
    sum_tvar = float(sum(tw.tvar(y[:, i], gamma) for i in range(n)))
    tvar_y = tw.tvar_of_sum(y, gamma)
    eps_crit = tw.critical_radius(sum_tvar, tvar_y, n, gamma)
    x, a = tw.extremal_swap(y, gamma, rng)
    cost = tw.coupling_cost_w1(x, y)
    base = {"marginal": fam, "n": n, "ref_copula": ref, "gamma": gamma, "N": n_samples,
            "sum_tvar_marginals": sum_tvar, "tvar_sum_ref": tvar_y, "critical_radius": eps_crit}
    if f == "bernoulli":
        marg_check = max(abs(x[:, i].mean() - par["p"]) for i in range(n))
    else:
        marg_check = max(kstest(x[:, i], lambda t: mg.cdf(f, t, **par)).statistic for i in range(n))
    rows = [{**base, "model": "extremal", "theta": 1.0, "cost_w1": cost,
             "tvar_sum": tw.tvar_of_sum(x, gamma), "formula": tw.worst_case_tvar_w1(sum_tvar, tvar_y, n, gamma, cost),
             "marginal_check": marg_check,
             "dominance_on_A": float((x[a] >= y[a] - TOL).all(axis=1).mean()),
             "dominance_off_A": float((x[~a] <= y[~a] + TOL).all(axis=1).mean()),
             "cost_over_critical_radius": cost / eps_crit if eps_crit > 0 else np.nan}]
    for theta in cfg.EXP9_THETAS:
        xm = tw.mixture(y, x, theta, rng)
        rows.append({**base, "model": "mixture", "theta": theta, "cost_w1": tw.coupling_cost_w1(xm, y),
                     "tvar_sum": tw.tvar_of_sum(xm, gamma),
                     "formula": tw.worst_case_tvar_w1(sum_tvar, tvar_y, n, gamma, theta * eps_crit)})
    for theta, mode in RANDOM_COUPLINGS:
        xr = tw.random_admissible_coupling(y, theta, rng, mode)
        c = tw.coupling_cost_w1(xr, y)
        rows.append({**base, "model": f"random_{mode}", "theta": theta, "cost_w1": c,
                     "tvar_sum": tw.tvar_of_sum(xr, gamma),
                     "bound_25": tvar_y + n * c / (2 * (1 - gamma)),
                     "formula": tw.worst_case_tvar_w1(sum_tvar, tvar_y, n, gamma, c)})
    return rows


def two_uniforms(n_samples: int, seed: int) -> pd.DataFrame:
    """Two independent standard uniforms: analytic quantities and a radius sweep (eps from 0 to 1.5 eps_crit)."""
    rows = []
    for gamma in cfg.EXP9_GAMMAS:
        rng = make_rng(seed)
        y = rng.random((n_samples, 2))
        sum_t, ana = 1.0 + gamma, tw.tvar_sum_two_uniforms(gamma)
        crit = tw.critical_radius(sum_t, ana, 2, gamma)
        x, _ = tw.extremal_swap(y, gamma, rng)
        for mult in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            xm = tw.mixture(y, x, min(mult, 1.0), rng)
            rows.append({"gamma": gamma, "eps_over_crit": mult, "epsilon": mult * crit, "critical_radius": crit,
                         "tvar_sum_ref_analytic": ana, "tvar_sum_ref_sample": tw.tvar_of_sum(y, gamma),
                         "sum_tvar_marginals": sum_t, "slope": 1.0 / (1.0 - gamma),
                         "worst_case_formula": tw.worst_case_tvar_w1(sum_t, ana, 2, gamma, mult * crit),
                         "mixture_tvar": tw.tvar_of_sum(xm, gamma), "mixture_cost_w1": tw.coupling_cost_w1(xm, y)})
    return pd.DataFrame(rows)


def _plot(d: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for g, grp in d.groupby("gamma"):
        ax.plot(grp.eps_over_crit, grp.worst_case_formula, label=f"formula, gamma={g}")
        ax.plot(grp.eps_over_crit, grp.mixture_tvar, "o", ms=4, label=f"mixture, gamma={g}")
    ax.set_xlabel(r"$\epsilon / \epsilon^{TVaR}_\gamma$")
    ax.set_ylabel(r"$TVaR^\gamma(Y_1+Y_2)$-type worst case")
    ax.set_title("Two independent U(0,1): worst-case TVaR vs radius (Theorem 25)")
    ax.legend(fontsize=6)
    save_figure(fig, "fig_exp9_two_uniforms")


def run(full: bool = False) -> dict[str, pd.DataFrame]:
    n_samples = cfg.EXP9_N_SAMPLES_PAPER if full else cfg.EXP9_N_SAMPLES_RUN
    rows, seed = [], cfg.SEED + 90_000
    for fam in MARGINALS:
        for n in cfg.EXP9_DIMS:
            for ref in ("independence", "gaussian"):
                for g in cfg.EXP9_GAMMAS:
                    seed += 1
                    rows += run_config(fam, n, ref, g, n_samples, seed)
                    print(f"{fam} n={n} {ref} gamma={g} done", flush=True)
    out = {"configs": pd.DataFrame(rows), "two_uniforms": two_uniforms(n_samples, seed + 1)}
    for k, v in out.items():
        save_table(v, f"exp9_{k}")
    _plot(out["two_uniforms"])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's Monte Carlo size")
    res = run(ap.parse_args().full)
    pd.set_option("display.width", 250)
    print(res["two_uniforms"].to_string(index=False))
