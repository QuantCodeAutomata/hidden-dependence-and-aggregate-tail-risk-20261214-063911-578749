"""Dependence-measure compatibility of hidden dependence: Examples 18-20 and Figure 1 (Section 4.1)."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.generate_synthetic import draw_event_uniform, make_rng, sample_copula
from src import bounds as bd
from src import config as cfg
from src import hidden_dependence as hd
from src.copulas import kendall_tau_copula, spearman_rho_copula
from src.reporting import save_figure, save_table

TAIL_SP = {"comonotonic": 1.0, "countermonotonic": -1.0, "independence": 0.0}  # sp = tau of the tail copulas
REF_LABELS = [("independence", 0.0)] + [("gaussian", r) for r in cfg.EXP2_GAUSS_RHO]


def analytic_tables() -> dict[str, pd.DataFrame]:
    """Figure 1 table, epsilon -> minimal gamma maps (Examples 18-20), Bernoulli iff condition."""
    fig1 = pd.DataFrame([{"gamma": g, "lambda_x_epsilon": bd.exp_pearson_bound(g),
                          "paper": cfg.FIG1_PAPER[g]} for g in cfg.FIG_GAMMAS])
    rows = []
    for eps in cfg.EXP2_EPSILONS:
        for p in cfg.EXP2_BERNOULLI_P:
            g = bd.bernoulli_pearson_min_gamma(p, eps)
            rows.append({"measure": "pearson_bernoulli", "param": f"p={p}", "epsilon": eps, "min_gamma_sufficient": g,
                         "min_gamma_bisection": bd.min_gamma_bisection(
                             lambda x, p=p: bd.bernoulli_pearson_diff(p, x) if x > 1 - p else np.inf, eps)})
        rows.append({"measure": "pearson_exponential", "param": "lambda*eps", "epsilon": eps,
                     "min_gamma_sufficient": bd.min_gamma_bisection(bd.exp_pearson_bound, eps),
                     "min_gamma_bisection": bd.min_gamma_bisection(bd.exp_pearson_bound, eps)})
        for sp in (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75):
            g = bd.spearman_min_gamma(sp, eps)
            rows.append({"measure": "spearman", "param": f"sp(c)={sp}", "epsilon": eps, "min_gamma_sufficient": g,
                         "min_gamma_bisection": bd.min_gamma_bisection(lambda x, sp=sp: bd.spearman_bound(x, sp), eps)})
        for tau in (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75):
            g = bd.kendall_min_gamma(tau, eps)
            rows.append({"measure": "kendall", "param": f"tau(c)={tau}", "epsilon": eps, "min_gamma_sufficient": g,
                         "min_gamma_bisection": bd.min_gamma_bisection(lambda x, t=tau: bd.kendall_bound(x, t), eps)})
    return {"fig1": fig1, "eps_gamma": pd.DataFrame(rows)}


def plot_fig1() -> None:
    g = np.linspace(0.01, 1.0, 400)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(g, [bd.exp_pearson_bound(x) for x in g], label=r"$(1-\gamma)(1+\log(1-\gamma)^2/\gamma)$")
    ax.scatter(cfg.FIG_GAMMAS, [cfg.FIG1_PAPER[x] for x in cfg.FIG_GAMMAS], c="r", zorder=3, label="paper table")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel("correlation bound")
    ax.set_title("Figure 1: Pearson bound, exponential marginals")
    ax.legend()
    save_figure(fig, "fig1_pearson_bound")


def _stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    return {"pearson": stats.pearsonr(x[:, 0], x[:, 1])[0], "spearman": stats.spearmanr(x[:, 0], x[:, 1])[0],
            "kendall": stats.kendalltau(x[:, 0], x[:, 1])[0]}


def mc_config(marg_name: str, ref: str, rho: float, tail: str, gamma: float, n: int, seed: int) -> dict:
    rng = make_rng(seed)
    marg = [("exp", {"lam": 1.0})] * 2 if marg_name == "exp" else [("bernoulli", {"p": float(marg_name[1:])})] * 2
    a = hd.tail_event(draw_event_uniform(n, rng), gamma)
    u = sample_copula(ref, n, 2, rng, rho=rho)
    v = sample_copula(tail, n, 2, rng)
    y, x = hd.reference_vector(marg, u), hd.hidden_vector(marg, a, u, v, gamma)
    sx, sy = _stats(x, y), _stats(y, y)
    out = {"marginal": marg_name, "ref_copula": ref, "rho": rho, "tail_copula": tail, "gamma": gamma, "N": n}
    for k in ("pearson", "spearman", "kendall"):
        out[f"{k}_X"], out[f"{k}_Y"], out[f"{k}_abs_diff"] = sx[k], sy[k], abs(sx[k] - sy[k])
    if marg_name == "exp":
        if ref == "independence":
            z = hd.apply_ppf(marg, v)
            out["pearson_exact"] = bd.exp_pearson_diff(gamma, stats.pearsonr(z[:, 0], z[:, 1])[0])
            out["pearson_bound"] = bd.exp_pearson_bound(gamma)
        sp_c = spearman_rho_copula(ref, rho=rho)
        tau_c = kendall_tau_copula(ref, rho=rho)
        out["spearman_exact"] = bd.spearman_diff(gamma, sp_c, TAIL_SP[tail])
        out["spearman_bound"] = bd.spearman_bound(gamma, sp_c)
        out["kendall_exact"] = bd.kendall_diff(gamma, tau_c, TAIL_SP[tail])
        out["kendall_bound"] = bd.kendall_bound(gamma, tau_c)
    else:
        p = float(marg_name[1:])
        out["pearson_exact"] = bd.bernoulli_pearson_diff(p, gamma) if ref == "independence" else np.nan
        out["both_default_on_A_frac"] = float((x[a] == 1).all(axis=1).mean())
    return out


def run(full: bool = False) -> dict[str, pd.DataFrame]:
    n = cfg.EXP2_N_SAMPLES_PAPER if full else cfg.EXP2_N_SAMPLES_RUN
    tabs = analytic_tables()
    save_table(tabs["fig1"], "fig1_table")
    save_table(tabs["eps_gamma"], "exp2_epsilon_min_gamma")
    plot_fig1()
    rows, seed = [], cfg.SEED + 20_000
    for ref, rho in REF_LABELS:
        for tail in cfg.EXP2_TAILS:
            for gamma in cfg.EXP2_GAMMAS_MC:
                seed += 1
                rows.append(mc_config("exp", ref, rho, tail, gamma, n, seed))
    for p in cfg.EXP2_BERNOULLI_P:
        for gamma in [g for g in cfg.EXP2_GAMMAS_MC if g > 1 - p]:
            for tail in cfg.EXP2_TAILS:
                seed += 1
                rows.append(mc_config(f"b{p}", "independence", 0.0, tail, gamma, n, seed))
    mc = pd.DataFrame(rows)
    save_table(mc, "exp2_monte_carlo")
    return {**tabs, "mc": mc}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's Monte Carlo size")
    out = run(ap.parse_args().full)
    print(out["fig1"].to_string(index=False))
