"""Analytic 1- and 2-Wasserstein bounds for (c, gamma)-hidden dependence (Section 4.2, Examples 21-22, Figures 2-3)."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import ot  # POT: exact Wasserstein distance between discrete measures
import pandas as pd

from data.generate_synthetic import draw_event_uniform, make_rng, sample_copula
from src import bounds as bd
from src import config as cfg
from src import hidden_dependence as hd
from src.reporting import save_figure, save_table

FAMILIES = {"uniform(0,1)": ("uniform", {"a": 0.0, "b": 1.0}), "exp(1)": ("exp", {"lam": 1.0}),
            "bernoulli(0.01)": ("bernoulli", {"p": 0.01}), "bernoulli(0.05)": ("bernoulli", {"p": 0.05})}
CHUNK = 100_000  # rows per Monte Carlo chunk (bounds memory for n = 100)


def bound_tables() -> dict[str, pd.DataFrame]:
    """Closed forms vs general integral bounds (16)-(18) per family and gamma; Figures 2-3 tables; epsilon -> gamma."""
    rows = []
    for name, (fam, par) in FAMILIES.items():
        for g in np.round(np.arange(0.05, 1.0, 0.05), 2):
            w1_gen, w1_cl = bd.w1_bound_general(fam, g, **par), bd.w1_bound_closed(fam, g, **par)
            w2_gen, w2_cl = bd.w2sq_bound_general(fam, g, **par), bd.w2sq_bound_closed(fam, g, **par)
            rows.append({"marginal": name, "gamma": g, "W1_general": w1_gen, "W1_closed": w1_cl,
                         "W2sq_general_eq17": w2_gen, "W2sq_closed": w2_cl,
                         "W2sq_crude_eq18": bd.w2sq_bound_crude(fam, g, **par),
                         "W1_abs_diff": abs(w1_gen - w1_cl), "W2sq_abs_diff": abs(w2_gen - w2_cl)})
    gen = pd.DataFrame(rows)
    figs = pd.DataFrame([{
        "gamma": g,
        "fig2_W1_lambda_eps": bd.w1_bound_closed("exp", g) if g < 1 else 0.0,
        "fig2_paper": cfg.FIG2_PAPER[g],
        "fig3_W2_elementary_lambda_eps": float(np.sqrt(bd.w2sq_bound_closed("exp", g, elementary=True))) if g < 1 else 0.0,
        "fig3_W2_exact_Li2_lambda_eps": float(np.sqrt(bd.w2sq_bound_closed("exp", g))) if g < 1 else 0.0,
        "fig3_paper": cfg.FIG3_PAPER[g]} for g in cfg.FIG_GAMMAS])
    li = pd.DataFrame([{"Li2(1) - pi^2/6": bd.li2(1.0 - 1e-15) - np.pi ** 2 / 6.0}])
    inv = []
    for eps in (0.01, 0.05, 0.1, 0.25):
        for name, (fam, par) in FAMILIES.items():
            inv.append({"epsilon": eps, "marginal": name, "gamma_min_W1": bd.w1_min_gamma(fam, eps, **par),
                        "gamma_min_W2": bd.w2_min_gamma(fam, eps, **par)})
    return {"general_vs_closed": gen, "figs": figs, "li2": li, "eps_gamma": pd.DataFrame(inv)}


def coupling_cost(fam: str, par: dict, n: int, ref: str, tail: str, gamma: float, p: int, n_samples: int,
                  seed: int) -> dict:
    """E[((1/n) sum_i |X_i - Y_i|^p)] under the coupling of Lemma 4 (iv) (upper bound on W_p^p), with the
    sample-wise normalised cost, plus the maximum marginal CDF discrepancy of X."""
    rng = make_rng(seed)
    marg = [(fam, par)] * n
    total, total_sq, done, kg = 0.0, 0.0, 0, {"rho": cfg.EXP1_RHO, "theta": cfg.EXP1_CLAYTON_THETA}
    gap = 0.0
    while done < n_samples:
        m = min(CHUNK, n_samples - done)
        a = hd.tail_event(draw_event_uniform(m, rng), gamma)
        u, v = sample_copula(ref, m, n, rng, **kg), sample_copula(tail, m, n, rng, **kg)
        y, x = hd.reference_vector(marg, u), hd.hidden_vector(marg, a, u, v, gamma)
        per_sample = (np.abs(x - y) ** p).mean(axis=1)
        total += float(per_sample.sum())
        total_sq += float((per_sample ** 2).sum())
        if done == 0:
            gap = max(float(np.abs(np.mean(x[:, i, None] <= np.sort(x[:, i])[None, ::2000], axis=0)
                                   - np.mean(y[:, i, None] <= np.sort(x[:, i])[None, ::2000], axis=0)).max())
                      for i in range(min(n, 3)))
        done += m
    mean = total / n_samples
    std_err = float(np.sqrt(max(total_sq / n_samples - mean ** 2, 0.0) / n_samples))
    return {"cost": mean, "std_err": std_err, "marg_cdf_gap_vs_Y": gap}


def ot_check(fam: str, par: dict, ref: str, tail: str, gamma: float, p: int, m: int, seed: int) -> dict:
    """n = 2: exact W_p^p between the empirical clouds of X and Y (POT, ot.emd2) with the normalised cost
    ((|x1-y1|^p + |x2-y2|^p)/2); it cannot exceed the cost of the identity coupling of the construction."""
    rng = make_rng(seed)
    marg = [(fam, par)] * 2
    a = hd.tail_event(draw_event_uniform(m, rng), gamma)
    u, v = sample_copula(ref, m, 2, rng, rho=cfg.EXP1_RHO), sample_copula(tail, m, 2, rng)
    y, x = hd.reference_vector(marg, u), hd.hidden_vector(marg, a, u, v, gamma)
    cost = (np.abs(x[:, None, :] - y[None, :, :]) ** p).mean(axis=2)
    w = np.full(m, 1.0 / m)
    return {"ot_Wp_p": float(ot.emd2(w, w, cost)), "identity_coupling_cost": float(np.diag(cost).mean())}


def run(full: bool = False) -> dict[str, pd.DataFrame]:
    n_samples = cfg.EXP3_N_SAMPLES_PAPER if full else cfg.EXP3_N_SAMPLES_RUN
    tabs = bound_tables()
    for k, f in (("general_vs_closed", "exp3_general_vs_closed"), ("figs", "fig2_fig3_tables"),
                 ("eps_gamma", "exp3_epsilon_min_gamma")):
        save_table(tabs[k], f)
    _plot(tabs["general_vs_closed"])
    rows, seed = [], cfg.SEED + 30_000
    for name, (fam, par) in FAMILIES.items():
        for n in cfg.EXP3_DIMS:
            for ref in ("independence", "gaussian"):
                for tail in ("independence", "comonotonic") + (("countermonotonic",) if n == 2 else ()):
                    for g in cfg.EXP3_GAMMAS_MC:
                        for p in (1, 2):
                            seed += 1
                            ns = n_samples if n <= 10 else n_samples // 5
                            res = coupling_cost(fam, par, n, ref, tail, g, p, ns, seed)
                            bound = (bd.w1_bound_closed(fam, g, **par) if p == 1
                                     else bd.w2sq_bound_closed(fam, g, **par))
                            row = {"marginal": name, "n": n, "ref_copula": ref, "tail_copula": tail, "gamma": g,
                                   "p": p, "N": ns, "coupling_cost": res["cost"], "bound_Wp_p": bound,
                                   "cost_over_bound": res["cost"] / bound if bound > 0 else np.nan,
                                   "marg_cdf_gap_vs_Y": res["marg_cdf_gap_vs_Y"],
                                   "cost_std_err": res["std_err"],
                                   "z_cost_minus_bound": (res["cost"] - bound) / res["std_err"]}
                            if n == 2:
                                o = ot_check(fam, par, ref, tail, g, p, cfg.EXP3_OT_N_SAMPLES, seed)
                                row.update(o)
                            rows.append(row)
        print(f"{name} done", flush=True)
    mc = pd.DataFrame(rows)
    save_table(mc, "exp3_monte_carlo")
    return {**tabs, "mc": mc}


def _plot(gen: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name in ("exp(1)", "uniform(0,1)"):
        d = gen[gen.marginal == name]
        ax[0].plot(d.gamma, d.W1_closed, label=f"{name} W1 bound")
    ax[0].set_xlabel(r"$\gamma$"); ax[0].set_ylabel("bound"); ax[0].set_title("Example 21: W1 bounds"); ax[0].legend()
    d = gen[gen.marginal == "exp(1)"]
    ax[1].plot(d.gamma, np.sqrt(d.W2sq_general_eq17), label="eq. (17)")
    ax[1].plot(d.gamma, np.sqrt(d.W2sq_crude_eq18), label="eq. (18)")
    ax[1].set_xlabel(r"$\gamma$"); ax[1].set_ylabel(r"$W_2$ bound ($\lambda=1$)")
    ax[1].set_title("Exp(1): sharper (17) vs cruder (18)"); ax[1].legend()
    save_figure(fig, "fig_wasserstein_bounds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's Monte Carlo size")
    out = run(ap.parse_args().full)
    print(out["figs"].to_string(index=False))
    print(out["mc"].cost_over_bound.max())
