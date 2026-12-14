"""Construction and verification of (c, gamma)-hidden dependence (Lemma 4, Proposition 6, Corollaries 7 and 9)."""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from data.generate_synthetic import draw_event_uniform, make_rng, sample_copula
from src import config as cfg
from src import hidden_dependence as hd
from src import marginals as mg
from src.copulas import copula_cdf
from src.reporting import save_table
from src.risk import tvar, var_left
from src.tvar_worst_case import top_set


def _marginal_gap(x: np.ndarray, marg: hd.Marginals) -> float:
    """Largest Kolmogorov distance (continuous marginals) or mean gap (Bernoulli) between X_i and mu_i."""
    gaps = []
    for i, (fam, par) in enumerate(marg):
        if fam == "bernoulli":
            gaps.append(abs(x[:, i].mean() - par["p"]))
        else:
            xs = np.sort(x[:, i])
            f = mg.cdf(fam, xs, **par)
            k = np.arange(1, xs.size + 1) / xs.size
            gaps.append(max(np.abs(k - f).max(), np.abs(k - 1.0 / xs.size - f).max()))
    return float(max(gaps))


def _thresholds(marg: hd.Marginals, gamma: float, n_rows: int, rng: np.random.Generator) -> np.ndarray:
    levels = rng.random((n_rows, len(marg)))
    return np.column_stack([mg.ppf(f, gamma * levels[:, i], **p) for i, (f, p) in enumerate(marg)])


def run_config(n: int, fam: str, ref: str, tail: str, gamma: float, n_samples: int, seed: int) -> dict:
    rng = make_rng(seed)
    marg = [cfg.EXP1_MARGINALS[fam][0]] * n
    kw = {"rho": cfg.EXP1_RHO, "theta": cfg.EXP1_CLAYTON_THETA}
    w = draw_event_uniform(n_samples, rng)
    a_mask = hd.tail_event(w, gamma)
    u = sample_copula(ref, n_samples, n, rng, **kw)
    v = sample_copula(tail, n_samples, n, rng, **kw)
    y_ref = hd.reference_vector(marg, u)
    x = hd.hidden_vector(marg, a_mask, u, v, gamma)

    te = hd.tail_event_check(x, a_mask, marg, gamma)
    c_fn = lambda w: copula_cdf(ref, w, **kw)
    thr = _thresholds(marg, gamma, cfg.EXP1_N_THRESHOLDS, rng)
    z = x.sum(axis=1)
    grid = np.quantile(z, np.linspace(0.01, 0.99, 99))
    l2 = hd.lemma2_gaps(z, a_mask, gamma, grid, np.array(cfg.EXP1_ALPHAS_VAR))
    alphas = np.array(cfg.EXP1_ALPHAS_VAR) * gamma
    eq37 = max(abs(var_left(z, a) - var_left(z[~a_mask], a / gamma)) for a in alphas)

    u_c = sample_copula(ref, n_samples, n, rng, **kw)
    y_grid = hd.apply_ppf(marg, (u.argsort(axis=0).argsort(axis=0) + 1.0) / (n_samples + 1.0))
    dom = {}
    for name, f in (("sum", lambda m: m.sum(axis=1)), ("max", lambda m: m.max(axis=1))):
        a_f = top_set(f(y_grid), gamma, rng)  # A: gamma-tail event of f(Y), as required by Corollary 7
        y_d, x_d = hd.dominance_vector(marg, a_f, u, u_c, gamma)
        dom[name] = {"frac": float((x_d[a_f] >= y_d[a_f] - cfg.EXP1_TOL).all(axis=1).mean()),
                     "f_frac": float((f(x_d)[a_f] >= f(y_d)[a_f] - cfg.EXP1_TOL).mean()),
                     "marg_gap": _marginal_gap(x_d, marg),
                     "tvar_x": tvar(f(x_d), gamma), "tvar_y": tvar(f(y_d), gamma)}
    sum_tvar_mu = n * mg.tvar_analytic(fam, gamma, **marg[0][1])
    out = {
        "n": n, "marginal": fam, "ref_copula": ref, "tail_copula": tail, "gamma": gamma, "N": n_samples,
        "marginal_gap": _marginal_gap(x, marg),
        "ess_sup_gap_to_VaR": float(np.max(np.abs(te["ess_sup_Ac"] - te["var_gamma_mu"]))),
        "tail_event_violation": float(np.max(np.maximum(te["ess_sup_Ac"] - te["min_on_A"], 0.0))),
        "cond_copula_gap": hd.conditional_copula_gap(x, a_mask, c_fn, thr),
        "lemma2_cdf_gap_Ac": l2["cdf_gap_Ac"], "lemma2_cdf_gap_A": l2["cdf_gap_A"],
        "lemma2_var_gap_Ac": l2["var_gap_Ac"], "lemma2_var_gap_A": l2["var_gap_A"],
        "eq37_gap": float(eq37),
        "prop6_frac_X_ge_Y_on_A_sum": dom["sum"]["frac"], "prop6_frac_X_ge_Y_on_A_max": dom["max"]["frac"],
        "cor7_frac_fX_ge_fY_on_A_sum": dom["sum"]["f_frac"], "cor7_frac_fX_ge_fY_on_A_max": dom["max"]["f_frac"],
        "prop6_marginal_gap": max(dom["sum"]["marg_gap"], dom["max"]["marg_gap"]),
        "sum_TVaR_mu": sum_tvar_mu,
        "cor7_TVaR_sum_Y": dom["sum"]["tvar_y"], "cor7_TVaR_sum_X": dom["sum"]["tvar_x"],
        "cor7_TVaR_max_Y": dom["max"]["tvar_y"], "cor7_TVaR_max_X": dom["max"]["tvar_x"],
        "hidden_TVaR_sum_Y": tvar(y_ref.sum(axis=1), gamma), "hidden_TVaR_sum_X": tvar(z, gamma),
        "hidden_TVaR_max_Y": tvar(y_ref.max(axis=1), gamma), "hidden_TVaR_max_X": tvar(x.max(axis=1), gamma),
    }
    out["cor7_sum_ok"] = bool(out["cor7_TVaR_sum_X"] >= out["cor7_TVaR_sum_Y"] - 1e-9)
    out["cor7_max_ok"] = bool(out["cor7_TVaR_max_X"] >= out["cor7_TVaR_max_Y"] - 1e-9)
    out["cor9_rel_gap_sumTVaR"] = float(abs(out["hidden_TVaR_sum_X"] - sum_tvar_mu) / sum_tvar_mu)
    out["reference_shortfall_vs_bound"] = float(sum_tvar_mu - out["hidden_TVaR_sum_Y"])
    return out


def patchwork_check(fam: str, ref: str, tail: str, gamma: float, n_samples: int, seed: int) -> dict:
    """n = 2: empirical copula of X versus eq. (12) on a grid of [0,1]^2 (continuous marginals)."""
    rng = make_rng(seed)
    marg = [cfg.EXP1_MARGINALS[fam][0]] * 2
    kw = {"rho": cfg.EXP1_RHO, "theta": cfg.EXP1_CLAYTON_THETA}
    a_mask = hd.tail_event(draw_event_uniform(n_samples, rng), gamma)
    x = hd.hidden_vector(marg, a_mask, sample_copula(ref, n_samples, 2, rng, **kw),
                         sample_copula(tail, n_samples, 2, rng, **kw), gamma)
    g = np.linspace(0.05, 0.95, 10)
    pts = np.array(list(itertools.product(g, g)))
    pts = np.vstack([pts, np.array(list(itertools.product([gamma - 0.02, gamma + 0.01, 0.5 * (1 + gamma)], repeat=2)))])
    emp = hd.empirical_copula_cdf(x, pts)
    th = hd.patchwork_copula_cdf(lambda w: copula_cdf(ref, w, **kw), lambda w: copula_cdf(tail, w, **kw), pts, gamma)
    return {"marginal": fam, "ref_copula": ref, "tail_copula": tail, "gamma": gamma,
            "max_abs_gap_empirical_vs_eq12": float(np.abs(emp - th).max())}


def run(full: bool = False) -> pd.DataFrame:
    n_samples = cfg.EXP1_N_SAMPLES_PAPER if full else cfg.EXP1_N_SAMPLES_RUN
    rows, t0, seed = [], time.time(), cfg.SEED
    for n, fam, ref, gamma in itertools.product(cfg.EXP1_DIMS, cfg.EXP1_MARGINALS, cfg.EXP1_REF_COPULAS, cfg.GAMMAS_DEMO):
        if fam == "bernoulli" and gamma <= 1.0 - cfg.EXP1_BERNOULLI_P:
            continue  # tail values equal 1 only if gamma > 1 - p
        for tail in cfg.EXP1_TAIL_COPULAS:
            if tail == "countermonotonic" and n != 2:
                continue
            seed += 1
            rows.append(run_config(n, fam, ref, tail, gamma, n_samples, seed))
        print(f"n={n} {fam} {ref} gamma={gamma} done ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    save_table(df, "exp1_construction_checks")
    pw = pd.DataFrame([patchwork_check(f, r, t, g, n_samples, cfg.SEED + 5000 + k)
                       for k, (f, r, t, g) in enumerate(itertools.product(["exp", "uniform"], cfg.EXP1_REF_COPULAS,
                                                                           cfg.EXP1_TAIL_COPULAS, [0.9, 0.99]))])
    save_table(pw, "exp1_patchwork_copula")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's Monte Carlo size")
    d = run(ap.parse_args().full)
    num = d.select_dtypes("number").drop(columns=["n", "gamma", "N"])
    print(num.abs().max().to_string())
    print(d[[c for c in d if c.endswith("_ok")]].all().to_string())
