"""Worst-case VaR^{0.999} for the 500-loan portfolio (Theorem 27) and the extremal hidden-dependence model."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config as cfg
from src import wasserstein_counts as wc
from src.credit import calibrate_row, hidden_model_count_cdf, hidden_model_indicators
from src.reporting import save_table
from src.risk import count_var


def run(full: bool = False) -> pd.DataFrame:
    m = cfg.CREDIT_M_PAPER if full else cfg.CREDIT_M_RUN
    rows = []
    for j, nu in enumerate(cfg.CREDIT_NUS):
        r = calibrate_row(cfg.CREDIT_N, cfg.CREDIT_P, cfg.CREDIT_RHO, nu, m, cfg.CREDIT_SEED_BASE + j,
                          var_level=cfg.VAR_LEVEL)
        f_h = hidden_model_count_cdf(cfg.CREDIT_N, cfg.CREDIT_P, cfg.CREDIT_RHO, r["gamma_hidden"], m,
                                     cfg.CREDIT_SEED_BASE + 100 + j)
        eps_sq_hidden = wc.wasserstein_p_power(f_h, r["F_Y"])
        p_full_loss = 1.0 - f_h[-2]
        assert r["gamma_hidden"] < cfg.VAR_LEVEL
        rows.append({
            "nu": nu, "n_scenarios": m, "epsilon_sq": r["epsilon_sq"],
            "var_ref": r["var_Y"], "var_t": r["var_X"], "var_worst_case": r["var_worst_case"],
            "full_loss_condition_29": r["full_loss_condition"], "tvar_0999_ref": r["var_tvar_Y"],
            "gamma_hidden": r["gamma_hidden"], "gamma_star": r["gamma_star"],
            "hidden_var": count_var(f_h, cfg.VAR_LEVEL), "hidden_P_S_eq_n": p_full_loss,
            "hidden_P_S_eq_n_exceeds_1_minus_alpha": bool(p_full_loss > 1 - cfg.VAR_LEVEL),
            "hidden_W2sq": eps_sq_hidden, "hidden_W2sq_within_radius": bool(eps_sq_hidden <= r["epsilon_sq"] * 1.001),
            "underestimation_ratio": r["var_worst_case"] / r["var_Y"],
        })
    df = pd.DataFrame(rows)

    n_c = cfg.EXP7_HIDDEN_CHECK_N
    gh = float(df["gamma_hidden"].iloc[-1])
    x = hidden_model_indicators(n_c, cfg.CREDIT_P, cfg.CREDIT_RHO, gh, cfg.EXP7_HIDDEN_CHECK_SCENARIOS, cfg.SEED)
    f_cnt = hidden_model_count_cdf(n_c, cfg.CREDIT_P, cfg.CREDIT_RHO, gh, cfg.EXP7_HIDDEN_CHECK_SCENARIOS, cfg.SEED + 1)
    emp = np.cumsum(np.bincount(x.sum(axis=1), minlength=n_c + 1)) / x.shape[0]
    check = pd.DataFrame([{"n": n_c, "marginal_default_freq": x.mean(), "target_p": cfg.CREDIT_P,
                           "max_abs_cdf_gap_indicator_vs_count_shortcut": np.abs(emp - f_cnt).max()}])
    save_table(df, "table_var_worst_case")
    save_table(check, "table_hidden_model_check")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's simulation count")
    print(run(ap.parse_args().full).T.to_string())
    print(pd.read_csv("results/table_hidden_model_check.csv").to_string(index=False))
