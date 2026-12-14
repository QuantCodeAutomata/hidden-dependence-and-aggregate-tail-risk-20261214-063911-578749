"""Table 1: W2 radii of t_nu alternatives, gamma_hidden (eq. (21)) and gamma* (eq. (33)), n = 500."""

from __future__ import annotations

import argparse

import pandas as pd

from src import config as cfg
from src.credit import calibrate_row
from src.reporting import save_table


def run(full: bool = False) -> pd.DataFrame:
    m = cfg.CREDIT_M_PAPER if full else cfg.CREDIT_M_RUN
    rows = []
    for j, nu in enumerate(cfg.CREDIT_NUS):
        r = calibrate_row(cfg.CREDIT_N, cfg.CREDIT_P, cfg.CREDIT_RHO, nu, m, cfg.CREDIT_SEED_BASE + j)
        eps_p, gs_p, gh_p = cfg.TABLE1_PAPER[nu]
        rows.append({
            "nu": nu, "n_scenarios": m, "epsilon": r["epsilon"], "epsilon_paper": eps_p,
            "gamma_star": r["gamma_star"], "gamma_star_paper": gs_p,
            "gamma_star_bisection": r["gamma_star_bisection"],
            "gamma_hidden": r["gamma_hidden"], "gamma_hidden_paper": gh_p,
            "gamma_hidden_identity": 1.0 - r["epsilon_sq"] / (2.0 * (1.0 - cfg.CREDIT_P)),
            "hidden_minus_star": r["gamma_hidden"] - r["gamma_star"],
        })
    df = pd.DataFrame(rows)
    assert (df["epsilon"].diff().dropna() < 0).all(), "epsilon must decrease in nu"
    save_table(df, "table1_radii_gamma")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's simulation count")
    print(run(ap.parse_args().full).to_string(index=False))
