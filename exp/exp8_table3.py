"""Table 3: n = 50,000 obligors, CRR Article 153 correlations, t_20 alternative, Vasicek asymptotics."""

from __future__ import annotations

import argparse

import pandas as pd

from src import config as cfg
from src.credit import calibrate_row, crr_asset_correlation, vasicek_quantile
from src.reporting import save_table


def run(full: bool = False) -> pd.DataFrame:
    m = cfg.LARGE_M_PAPER if full else cfg.LARGE_M_RUN
    rows = []
    for j, (p, rho) in enumerate(zip(cfg.LARGE_P, cfg.LARGE_RHO)):
        r = calibrate_row(cfg.LARGE_N, p, rho, cfg.LARGE_NU, m, cfg.CREDIT_SEED_BASE + j, var_level=cfg.VAR_LEVEL)
        eps_p, gs_p, var_p, ratio_p = cfg.TABLE3_PAPER[p]
        q = vasicek_quantile(p, rho, cfg.VAR_LEVEL)
        assert r["gamma_star"] < cfg.VAR_LEVEL and r["var_worst_case"] == cfg.LARGE_N
        rows.append({
            "p": p, "rho": rho, "rho_crr_formula": crr_asset_correlation(p), "n_scenarios": m,
            "epsilon": r["epsilon"], "epsilon_paper": eps_p,
            "gamma_star": r["gamma_star"], "gamma_star_paper": gs_p,
            "var_gauss_sim": r["var_Y"], "var_gauss_paper": var_p,
            "var_gauss_asymptotic_n_times_q": cfg.LARGE_N * q,
            "var_worst_case": r["var_worst_case"],
            "ratio_asymptotic_pct": 100.0 / q, "ratio_paper_pct": 100.0 * ratio_p,
            "ratio_simulated_pct": 100.0 * cfg.LARGE_N / r["var_Y"],
        })
    df = pd.DataFrame(rows)
    save_table(df, "table3_large_portfolio")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's simulation count")
    print(run(ap.parse_args().full).T.to_string())
