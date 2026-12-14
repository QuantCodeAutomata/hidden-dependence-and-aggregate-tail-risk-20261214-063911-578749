"""Monte Carlo seed sensitivity of the Table 1/2 quantities for nu = 20 (n = 500, 5e6 scenarios)."""

from __future__ import annotations

import pandas as pd

from src import config as cfg
from src.credit import calibrate_row
from src.reporting import save_table


def run() -> pd.DataFrame:
    rows = []
    for seed in cfg.SEED_SENSITIVITY_SEEDS:
        r = calibrate_row(cfg.CREDIT_N, cfg.CREDIT_P, cfg.CREDIT_RHO, cfg.SEED_SENSITIVITY_NU, cfg.CREDIT_M_RUN, seed)
        rows.append({"seed": seed, "epsilon": r["epsilon"], "gamma_star": r["gamma_star"],
                     "gamma_hidden": r["gamma_hidden"], "tvar_ref": r["tvar_Y"], "tvar_t": r["tvar_X"],
                     "tvar_worst_case": r["tvar_worst_case"], "var_ref": r["var_Y"], "var_t": r["var_X"]})
    df = pd.DataFrame(rows)
    save_table(df, "table_seed_sensitivity")
    summ = df.drop(columns="seed").agg(["mean", "std"])
    print(df.to_string(index=False)); print(summ.to_string())
    return df


if __name__ == "__main__":
    run()
