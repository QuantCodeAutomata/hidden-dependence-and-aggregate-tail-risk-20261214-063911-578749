"""Table 2: TVaR^{0.99} of the Gaussian reference, the t_nu alternative and the exact worst case
over the W2 ball (Corollary 26), plus the radius sweep of Theorem 25."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config as cfg
from src.credit import calibrate_row
from src.reporting import save_figure, save_table, plt
from src.wasserstein_counts import worst_case_tvar


def run(full: bool = False) -> pd.DataFrame:
    m = cfg.CREDIT_M_PAPER if full else cfg.CREDIT_M_RUN
    rows, sweeps = [], {}
    for j, nu in enumerate(cfg.CREDIT_NUS):
        r = calibrate_row(cfg.CREDIT_N, cfg.CREDIT_P, cfg.CREDIT_RHO, nu, m, cfg.CREDIT_SEED_BASE + j,
                          tvar_level=cfg.TVAR_LEVEL)
        ty_p, tx_p, wc_p = cfg.TABLE2_PAPER[nu]
        crit = r["critical_radius_tvar"]
        assert r["epsilon_sq"] < crit, "calibrated radius must lie below the critical radius"
        rows.append({
            "nu": nu, "n_scenarios": m,
            "tvar_ref": r["tvar_Y"], "tvar_ref_paper": ty_p,
            "tvar_t": r["tvar_X"], "tvar_t_paper": tx_p,
            "tvar_worst_case": r["tvar_worst_case"], "tvar_worst_case_paper": wc_p,
            "unrestricted_bound": r["tvar_unrestricted"],
            "epsilon_sq": r["epsilon_sq"], "critical_radius": crit,
            "ratio_worst_over_ref": r["tvar_worst_case"] / r["tvar_Y"],
            "ratio_t_over_ref": r["tvar_X"] / r["tvar_Y"],
        })
        sweeps[nu] = r["F_Y"]
    df = pd.DataFrame(rows)
    save_table(df, "table2_tvar")

    sweep_rows = []
    fig, ax = plt.subplots(figsize=(6, 4))
    for nu, f_y in sweeps.items():
        crit = worst_case_tvar(f_y, cfg.CREDIT_P, cfg.TVAR_LEVEL, 0.0)["critical_radius"]
        grid = np.linspace(0.0, 1.5 * crit, 31)
        vals = np.array([worst_case_tvar(f_y, cfg.CREDIT_P, cfg.TVAR_LEVEL, e)["worst_case"] for e in grid])
        base = vals[0]
        lin = base + cfg.CREDIT_N * grid / (2 * (1 - cfg.TVAR_LEVEL))
        assert np.allclose(vals, np.minimum(cfg.CREDIT_N, lin))
        sweep_rows.append({"nu": nu, "critical_radius": crit, "slope": cfg.CREDIT_N / (2 * (1 - cfg.TVAR_LEVEL)),
                           "plateau": vals.max(), "plateau_reached_at_critical": bool(np.isclose(vals[20], vals.max()))})
        ax.plot(grid, vals, label=f"reference of row nu={nu}")
    ax.set_xlabel(r"radius $\epsilon_1 = \epsilon^2$ (W$_1$ scale)")
    ax.set_ylabel(r"worst-case TVaR$^{0.99}$")
    ax.set_title("Worst-case TVaR vs radius (Theorem 25 / Corollary 26)")
    ax.legend()
    save_figure(fig, "fig_tvar_radius_sweep")
    save_table(pd.DataFrame(sweep_rows), "table2_radius_sweep")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper's simulation count")
    print(run(ap.parse_args().full).to_string(index=False))
