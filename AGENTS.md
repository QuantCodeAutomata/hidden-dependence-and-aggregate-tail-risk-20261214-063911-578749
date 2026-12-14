# Guide for coding agents

Implements the replication of De Vecchi, Nendel, Vanduffel, "Hidden Dependence and Aggregate Tail Risk" (arXiv 2606.30193):
(c, gamma)-hidden dependence, dependence-measure and Wasserstein bounds, worst-case TVaR/VaR, and the Bernoulli
credit-portfolio Tables 1-3. All data are synthetic.

## Layout
- `src/` flat library modules; `src/config.py` holds every experiment parameter (paper value and executed value side by side).
- `data/generate_synthetic.py` default-count simulation (Remark 24 scheme); no market data is used, so there is no data loader.
- `exp/` one script per experiment (`exp1_construction` ... `exp9_worst_case_tvar_w1`, plus `exp5_seed_sensitivity`).
- `tests/` pytest suite; `results/` aggregate CSV tables, static PNG figures and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest` (all tests are synthetic; `python -m pytest -m "not market_data"` is equivalent, there are no market-data tests)
- Experiments: `python -m exp.<name>`; add `--full` for the paper configuration (currently identical to the executed one). `./reproduce.sh` runs everything.

## Conventions
- Parameters only in `src/config.py`; seeds derive from `SEED = 45` (credit rows use seed + row index).
- Never commit time series, `.html` plots or caches; results hold aggregate tables and static images only.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
