# Hidden Dependence and Aggregate Tail Risk

Replication of C. De Vecchi, M. Nendel, S. Vanduffel, "Hidden Dependence and Aggregate Tail Risk" (arXiv 2606.30193).

The code builds (c, gamma)-hidden dependence models (Section 3), evaluates the dependence-measure, Wasserstein and
worst-case TVaR/VaR results of Sections 4-5 (Examples 18-22, Theorems 25 and 27, Corollary 26), and reproduces Tables 1-3
for the Bernoulli credit portfolio (Gaussian reference vs Student-t copulas). All experiments are synthetic; no market data
or API keys are needed. Findings, comparison with the paper, deviations and omissions are in `results/RESULTS.md`.

## Layout
- `src/` library modules (`config.py` holds all parameters); `data/generate_synthetic.py` simulates default counts (Remark 24);
- `exp/` experiment scripts; `tests/` pytest suite; `results/` aggregate tables, figures and `RESULTS.md`.

## Usage
```
pip install -r requirements.txt
python -m pytest
python -m exp.exp1_construction      # Experiment 1 (about 35 min)
python -m exp.exp2_dependence_measures
python -m exp.exp3_wasserstein_bounds
python -m exp.exp4_count_wasserstein
python -m exp.exp5_table1            # Table 1 (5e6 scenarios per nu)
python -m exp.exp6_table2            # Table 2
python -m exp.exp7_var               # Section 5.2 VaR
python -m exp.exp8_table3            # Table 3
python -m exp.exp9_worst_case_tvar_w1
python -m exp.exp5_seed_sensitivity  # seed variation of Table 1 (nu = 20)
```
`reproduce.sh` runs the tests and all experiments. Each experiment accepts `--full` to use the paper's configuration
(identical to the executed one in the current settings).
