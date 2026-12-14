#!/usr/bin/env bash
set -e
python -m pytest
for m in exp1_construction exp2_dependence_measures exp3_wasserstein_bounds exp4_count_wasserstein \
         exp5_table1 exp6_table2 exp7_var exp8_table3 exp9_worst_case_tvar_w1; do
  python -m exp.$m --full
done
python -m exp.exp5_seed_sensitivity
