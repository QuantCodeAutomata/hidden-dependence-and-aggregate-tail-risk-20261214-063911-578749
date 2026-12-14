# Hidden Dependence and Aggregate Tail Risk — replication results

Paper: C. De Vecchi, M. Nendel, S. Vanduffel, "Hidden Dependence and Aggregate Tail Risk" (arXiv 2606.30193).

All experiments are fully synthetic (no market data, hence no data loader). Base seed 45; the credit-portfolio
rows use seed 45 + row index, 5 x 10^6 joint scenarios per row (Section 5.2), simulated with the nested binomial
scheme of Remark 24. Every number below is taken from the files in `results/` written by the final run.
Verdict rule: *reproduced* = within 10% of the paper's value (same sign) or inside Monte Carlo error of an identity;
*partially reproduced* / *not reproduced* otherwise.

## Experiment 1 — Construction and verification of (c, gamma)-hidden dependence (Prop. 6, Lemma 2, Lemma 4, Cor. 7, 9)

Files: `exp1_construction_checks.csv` (147 configurations: n in {2,3,5}, marginals Exp(1), U(0,1), Bernoulli(0.05),
reference copulas independence / Gaussian (rho = 0.3) / Clayton (theta = 2), tail copulas independence / comonotonic /
countermonotonic (n = 2 only), gamma in {0.9, 0.95, 0.99}, N = 10^6), `exp1_patchwork_copula.csv` (n = 2, 36 configurations).
The paper has no numerical results for this construction; targets are the population identities.

| Property | Result (max over all 147 configurations) | Verdict |
|---|---|---|
| Marginals of X equal mu_i (sup-distance of empirical cdfs, `marginal_gap`) | 2.1e-3 (mean 9.7e-4, i.e. O(N^-1/2)) | reproduced |
| Common gamma-tail event: X_i >= ess sup over A^c on A (`tail_event_violation`) | 0 violations; gap of ess sup to VaR^gamma(mu_i) <= 4.0e-4 | reproduced |
| Conditional copula identity (10) (`cond_copula_gap`) | 1.2e-3 | reproduced |
| Lemma 2 b), cdf gaps on A^c / A | 1.1e-3 / 2.3e-2 (A has only (1-gamma)N points) | reproduced |
| Lemma 2 c) and eq. (37), VaR gaps | 3.5e-3 (A^c), 0.12 (A, gamma = 0.99 exponential tail quantiles) | reproduced |
| Prop. 6: X_i >= Y_i on A, sample by sample (`prop6_frac_X_ge_Y_on_A_*`) | fraction 1.0 in all 147 configurations | reproduced |
| Cor. 7: f(X) >= f(Y) on A for sum and max; TVaR^gamma(f(X)) >= TVaR^gamma(f(Y)) | 147/147 (`cor7_sum_ok`, `cor7_max_ok`) | reproduced |
| Cor. 9: comonotonic tail attains sum_i TVaR^gamma(mu_i) (`cor9_rel_gap_sumTVaR`) | relative gap <= 6.1e-3 (mean 7.4e-4) | reproduced |
| Reference model strictly below the bound (non-comonotonic Y) (`reference_shortfall_vs_bound`) | shortfall 0.04 – 15.0, always > 0 | reproduced |
| Patchwork copula (12), n = 2 (`max_abs_gap_empirical_vs_eq12`) | <= 7.8e-4 | reproduced |

## Experiment 2 — Dependence-measure compatibility (Examples 18-20, Figure 1)

Files: `fig1_table.csv`, `fig1_pearson_bound.png`, `exp2_epsilon_min_gamma.csv`, `exp2_monte_carlo.csv` (54 configurations, N = 10^6).

Figure 1, bound (1-gamma)(1 + log(1-gamma)^2/gamma) for Exp(lambda) marginals:

| gamma | paper | reproduced | verdict |
|---|---|---|---|
| 0.2 | 1.00 | 0.99917 | reproduced |
| 0.4 | 0.99 | 0.99141 | reproduced |
| 0.6 | 0.96 | 0.95973 | reproduced |
| 0.8 | 0.85 | 0.84757 | reproduced |
| 1.0 | 0 | 0 | reproduced |

Monte Carlo layer: the exact expressions for Pearson (Example 18), Spearman (Example 19) and Kendall (Example 20) match the
simulated differences within 3.7e-3 (Pearson), 1.9e-3 (Spearman) and 1.1e-3 (Kendall). The bounds hold for all constructed models
up to Monte Carlo error (largest ratio of simulated difference to bound: 1.002, 1.015, 1.007) and are attained with a
comonotonic tail copula (Pearson/bound ratio 0.997–1.002 for exponential marginals). For the Bernoulli marginals both components default on A
(`both_default_on_A_frac` = 1) and the correlation change equals the closed form of Example 18 (i); the iff-condition on gamma is
tabulated in `exp2_epsilon_min_gamma.csv` (bisection and closed form coincide). Verdicts: Figure 1 reproduced; Examples 18-20 reproduced.

## Experiment 3 — Analytic Wasserstein bounds (Section 4.2, Examples 21-22, Figures 2-3)

Files: `exp3_general_vs_closed.csv`, `fig2_fig3_tables.csv`, `exp3_epsilon_min_gamma.csv`, `fig_wasserstein_bounds.png`, `exp3_monte_carlo.csv` (560 coupling checks).

- General bounds (16), (17) evaluated by quadrature coincide with the closed forms of Examples 21-22 (max abs. difference 3.0e-14 for W1, 5.0e-14 for W2^2); bound (17) is never above the cruder bound (18) (verified on the whole gamma grid) — reproduced.
- Figure 2 (W1, Exp(lambda), values of lambda*epsilon): 

| gamma | paper | reproduced | verdict |
|---|---|---|---|
| 0.2 | 1.00 | 0.99703 | reproduced |
| 0.4 | 0.97 | 0.97299 | reproduced |
| 0.6 | 0.89 | 0.89303 | reproduced |
| 0.8 | 0.68 | 0.68378 | reproduced |

- Figure 3 (W2, elementary bound with pi^2/3): 

| gamma | paper | reproduced | verdict |
|---|---|---|---|
| 0.2 | 2.05 | 2.0668 | reproduced (0.8%) |
| 0.4 | 1.8 | 1.8250 | reproduced (1.4%) |
| 0.6 | 1.5 | 1.5658 | reproduced (4.4%) |
| 0.8 | 1.2 | 1.2554 | reproduced (4.6%) |

  The paper's figure values are rounded coarsely; the stated bound formula gives the numbers above. The sharper bound with the exact Li_2(gamma) is also reported (`fig3_W2_exact_Li2_lambda_eps`: 1.406, 1.377, 1.311, 1.161).
- Monte Carlo coupling cost E|X - Y|^p under the coupling of Lemma 4 (iv), 560 configurations (uniform, exponential, Bernoulli(0.01), Bernoulli(0.05); n in {2, 10, 100}; reference independence / Gaussian; tail independence / comonotonic / countermonotonic (n = 2); gamma in {0.2, 0.4, 0.6, 0.8, 0.95}; p in {1, 2}): the cost/bound ratio lies in [0.982, 1.023] and the standardised excess (cost - bound)/s.e. has mean -0.04 and sd 1.04 (13 of 560 above 2, 1 above 3). The bound is therefore attained, not exceeded, within Monte Carlo error, for the coupling used in the derivation. The exact OT value for n = 2 (POT, 1500 points, 240 configurations) never exceeds the bound by more than the discretisation tolerance (ratio to the bound: mean 0.26, max 0.74). Verdict: reproduced (bound holds up to Monte Carlo error; it is attained by the coupling, so no violation is detectable).

## Experiment 4 — Exact Wasserstein distance between exchangeable Bernoulli laws; Remark 24 scheme (eq. (20))

Files: `exp4_lp.csv`, `exp4_coupling.csv`, `exp4_nesting.csv`, `exp4_benchmark.csv`.

- Transportation LP (POT) on count space vs eq. (20), n in {10, 15}: max abs. difference 5.2e-16 (8 configurations) — reproduced.
- Explicit coupling of the proof: no dominance violations; cost of the coupling equals the count-level cost |S_X - S_Y|/n exactly and agrees with eq. (20) within Monte Carlo error (largest difference 1.6e-4); count pmf gaps <= 1.7e-3 — reproduced.
- Nested scheme (n = 100, 4 configurations, 4 x 10^5 scenarios): the scenario-wise nesting holds in 100% of scenarios, E[both default] vs E[min(P_X, P_Y)] and E[exactly one] vs E|P_X - P_Y| agree to 3 decimals, and brute-force vs binomial shortcut W_p^p agree within 3.6e-4 — reproduced.
- Benchmark (20,000 scenarios): speed-up of the shortcut over per-obligor simulation 9.7x (n = 100), 40x (n = 500), 3589x (n = 50,000) (per-obligor times scaled up from a subsample) — reproduced (orders of magnitude for large n).

## Experiment 5 — Table 1 (W2 radii, gamma*, gamma_hidden)

File: `table1_radii_gamma.csv` (5 x 10^6 scenarios per nu).

| nu | epsilon (paper / ours) | gamma* (paper / ours) | gamma_hidden (paper / ours) | verdict |
|---|---|---|---|---|
| 3 | 0.105888 / 0.105888 | 0.99397 / 0.993968 | 0.99434 / 0.994337 | reproduced |
| 5 | 0.092686 / 0.092686 | 0.99536 / 0.995360 | 0.99567 / 0.995661 | reproduced |
| 10 | 0.073546 / 0.073546 | 0.99706 / 0.997057 | 0.99727 / 0.997268 | reproduced |
| 20 | 0.056070 / 0.056070 | 0.99828 / 0.998273 | 0.99842 / 0.998412 | reproduced |

Internal consistency: gamma_hidden = 1 - epsilon^2/(2(1-p)) holds to 6 decimals (`gamma_hidden_identity`); gamma* from eq. (33) equals the bisection solution of eq. (32) (`gamma_star_bisection`); gamma_hidden - gamma* in (1.4e-4, 3.7e-4) < 4e-4 for every row; epsilon decreases in nu. Seed sensitivity (`table_seed_sensitivity.csv`, nu = 20, eight base seeds 45-52): epsilon in [0.05595, 0.05612], gamma* in [0.998271, 0.998281], so the Monte Carlo error is about 1e-4 in epsilon and 5e-6 in gamma*.

## Experiment 6 — Table 2 (TVaR^{0.99})

Files: `table2_tvar.csv`, `table2_radius_sweep.csv`, `fig_tvar_radius_sweep.png`.

| nu | TVaR ref (paper / ours) | TVaR t (paper / ours) | worst case (paper / ours) | worst/ref (ours) | verdict |
|---|---|---|---|---|---|
| 3 | 31.7985 / 31.7985 | 150.4661 / 150.4661 | 312.1041 / 312.1041 | 9.82 | reproduced |
| 5 | 31.7615 / 31.7615 | 113.2292 / 113.2292 | 246.5297 / 246.5297 | 7.76 | reproduced |
| 10 | 31.7593 / 31.7593 | 76.5922 / 76.5922 | 166.9837 / 166.9837 | 5.26 | reproduced |
| 20 | 31.8748 / 31.8748 | 55.5834 / 55.5834 | 110.4697 / 110.4697 | 3.47 | reproduced |

The unrestricted bound is 500 (p = 1 - gamma); the worst case follows min{500, TVaR(S_Y) + 25000 epsilon^2}; epsilon^2 < critical radius (0.01873) in all rows, and the linear segment plus plateau are verified in the radius sweep. The paper's ratio of about 3.47 for nu = 20 is reproduced (3.466).

## Experiment 7 — Worst-case VaR^{0.999}, n = 500 (Theorem 27)

Files: `table_var_worst_case.csv`, `table_hidden_model_check.csv`.

- VaR^{0.999}(S_Y) = 41 (paper 41) in all rows; VaR^{0.999}(S_X) under t_20 = 76 (paper 76) — reproduced. For nu = 3, 5, 10 we obtain 212, 161, 108 (the paper gives no values).
- Worst-case VaR^{0.999} via (28) = 500 for all four radii; full-loss condition (29) holds in all rows (TVaR^{0.999}(S_Y) = 48.9, 48.5, 48.7, 49.1) — reproduced.
- Extremal hidden model (Gaussian copula off A, comonotonic tail on A): P(S = n) >= 1 - gamma_hidden > 0.001 in every row (0.0057, 0.0044, 0.0027, 0.0016), so VaR^{0.999} = 500; its W2^2 distance to the reference via eq. (20) is 0.01054, 0.00808, 0.00501, 0.00293, each at most epsilon^2 (0.01121, 0.00859, 0.00541, 0.00314); gamma_hidden < 0.999 in every row. A per-obligor simulation (n = 20, 4 x 10^5 scenarios) reproduces the marginal default frequency 0.00996 (target 0.01) — reproduced.
- Underestimation ratio 500/41 = 12.2 (> tenfold) — reproduced.

## Experiment 8 — Table 3 (n = 50,000, CRR Article 153 correlations)

File: `table3_large_portfolio.csv` (5 x 10^6 scenarios per row; the paper does not state the number).

| p | epsilon (paper / ours) | gamma* (paper / ours) | VaR Gauss (paper / ours) | ratio % (paper / ours, Vasicek) | verdict |
|---|---|---|---|---|---|
| 0.0075 | 0.045415 / 0.045445 | 0.99879 / 0.998788 | 6104 / 6105 | 821.85 / 821.84 | reproduced |
| 0.0100 | 0.050130 / 0.050228 | 0.99851 / 0.998496 | 7048 / 7053 | 712.90 / 712.90 | reproduced |
| 0.0125 | 0.054127 / 0.054241 | 0.99824 / 0.998226 | 7772 / 7785 | 643.04 / 643.04 | reproduced |

gamma* < 0.999 in all rows, so the worst-case VaR^{0.999} is 50,000. The correlations R(p) from the CRR formula equal the tabulated values (`rho_crr_formula`). The simulated Gaussian VaR is close to n times the asymptotic quantile (6084, 7014, 7776) with a finite-n difference of -0.4% to +0.5%. The simulated ratio 50,000 / VaR is 819.0%, 708.9%, 642.3%. The small differences in epsilon (0.07-0.2%) are of the order of the seed-to-seed variation seen in Experiment 5.

## Experiment 9 — Worst-case TVaR under W1 constraints (Theorem 25)

Files: `exp9_configs.csv` (540 rows: marginals U(0,1), Exp(1), Bernoulli(0.05); n in {2, 5, 10}; independence/Gaussian reference (rho = 0.5); gamma in {0.9, 0.95, 0.99}; N = 10^6), `exp9_two_uniforms.csv`, `fig_exp9_two_uniforms.png`.

- Extremal tail-swap construction: marginals preserved (max cdf gap 2.7e-3), componentwise dominance on A and reverse dominance off A hold (fraction 1.0), TVaR of the sum equals sum_i TVaR^gamma(Y_i), and the coupling cost equals the critical radius (ratio 1.0) — reproduced.
- Mixtures pi_theta: TVaR of the sum agrees with the linear formula min{sum TVaR, TVaR(S_Y) + n epsilon/(2(1-gamma))} with maximum relative deviation 0.84% (Monte Carlo error of tail means) — reproduced.
- Upper bound (25) on 216 random admissible couplings (random within-stratum shuffles and random comonotone tail couplings): none exceeds min{sum_i TVaR^gamma(Y_i), bound (25)} (max excess 0) — reproduced.
- Two independent uniforms: gamma = 0.99 gives TVaR^gamma(S_Y) = 1.905719 analytic (1.905353 sampled; paper ~1.90572), sum of TVaR = 1.99, critical radius 0.000843, slope 100; gamma = 0.9: 1.701858 / 0.019814 / slope 10; gamma = 0.95: 1.789181 / 0.008041 / slope 20. Mixture TVaR vs the min-formula: max deviation 8.2e-4 — reproduced.

## Deviations from the paper

- Choices the paper leaves open (illustrative, listed in `src/config.py`): marginal parameters, Gaussian equicorrelation 0.3 / 0.5, Clayton theta = 2, Bernoulli p = 0.05 for Experiments 1 and 9, Monte Carlo sizes (10^6 for Experiments 1-3 and 9), simulation grid for the thresholds of the conditional-copula check.
- Proposition 6 construction: on a finite sample, U is replaced by rank pseudo-observations rank/(N+1) and, on A, gamma + (1-gamma) F_i(U_i) by (N_c + rank within A)/(N+1) (N_c = |A^c|), with F_i the conditional cdf of U_i given A; this makes V >= U hold exactly and V_i uniform on A as in Lemma 4 (iv). The theory assumes an atomless space, so finite-sample checks hold up to discretisation error.
- Pearson bound of Example 18 (ii): the bound is attained for a comonotonic tail copula (cor(Z_i, Z_j) = 1). For a countermonotonic tail, cor(Z_i, Z_j) = 1 - pi^2/6 for exponential marginals (not -1), so the exponential-Pearson bound is sharp only on the positive side (Pearson/bound ratio 0.31–0.92 for countermonotonic tails).
- Exact OT check of Experiment 3 uses 1500 points per configuration (n = 2 only).
- Hidden-model brute-force check of Experiment 7 is done for n = 20 obligors (4 x 10^5 scenarios) instead of 500; the full-size model is evaluated at count level (P(S = n), W2 via eq. (20)).
- Seeds are not given in the paper; base seed 45 is used, with seed 45 + row index for the credit tables, so each row has its own simulation as in the paper. The paper does not state the number of simulations of Table 3; 5 x 10^6 was used. Table 1/2 values coincide with the paper to 4-6 digits; the seed-to-seed spread (Experiment 5) is of the order 1e-4 in epsilon, so agreement to this precision is consistent with identical simulation streams, which is not claimed to be guaranteed by the paper.
- Paper's data source: none (synthetic simulation); same here. No market data series differ in source.

## Not reproduced

- The comparison with the upper bound of Eckstein, Kupper and Pohl (Mathematical Finance 2020, Section 4.2) for two independent uniforms: that bound is not reproduced in this paper, so it was not recomputed.
- VaR values of the t-copula alternatives for nu = 3, 5, 10 (paper reports only nu = 20): computed, but no paper value to compare with.
