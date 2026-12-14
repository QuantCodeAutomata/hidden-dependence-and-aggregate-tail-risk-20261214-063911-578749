"""All experiment parameters (module-level variables). Paper values and executed values are
kept side by side where they differ."""

# ---------------------------------------------------------------- common
SEED = 45  # base random seed (not specified in the paper; the authors' published code uses base seed 45)
GAMMAS_DEMO = [0.9, 0.95, 0.99]  # tail levels gamma for the construction checks (Section 3)
FIG_GAMMAS = [0.2, 0.4, 0.6, 0.8, 1.0]  # gamma values in the tables of Figures 1-3

# ---------------------------------------------------------------- exp_1 (Section 3, Prop. 6, Cor. 7, 9)
EXP1_N_SAMPLES_PAPER = 1_000_000  # Monte Carlo sample size N (>= 10^6 suggested)
EXP1_N_SAMPLES_RUN = 1_000_000  # executed sample size
EXP1_DIMS = [2, 3, 5]  # portfolio dimensions n
EXP1_RHO = 0.3  # Gaussian reference equicorrelation (illustrative, not specified in the paper)
EXP1_CLAYTON_THETA = 2.0  # Clayton parameter (illustrative, not specified in the paper)
EXP1_BERNOULLI_P = 0.05  # Bernoulli marginal parameter (illustrative; requires gamma > 1 - p)
EXP1_TOL = 1e-9  # tolerance for sample-wise inequalities

# ---------------------------------------------------------------- exp_2 (Section 4.1, Examples 18-20, Fig. 1)
EXP2_N_SAMPLES_PAPER = 1_000_000  # Monte Carlo sample size
EXP2_N_SAMPLES_RUN = 1_000_000  # executed sample size
EXP2_BERNOULLI_P = [0.01, 0.05, 0.1]  # Bernoulli success probabilities (illustrative)
EXP2_GAUSS_RHO = [0.1, 0.5]  # Gaussian reference correlations (illustrative)
EXP2_EPSILONS = [0.01, 0.05, 0.1, 0.25]  # tolerances epsilon for the epsilon -> minimal gamma maps
EXP2_GAMMAS_MC = [0.6, 0.8, 0.9, 0.95, 0.99]  # gamma values for the Monte Carlo layer

# ---------------------------------------------------------------- exp_3 (Section 4.2, Examples 21-22, Figs 2-3)
EXP3_N_SAMPLES_PAPER = 1_000_000  # Monte Carlo sample size
EXP3_N_SAMPLES_RUN = 1_000_000  # executed sample size
EXP3_DIMS = [2, 10, 100]  # dimensions n for the coupling-cost check
EXP3_BERNOULLI_P = [0.01, 0.05]  # Bernoulli parameters
EXP3_GAMMAS_MC = [0.2, 0.4, 0.6, 0.8, 0.95]  # gamma values for the Monte Carlo coupling check
EXP3_OT_N_SAMPLES = 1500  # sample size for the exact OT check (n = 2, POT)

# ---------------------------------------------------------------- Sections 4.3 and 5 (exp_4 - exp_8)
CREDIT_N = 500  # number of loans (Section 5.2)
CREDIT_P = 0.01  # marginal one-year default probability (Section 5.2)
CREDIT_RHO = 0.10  # asset correlation, Gaussian reference and t alternatives (Section 5.2)
CREDIT_NUS = [3, 5, 10, 20]  # degrees of freedom of the t-copula alternatives (Table 1)
CREDIT_M_PAPER = 5_000_000  # joint simulations per nu (Section 5.2)
CREDIT_M_RUN = 5_000_000  # executed joint simulations per nu
TVAR_LEVEL = 0.99  # TVaR confidence level (Table 2)
VAR_LEVEL = 0.999  # VaR confidence level (Section 5.2, Table 3)
CREDIT_SEED_BASE = 45  # seed of the first row; row j uses seed + j (not specified in the paper; same convention as the authors' published code)

# exp_4 verification
EXP4_SMALL_N = [10, 15]  # small portfolio sizes for the LP check
EXP4_BENCH_N = [100, 500, 50000]  # portfolio sizes for runtime benchmark
EXP4_BENCH_SCENARIOS = 20_000  # scenarios for the benchmark
EXP4_VERIFY_SCENARIOS = 400_000  # scenarios for the simulation-vs-brute-force comparison
EXP4_BRUTE_N = 100  # portfolio size for the brute-force comparison
EXP4_COUPLING_SAMPLES = 200_000  # samples of the explicit coupling of the proof

# exp_8 (Table 3)
LARGE_N = 50_000  # number of obligors (Table 3)
LARGE_P = [0.0075, 0.01, 0.0125]  # default probabilities (Table 3)
LARGE_RHO = [0.202475, 0.192784, 0.184231]  # CRR Article 153 asset correlations R(p) (Table 3)
LARGE_NU = 20  # t-copula degrees of freedom (Table 3)
LARGE_M_PAPER = 5_000_000  # not stated in the paper; the n = 500 study uses 5 million
LARGE_M_RUN = 5_000_000  # executed simulations per row

# exp_9 (Theorem 25)
EXP9_N_SAMPLES_PAPER = 1_000_000  # Monte Carlo sample size
EXP9_N_SAMPLES_RUN = 1_000_000  # executed sample size
EXP9_DIMS = [2, 5, 10]  # dimensions n
EXP9_GAMMAS = [0.9, 0.95, 0.99]  # tail levels
EXP9_THETAS = [0.0, 0.25, 0.5, 0.75, 1.0]  # mixture weights
EXP9_RHO = 0.5  # Gaussian reference correlation (illustrative)

# paper values for Tables 1-3 (used only for the comparison columns of results/RESULTS.md)
TABLE1_PAPER = {3: (0.105888, 0.99397, 0.99434), 5: (0.092686, 0.99536, 0.99567),
                10: (0.073546, 0.99706, 0.99727), 20: (0.056070, 0.99828, 0.99842)}  # nu: (epsilon, gamma*, gamma_hidden)
TABLE2_PAPER = {3: (31.7985, 150.4661, 312.1041), 5: (31.7615, 113.2292, 246.5297),
                10: (31.7593, 76.5922, 166.9837), 20: (31.8748, 55.5834, 110.4697)}  # nu: (TVaR Y, TVaR X, worst case)
TABLE3_PAPER = {0.0075: (0.045415, 0.99879, 6104, 8.2185), 0.01: (0.050130, 0.99851, 7048, 7.1290),
                0.0125: (0.054127, 0.99824, 7772, 6.4304)}  # p: (epsilon, gamma*, VaR Y, ratio)

# exp_7 (Theorem 27, Section 5.2)
EXP7_HIDDEN_CHECK_N = 20  # per-obligor brute-force check of the hidden model: portfolio size (reduced from 500)
EXP7_HIDDEN_CHECK_SCENARIOS = 400_000  # scenarios of the brute-force check
VAR_PAPER = {"var_Y": 41, "var_X_t20": 76, "worst_case": 500}  # Section 5.2

# exp_1 grid (Section 3)
EXP1_MARGINALS = {"exp": [("exp", {"lam": 1.0})], "uniform": [("uniform", {"a": 0.0, "b": 1.0})],
                  "bernoulli": [("bernoulli", {"p": EXP1_BERNOULLI_P})]}  # marginal families mu_i (iid across i)
EXP1_REF_COPULAS = ["independence", "gaussian", "clayton"]  # reference copulas c
EXP1_TAIL_COPULAS = ["independence", "comonotonic", "countermonotonic"]  # tail copulas (countermonotonic only n = 2)
EXP1_N_THRESHOLDS = 300  # threshold vectors a for the conditional-copula check of Definition 3
EXP1_ALPHAS_VAR = [0.5, 0.8]  # alpha < gamma for eq. (37) / Lemma 2 c)

# exp_2 / exp_3 figure tables
FIG1_PAPER = {0.2: 1.00, 0.4: 0.99, 0.6: 0.96, 0.8: 0.85, 1.0: 0.0}  # Figure 1: lambda-free Pearson bound (Example 18 (ii))
EXP2_TAILS = ["comonotonic", "countermonotonic", "independence"]  # tail copulas c_tail for the Monte Carlo layer
FIG2_PAPER = {0.2: 1.00, 0.4: 0.97, 0.6: 0.89, 0.8: 0.68, 1.0: 0.0}  # Figure 2 table: lambda*epsilon for W1, Exp(lambda)
FIG3_PAPER = {0.2: 2.05, 0.4: 1.8, 0.6: 1.5, 0.8: 1.2, 1.0: 0.0}  # Figure 3 table: lambda*epsilon for W2, Exp(lambda)

# Seed sensitivity of the credit-portfolio study (not part of the paper)
SEED_SENSITIVITY_NU = 20  # t degrees of freedom of the alternative used for the check
SEED_SENSITIVITY_SEEDS = [45, 46, 47, 48, 49, 50, 51, 52]  # base seeds of independent 5e6-scenario runs
