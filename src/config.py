# ============================================================
# American Options Pricer — configuration
# All parameters in one place. Assumptions are stated in
# README.md ("Assumptions"); any change here that alters an
# assumption must be recorded there too.
# ============================================================

# --- Underlying (benchmark case) ---
S0    = 100.0   # spot price
sigma = 0.20    # volatility (GBM layer; Heston v0 = sigma^2 = 0.04)
r     = 0.05    # risk-free rate, constant
q     = 0.0     # continuous dividend yield (0 = no dividends)
T     = 1.0     # time to expiry, years

# --- Option ---
K           = 100.0
OPTION_TYPE = "put"   # "call" or "put"

# --- Monte Carlo ---
N_PATHS = 10_000     # develop at 5k-10k; final runs 50k-100k
SEED    = 42          # fixed seed = reproducible results

# --- Binomial tree ---
N_STEPS = 2000
CONVERGENCE_STEPS = [10, 50, 100, 200, 500, 1000, 2000]

# --- Heston (Layer 3) ---
# dv = kappa (theta - v) dt + xi sqrt(v) dW^v, corr(dW^S, dW^v) = rho
# Feller: 2*kappa*theta = 0.16 >= xi^2 = 0.09  (holds)
V0    = 0.04    # initial variance (20% vol)
KAPPA = 2.0     # mean-reversion speed
THETA = 0.04    # long-run variance
XI    = 0.30    # volatility of variance (xi=0 collapses to GBM)
RHO   = -0.70   # price-variance correlation
