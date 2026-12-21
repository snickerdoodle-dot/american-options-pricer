
S0 = 100.0   
sigma = 0.20   
r = 0.05    
q = 0.0    
T = 1.0    
K = 100.0
OPTION_TYPE = "put"

N_PATHS = 10_000 #for MC
SEED = 42 #initial seed, use for reproducibility

N_STEPS = 2000 #for binomial tree
CONVERGENCE_STEPS = [10, 50, 100, 200, 500, 1000, 2000]

V0= 0.04  
KAPPA = 2.0     # mean-reversion speed
THETA = 0.04    # long-run variance
XI = 0.30    # volatility of variance (xi=0 collapses to GBM)
RHO = -0.70   # price-variance correlation
