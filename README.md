## American Options Pricing under Stochastic Volatility

End Outputs: 
- Comparing convergence rates to Black-Scholes values for Monte Carlo (antithetic variates) simulation and Cox–Ross–Rubinstein binomial tree model.
- Integrated into an options pricer, using Greeks sensitivity
- FURTHER: optimal exercise boundary, stochastic volatility (Heston?), LMSC, regression metrics

### Assumptions + Theory
- Benchmarks: S0 = K = 100, r = 5%, sigma(vol) = 20%, T = 1, q = 0%, N = 10,000 (given in config.py, but can be changed with inputs in pricer1.py)
- INITIALLY only synthetic parameters.
- Assumed frictionless market w/ no transactions costs, no dividend yields, and initial random seed = 42 (later stress-tested)
GBM under a risk-neutral measure Q, constant vol: dS = (r - q) S dt + sigma S dW^Q
Terminal: S_T = S0 exp[(r - q - sigma^2/2) T + sigma sqrt(T) Z], Z ~ N(0,1)

Black-Scholes: d1 = [ln(S0/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)),
d2 = d1 - sigma sqrt(T); C = S0 e^{-qT} N(d1) - K e^{-rT} N(d2)

### No-arbitrage conditions
- American price >= intrinsic value; American >= European.
- Put-call parity (European): C - P = S0 e^{-qT} - K e^{-rT}.
- American inequality (no div, r >= 0): S0 - K <= C_A - P_A <= S0 - K e^{-rT}.
- American call = European call (no dividends, r >= 0).

### Results from Black-Scholes (closed-form control for comparison) 
| Method | European put | American put |
|---|---|---|
| Black-Scholes | 5.5735 | – |
| Monte Carlo GBM (10k paths) | 5.6478 (SE 0.0879) | – |
| Antithetic Monte Carlo | 5.5346 | – |
| CRR binomial tree (N=200) | 5.5635 | 6.0864 |
| LSMC (GBM) | – | tbd |
| LSMC (Heston, OLS) | – | tbd |
| LSMC (Heston, boundary-weighted) | – | tbd |

early-exercise premium = 0.5228

V_t = sup over stopping times tau of E^Q[e^{-r(tau - t)} g(S_tau) | F_t].

### Contents
- `src/config.py`          all parameters + assumption notes
- `src/black_scholes.py`   European closed form + parity
- `src/monte_carlo.py`     GBM simulation, SE, intervals
- `src/convergence.py`     Monte Carlo error vs. number of paths
- `src/antivar.py`         antithetic variates
- `src/binomial_tree.py`   CRR tree, European + American
- `src/tree_converg.py`    binomial discretization error vs. steps
- `src/greeks.py`          analytical + finite-difference + MC Greeks
- `src/pricer1.py`         pricer (entry point)
- `results/`               figures and convergence data
### Run
`python3 src/pricer1.py`
Give inputs in pricer1.py (to be developed further) based on the prompts: Press Enter at each prompt for default benchmarks, or enter your own S, K, T, sigma, r
