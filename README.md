# American Options Pricing under Stochastic Volatility

Research Interest:
Will prioritizing observations near the optimal exercise boundary improve
the out-of-sample accuracy and efficiency of Least Squares Monte Carlo
for American puts, under stochastic volatility?

## Results (fill in as layers complete)
| Method | European put | American put |
|---|---|---|
| Black-Scholes (exact) | 5.5735 | — |
| Monte Carlo GBM | | — |
| Binomial tree (N=2000) | | |
| LSMC (GBM) | — | |
| LSMC (Heston, OLS) | — | |
| LSMC (Heston, boundary-weighted) | — | |

Benchmark assumptions used: S0 = K = 100, r = 5%, sigma(vol) = 20%, T = 1, q = 0%, N = 10,000
- We assume no transactions costs, no dividend yields, and initial random seed = 42 (later stress-tested)

## Assumptions
1. Pricing under the risk-neutral measure Q; drift is r - q, never the historical drift mu.
2. European layer: GBM with constant sigma. Later layers: Heston stochastic variance (see Theory).
3. No dividends initially (q = 0); continuous yield q added only when stated. Discrete dividends are a stretch item.
4. Constant risk-free rate r; no transaction costs in theoretical pricing; frictions enter only in empirical/stretch work.
5. American exercise approximated on a finite exercise grid (Bermudan); exercise frequency reported as a convergence parameter.
6. No outside/market data in Layers 1–5; all parameters synthetic and slisted in src/config.py.

## No-arbitrage conditions (automated in tests/)
- American price >= intrinsic value; American >= European.
- Monotonicity in spot and strike; convexity in strike.
- Put-call parity (European): C - P = S0 e^{-qT} - K e^{-rT}.
- American inequality (no div, r >= 0): S0 - K <= C_A - P_A <= S0 - K e^{-rT}.
- American call = European call (no dividends, r >= 0).

## Theory
GBM under Q: dS = (r - q) S dt + sigma S dW^Q
Terminal: S_T = S0 exp[(r - q - sigma^2/2) T + sigma sqrt(T) Z], Z ~ N(0,1)

Black-Scholes: d1 = [ln(S0/K) + (r - q + sigma^2/2) T] / (sigma sqrt(T)),
d2 = d1 - sigma sqrt(T); C = S0 e^{-qT} N(d1) - K e^{-rT} N(d2).

American value (optimal stopping):
V_t = sup over stopping times tau of E^Q[e^{-r(tau - t)} g(S_tau) | F_t].

## Validation protocol
- Every estimate: standard error + 95% interval.
- Independent benchmarks only; no circular validation.
- Training / validation / testing path sets kept separate.
- Paired comparisons on common random numbers.

## Project structure
src/config.py        all parameters + assumption notes
src/black_scholes.py European closed form + parity
src/monte_carlo.py   GBM assumption
src/binomial_tree.py CRR tree, European + American
tests/               no-arbitrage + benchmark tests
data/outputs/        figures

## Run
