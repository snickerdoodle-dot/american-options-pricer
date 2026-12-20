"""Session 2: GBM Monte Carlo for European options (fill in the TODOs).

Assumptions (full list in README.md): risk-neutral measure Q, GBM with
constant sigma, no dividends (q = 0), constant r, synthetic parameters
from config.py, European exercise only.

Formula you are implementing:
    S_T = S0 * exp[(r - q - sigma^2 / 2) * T + sigma * sqrt(T) * Z],
    Z ~ N(0, 1)
    price = exp(-r * T) * mean(payoff(S_T))
    standard error = std(discounted payoffs, ddof=1) / sqrt(N)
    95% interval = price +/- 1.96 * standard error

Run from the project folder (the one containing README.md):
    python3 src/monte_carlo.py

Your check is NOT matching someone else's digits. It is:
Black-Scholes call 10.4506 and put 5.5735 each inside your 95% interval.
"""
import math
import numpy as np

from config import K, N_PATHS, SEED, S0, T, q, r, sigma


def simulate_terminal_prices(n_paths=N_PATHS, seed=SEED):
    """Return an array of simulated terminal prices S_T."""

    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    return ST
# don't need to simulate intermediate trading days for European options, only terminal prices matter

def price_european(option="call", n_paths=N_PATHS, seed=SEED):
    """Return (price, standard_error, ci_low, ci_high)."""
    s_t = simulate_terminal_prices(n_paths, seed)
    if option == "call":
        payoff = np.maximum(s_t - K, 0)
    elif option == "put":
        payoff = np.maximum(K - s_t, 0)
    else:
        raise ValueError("option must be 'call' or 'put'")

    discounted_payoff = math.exp(-r * T) * payoff
    price = np.mean(discounted_payoff)

    se = np.std(discounted_payoff, ddof=1)/ np.sqrt(n_paths)

    ci_low = price - 1.96 * se
    ci_high = price + 1.96 * se
    return price, se, ci_low, ci_high

    # mention the z scroes for both call and put options in the README.md file. They are both <= 1.96
    # the price discrpanisn are consistenct with MC sampling error


if __name__ == "__main__":
    print(f"GBM Monte Carlo, N={N_PATHS:,}, seed={SEED}")
    print("Benchmarks to land inside your 95% intervals:")
    print("  Black-Scholes call = 10.4506, put = 5.5735")
    
    for option in ("call", "put"):
        price, se, lo, hi = price_european(option)
        print(f"  {option}: {price:.4f}  (SE {se:.4f}, 95% CI [{lo:.4f}, {hi:.4f}])")

