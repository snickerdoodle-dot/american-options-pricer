import math
import numpy as np
from config import K, N_PATHS, SEED, S0, T, q, r, sigma

def simulate_terminal_prices(n_paths=N_PATHS, seed=SEED):
    """Return an array of simulated terminal prices S_T."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    return ST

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

if __name__ == "__main__":
    print(f"GBM Monte Carlo, N={N_PATHS:,}, seed={SEED}")
    print("Benchmarks to land inside your 95% intervals:")
    print("  Black-Scholes call = 10.4506, put = 5.5735")
    
    for option in ("call", "put"):
        price, se, lo, hi = price_european(option)
        print(f"  {option}: {price:.4f}  (SE {se:.4f}, 95% CI [{lo:.4f}, {hi:.4f}])")

