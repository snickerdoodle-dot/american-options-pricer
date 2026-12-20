import numpy as np
import matplotlib.pyplot as plt

from config import S0, K, r, q, sigma, T, SEED
from monte_carlo import price_european

# Simulation parameters
N_values = [1000, 2000, 5000, 10000, 20000,50000, 100000, 200000, 500000]

reps = 20

# Black-Scholes benchmarks for the original config
BS_call = 10.450583572185565
BS_put = 5.573526022256971

# Antithetic variates pricing function
def price_antithetic(option, n_paths, seed):
    if n_paths < 4 or n_paths % 2 != 0:
        raise ValueError("Use an even number of paths of at least 4")

    rng = np.random.default_rng(seed)
    pairs = n_paths // 2
    z = rng.standard_normal(pairs)

    # Simulating positively and negatively shocked stock prices
    drift = (r - q - 0.5 * sigma**2) * T
    shock = sigma * np.sqrt(T) * z

    s_plus = S0 * np.exp(drift + shock)
    s_minus = S0 * np.exp(drift - shock)

    if option == "call":
        payoff_plus = np.maximum(s_plus - K, 0)
        payoff_minus = np.maximum(s_minus - K, 0)

    elif option == "put":
        payoff_plus = np.maximum(K - s_plus, 0)
        payoff_minus = np.maximum(K - s_minus, 0)

    else:
        raise ValueError("Option must be call or put")

    # Discounting and averaging paired payoffs
    paired_payoff = np.exp(-r * T) * ( payoff_plus + payoff_minus) / 2

    price = np.mean(paired_payoff)

    # N/2 independent pair averages
    se = np.std(paired_payoff, ddof=1) / np.sqrt(pairs)

    ci_low = price - 1.96 * se
    ci_high = price + 1.96 * se

    return price, se, ci_low, ci_high

# Comparing standard MC and antithetic MC
def convergence(option):
    mean_se_mc = []
    mean_se_av = []

    rmse_mc = []
    rmse_av = []
    variance_reductions = []

    if option == "call":
        benchmark = BS_call
    else:
        benchmark = BS_put

    for n in N_values:
        prices_mc = []
        prices_av = []

        errors_mc = []
        errors_av = []

        # Independent repetitions
        for i in range(reps):
            seed = [SEED, n, i]
            price_mc, se_mc, _, _ = price_european(option, n, seed) #standard Monte Carlo
            price_av, se_av, _, _ = price_antithetic(option, n, seed) #antithetic Monte Carlo

            prices_mc.append(price_mc)
            prices_av.append(price_av)

            errors_mc.append(se_mc)
            errors_av.append(se_av)

        # Mean standard errors
        mean_se_mc.append(np.mean(errors_mc))
        mean_se_av.append(np.mean(errors_av))

        # Root mean squared errors
        error_mc = np.array(prices_mc) - benchmark
        error_av = np.array(prices_av) - benchmark

        rmse_mc.append(np.sqrt(np.mean(error_mc**2)))
        rmse_av.append(np.sqrt(np.mean(error_av**2)))

        # Average estimated variances
        var_mc = np.mean(np.array(errors_mc)**2)
        var_av = np.mean(np.array(errors_av)**2)

        variance_reduction = (1 - var_av / var_mc) * 100
        variance_reductions.append(variance_reduction)

        # Display results
        print(f"\nN = {n:,}")

        print(f"Standard MC price: {np.mean(prices_mc):.5f}")
        print(f"Antithetic price: {np.mean(prices_av):.5f}")

        print(f"Standard MC SE: {mean_se_mc[-1]:.5f}")
        print(f"Antithetic SE: {mean_se_av[-1]:.5f}")

        print(f"Standard MC RMSE: {rmse_mc[-1]:.5f}")
        print(f"Antithetic RMSE: {rmse_av[-1]:.5f}")
        print(f"Variance reduction: {variance_reduction:.2f}%")

    return (mean_se_mc, mean_se_av, rmse_mc, rmse_av,variance_reductions)

# Running the experiment
if __name__ == "__main__":

    print("\nCALL OPTIONS")
    call_se_mc, call_se_av, call_rmse_mc, \
 call_rmse_av, call_vr = convergence("call")

    print("\nPUT OPTIONS")
    put_se_mc, put_se_av, put_rmse_mc, \
        put_rmse_av, put_vr = convergence("put")

    # Calculating regression slopes
    call_slope_mc, _ = np.polyfit(np.log(N_values), np.log(call_se_mc), 1)

    call_slope_av, _ = np.polyfit(np.log(N_values), np.log(call_se_av), 1)

    put_slope_mc, _ = np.polyfit(np.log(N_values), np.log(put_se_mc), 1)

    put_slope_av, _ = np.polyfit(np.log(N_values), np.log(put_se_av), 1)

    print("\nCONVERGENCE SLOPES")
    print(f"Call Standard MC: {call_slope_mc:.4f}")
    print(f"Call Antithetic MC: {call_slope_av:.4f}")

    print(f"Put Standard MC: {put_slope_mc:.4f}")
    print(f"Put Antithetic MC: {put_slope_av:.4f}")

    print("\nAVERAGE VARIANCE REDUCTION")

    print(f"Call: {np.mean(call_vr):.2f}%")
    print(f"Put: {np.mean(put_vr):.2f}%")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11)) #now, plotting the comparison
  
    axes[0, 0].loglog(N_values, call_se_mc, "o-",label="Standard MC") #call standard error vs

    axes[0, 0].loglog(N_values, call_se_av, "s-",label="Antithetic MC") #call antithetic error 

    axes[0, 0].set_title("Call Standard Error")
    axes[0, 0].set_xlabel("Number of Simulations")
    axes[0, 0].set_ylabel("Standard Error")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].loglog(N_values, put_se_mc, "o-",label="Standard MC") #put standard error vs

    axes[0, 1].loglog(N_values, put_se_av, "s-",label="Antithetic MC") #put antithetic error

    axes[0, 1].set_title("Put Standard Error")
    axes[0, 1].set_xlabel("Number of Simulations")
    axes[0, 1].set_ylabel("Standard Error")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].loglog(N_values, call_rmse_mc, "o-", label="Call Standard MC") #RMSE comparison for call options
    axes[1, 0].loglog( N_values, call_rmse_av, "s-",label="Call Antithetic MC")

    axes[1, 0].loglog( N_values, put_rmse_mc, "o--",label="Put Standard MC") #RMSE comparison for put options
    axes[1, 0].loglog(N_values, put_rmse_av, "s--",label="Put Antithetic MC")

    axes[1, 0].set_title("RMSE Comparison")
    axes[1, 0].set_xlabel("Number of Simulations")
    axes[1, 0].set_ylabel("RMSE")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].semilogx( N_values, call_vr, "o-",label="Call") #percentage variance reduction
    axes[1, 1].semilogx(N_values, put_vr, "s-",label="Put")

    axes[1, 1].set_title("Antithetic Variance Reduction")
    axes[1, 1].set_xlabel("Number of Simulations")
    axes[1, 1].set_ylabel("Variance Reduction (%)")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.suptitle( "Standard Monte Carlo vs Antithetic Variates",fontsize=16)

    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3, w_pad=3)
    plt.savefig("antithetic_variates.png", dpi=300)
    plt.show()