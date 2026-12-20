import numpy as np
import matplotlib.pyplot as plt

from monte_carlo import price_european
from config import SEED

#these are the indep var observations for the convergence plot
N_values = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000]

reps = 100

# Black-Scholes analytical benchmarks, from black_scholes.py
BS_call = 10.450583572185565
BS_put = 5.573526022256971

def convergence(option):
    mean_prices = []
    mean_se = []
    rmse = []

    if option == "call":
        benchmark = BS_call
    else:
        benchmark = BS_put

    for n in N_values:
        prices = []
        std_errors = []

        # Independent reps
        for i in range(reps):
            seed = [SEED, n, i]

            price, se, lo, hi = price_european(option, n_paths=n, seed=seed)
            prices.append(price)
            std_errors.append(se)

        # Average across repetitions
        mean_prices.append(np.mean(prices))
        mean_se.append(np.mean(std_errors))

        # RMSE
        errors = np.array(prices) - benchmark
        rmse.append(np.sqrt(np.mean(errors**2)))

        print(f"N = {n:,}, "f"Price = {mean_prices[-1]:.4f}, "f"SE = {mean_se[-1]:.5f}, "f"RMSE = {rmse[-1]:.5f}")

    return mean_prices, mean_se, rmse


# Run convergence experiments
print("\nCall Options")
call_prices, call_se, call_rmse = convergence("call")

print("\nPut Options")
put_prices, put_se, put_rmse = convergence("put")

# Regression slopes for standard error
call_slope, call_intercept = np.polyfit(np.log(N_values), np.log(call_se), 1)
put_slope, put_intercept = np.polyfit(np.log(N_values), np.log(put_se), 1)

# Regression slopes for RMS
call_rmse_slope, _ = np.polyfit( np.log(N_values), np.log(call_rmse), 1)

put_rmse_slope, _ = np.polyfit(np.log(N_values), np.log(put_rmse), 1)

print("\nConvergence Slopes:")
print(f"Call SE slope: {call_slope:.4f}")
print(f"Put SE slope: {put_slope:.4f}")
print(f"Call RMSE slope: {call_rmse_slope:.4f}")
print(f"Put RMSE slope: {put_rmse_slope:.4f}")

# Theoretical convergence rate
theoretical_call = call_se[0] * np.sqrt( N_values[0] / np.array(N_values))
theoretical_put = put_se[0] * np.sqrt(N_values[0] / np.array(N_values))

# Plotting
fig, axes = plt.subplots(1, 2, figsize=(14, 6))


# Call options
axes[0].loglog(N_values, call_se, "o-", label="Mean Standard Error")

axes[0].loglog(N_values, call_rmse, "s-", label="RMSE")

axes[0].loglog(N_values, theoretical_call, "k--", label="Theoretical N^(-0.5)")

axes[0].set_title("European Call Convergence")
axes[0].set_xlabel("Number of Simulations")
axes[0].set_ylabel("Error")
axes[0].legend()
axes[0].grid(True)


# Put options

axes[1].loglog(N_values, put_se, "o-", label="Mean Standard Error")

axes[1].loglog(N_values, put_rmse, "s-", label="RMSE")

axes[1].loglog(N_values, theoretical_put, "k--", label="Theoretical N^(-0.5)")

axes[1].set_title("European Put Convergence")
axes[1].set_xlabel("Number of Simulations")
axes[1].set_ylabel("Error")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("monte_carlo_convergence.png", dpi=300)
plt.show()