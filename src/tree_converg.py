import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from binomial_tree import price_tree
from config import S0, K, r, q, sigma, T

# Black-Scholes analytical benchmarks
BS_call = 10.450583572185565
BS_put = 5.573526022256971

N_values = list(range(10, 41)) + [49, 50, 99, 100, 199, 200, 499, 500, 999, 1000, 1999, 2000] # of time steps

def convergence():
    european_calls = []
    european_puts = []

    american_calls = []
    american_puts = []
    premiums = []

    for n in N_values:
        ec = price_tree("call", n) #european
        ep = price_tree("put", n)

        ac = price_tree("call", n, american=True) 
        ap = price_tree("put", n, american=True)
        premium = ap - ep

        european_calls.append(ec)
        european_puts.append(ep)
        american_calls.append(ac)
        american_puts.append(ap)
        premiums.append(premium)

        tolerance = 1e-8
        parity = S0 - K * np.exp(-r * T)

        assert abs(ec - ep - parity) < tolerance, \
            f"European put-call parity violated at N = {n}"

        assert abs(ac - ec) < tolerance, \
            f"American call equality violated at N = {n}"

        assert ap >= ep - tolerance, \
            f"Negative early exercise premium at N = {n}"

        assert S0 - K - tolerance <= ac - ap <= parity + tolerance, \
            f"American put-call bounds violated at N = {n}"

        print(f"\nN = {n}")
        print(f"European Call: {ec:.6f}")
        print(f"European Put: {ep:.6f}")

        print(f"American Call: {ac:.6f}")
        print(f"American Put: {ap:.6f}")
        print(f"Early Exercise Premium: {premium:.6f}")

    return (european_calls, european_puts, american_calls, american_puts, premiums)

if __name__ == "__main__":
    if (S0, K, r, q, sigma, T) != (100, 100, 0.05, 0, 0.20, 1):
        raise ValueError("Restore original benchmark parameters")
    ec, ep, ac, ap, premiums = convergence()

    N = np.array(N_values)
    ec = np.array(ec)
    ep = np.array(ep)

    ac = np.array(ac)
    ap = np.array(ap)
    premiums = np.array(premiums)

    call_error = ec - BS_call #signed pricing errors
    put_error = ep - BS_put

    absolute_call_error = np.abs(call_error) #absolute pricing errors
    absolute_put_error = np.abs(put_error)

     even = N % 2 == 0
    odd = N % 2 == 1

    even_fit = even & (N >= 49) #larger grids
    odd_fit = odd & (N >= 49)

    call_even_slope, _ = np.polyfit(np.log(N[even_fit]), np.log(absolute_call_error[even_fit]),1) #for european convergence 
    call_odd_slope, _ = np.polyfit(np.log(N[odd_fit]), np.log(absolute_call_error[odd_fit]),1)

    put_even_slope, _ = np.polyfit(np.log(N[even_fit]), np.log(absolute_put_error[even_fit]), 1) 
    put_odd_slope, _ = np.polyfit(np.log(N[odd_fit]),np.log(absolute_put_error[odd_fit]),1)

    print("\nCONVERGENCE SLOPES")
    print(f"Call Even: {call_even_slope:.4f}")
    print(f"Call Odd: {call_odd_slope:.4f}")

    print(f"Put Even: {put_even_slope:.4f}")
    print(f"Put Odd: {put_odd_slope:.4f}")
    print("\nAll no-arbitrage checks passed.")

    results = Path(__file__).resolve().parents[1] / "results"
    results.mkdir(exist_ok=True)

    data = np.column_stack((N, ec, ep, ac, ap, premiums,call_error, put_error))

    np.savetxt(results / "tree_convergence.csv", data,
        delimiter=",", header="Steps,European Call,European Put,American Call," "American Put,Premium,Call Error,Put Error",
        comments="", fmt="%.10f")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)

    small = N <= 40 #plotting the oscillation
    axes[0, 0].plot(N[small], put_error[small], color="gray",linewidth=1)
    axes[0, 0].scatter(N[even & small], put_error[even & small], label="Even Steps")
    axes[0, 0].scatter(N[odd & small], put_error[odd & small], label="Odd Steps")
    axes[0, 0].axhline(0, color="black", linestyle="--",label="Black-Scholes Benchmark")

    axes[0, 0].set_title("Odd-Even Oscillation")
    axes[0, 0].set_xlabel("Number of Time Steps")
    axes[0, 0].set_ylabel("Signed European Put Error")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].loglog(N[even], absolute_put_error[even], "o-",
        label=f"Even (Slope = {put_even_slope:.4f})")

    axes[0, 1].loglog(N[odd], absolute_put_error[odd], "s-",
        label=f"Odd (Slope = {put_odd_slope:.4f})")

    axes[0, 1].set_title("Absolute European Put Error")
    axes[0, 1].set_xlabel("Number of Time Steps")
    axes[0, 1].set_ylabel("Absolute Pricing Error")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].semilogx(N[even], ap[even], "o-",label="Even Steps")
    axes[1, 0].semilogx(N[odd],ap[odd], "s-", label="Odd Steps")

    axes[1, 0].set_title("American Put Convergence")
    axes[1, 0].set_xlabel("Number of Time Steps")
    axes[1, 0].set_ylabel("Option Price ($)")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].semilogx(N[even], premiums[even], "o-", label="Even Steps") #plotting early exercise premium
    axes[1, 1].semilogx( N[odd], premiums[odd], "s-", label="Odd Steps")

    axes[1, 1].set_title("Early Exercise Premium")
    axes[1, 1].set_xlabel("Number of Time Steps")
    axes[1, 1].set_ylabel("American Put - European Put ($)")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.suptitle( "CRR Binomial Tree Convergence Analysis",fontsize=16)
    plt.savefig(results / "tree_convergence.png",dpi=300)

    plt.show()
