import numpy as np
from math import exp, log, sqrt
from statistics import NormalDist
from config import S0, K, r, q, sigma, T, SEED

N_PATHS = 500000
normal = NormalDist()

def bs_price(option, spot, vol, rate, years):

    d1 = (log(spot / K)+ (rate - q + 0.5 * vol**2) * years) / (vol * sqrt(years))
    d2 = d1 - vol * sqrt(years)

    stock = spot * exp(-q * years)
    strike = K * exp(-rate * years)

    if option == "call":
        return (stock * normal.cdf(d1) - strike * normal.cdf(d2))

    elif option == "put":
        return (strike * normal.cdf(-d2) - stock * normal.cdf(-d1))

    else:
        raise ValueError("Option must be call or put")

def analytical(option):  #analytical greeks, from BS
    d1 = (log(S0 / K)+ (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)

    dq = exp(-q * T)
    dr = exp(-r * T)

    density = normal.pdf(d1)

    gamma = dq * density / (S0 * sigma * sqrt(T))
    vega = S0 * dq * density * sqrt(T)

    decay = -S0 * dq * density * sigma / (2 * sqrt(T))

    if option == "call":
        delta = dq * normal.cdf(d1)
        theta = (decay + q * S0 * dq * normal.cdf(d1) - r * K * dr * normal.cdf(d2))
        rho = K * T * dr * normal.cdf(d2)

    elif option == "put":
        delta = -dq * normal.cdf(-d1)
        theta = (decay - q * S0 * dq * normal.cdf(-d1) + r * K * dr * normal.cdf(-d2))
        rho = -K * T * dr * normal.cdf(-d2)

    else:
        raise ValueError("Option must be call or put")

    return {"Delta": delta, "Gamma": gamma, "Vega": vega / 100, "Theta": theta / 365, "Rho": rho / 100}

def differences(price, h): #central finite differences for numerical greeks
    dv = min(0.0001, sigma / 2)
    dr = 0.0001
    dt = min(1 / 365, T / 2)

    up = price(S0 + h, sigma, r, T) #changes in stock price
    base = price(S0, sigma, r, T)
    down = price(S0 - h, sigma, r, T)

    delta = (up - down) / (2 * h)
    gamma = (up - 2 * base + down) / h**2
    vega = (price(S0, sigma + dv, r, T) - price(S0, sigma - dv, r, T)) / (2 * dv)
    theta = (price(S0, sigma, r, T - dt) - price(S0, sigma, r, T + dt)) / (2 * dt)
    rho = (price(S0, sigma, r + dr, T) - price(S0, sigma, r - dr, T)) / (2 * dr)

    return {"Delta": delta, "Gamma": gamma, "Vega": vega / 100, "Theta": theta / 365, "Rho": rho / 100}

# Comparing analytical, numerical and Monte Carlo Greeks
def compare(option, z):
    def exact(spot, vol, rate, years):
        return bs_price(option, spot, vol, rate, years)

    def discounted_payoffs(spot, vol, rate, years):

        st = spot * np.exp((rate - q - 0.5 * vol**2) * years + vol * sqrt(years) * z)

        if option == "call":
            intrinsic = st - K

        elif option == "put":
            intrinsic = K - st

        else:
            raise ValueError("Option must be call or put")
        return exp(-rate * years) * np.maximum(intrinsic, 0)

    theory = analytical(option) #analytical greeks from BS
    fd = differences(exact, h=0.001 * S0) #BS finite differences for numerical greeks
    paths = differences(discounted_payoffs, h=0.005 * S0) #MC finite differences

    print(f"\n{option.upper()} GREEKS")

    print(
        f"{'Greek':<8}"
        f"{'Analytical':>13}"
        f"{'Numerical':>13}"
        f"{'Monte Carlo':>14}"
        f"{'SE':>11}"
        f"{'95% CI':>24}")


    for name, value in theory.items():
        estimate = np.mean(paths[name])
        se = np.std(paths[name], ddof=1) / sqrt(len(z))

        low = estimate - 1.96 * se
        high = estimate + 1.96 * se

        print(
            f"{name:<8}"
            f"{value:13.6f}"
            f"{fd[name]:13.6f}"
            f"{estimate:14.6f}"
            f"{se:11.6f}"
            f"   [{low:.6f}, {high:.6f}]")

if __name__ == "__main__":
    if min(S0, K, T, sigma) <= 0:
        raise ValueError("Inputs must be positive")
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal(N_PATHS)

    compare("call", z)
    compare("put", z)

    call = analytical("call")
    put = analytical("put")

    assert np.isclose(call["Delta"] - put["Delta"], exp(-q * T))
    assert np.isclose(call["Gamma"],put["Gamma"])

    assert np.isclose(call["Vega"],put["Vega"])
    print("\nGreek parity checks passed.")