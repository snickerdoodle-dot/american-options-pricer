import numpy as np
import matplotlib.pyplot as plt

from config import S0, K, r, q, sigma, T #dont need seed because binomal determinsitic

def payoff(stock, option):
    if option == "call":
        return np.maximum(stock - K, 0)

    elif option == "put":
        return np.maximum(K - stock, 0)

    else:
        raise ValueError("Option must be call or put")

def price_tree(option, steps, american=False):

    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u

    p = (np.exp((r - q) * dt) - d) / (u - d)

    discount = np.exp(-r * dt)

    # No-arbitrage condition
    if not 0 < p < 1:
        raise ValueError("No-arbitrage condition violated")

    j = np.arange(steps + 1)  #j = number of up moves, from 0 to steps
    stock = S0 * u**j * d**(steps - j)
    values = payoff(stock, option)

    for i in range(steps - 1, -1, -1):
        down = values[:-1]
        up = values[1:]

        continuation = discount * (p * up + (1 - p) * down)

        if american:
            j = np.arange(i + 1)
            stock = S0 * u**j * d**(i - j)
            exercise = payoff(stock, option)
            values = np.maximum(exercise, continuation)

        else:
            values = continuation

    return values[0]
    

if __name__ == "__main__":

    N = 200

    european_call = price_tree("call", N)
    european_put = price_tree("put", N)

    american_call = price_tree("call", N, american=True)
    american_put = price_tree("put", N, american=True)

    premium = american_put - european_put

    print(f"European Call: {european_call:.4f}")
    print(f"European Put: {european_put:.4f}")

    print(f"American Call: {american_call:.4f}")
    print(f"American Put: {american_put:.4f}")

    print(f"Early Exercise Premium: {premium:.4f}")

