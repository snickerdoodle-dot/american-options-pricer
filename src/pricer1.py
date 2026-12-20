import math
import config as cfg


# Collect numerical inputs

def number(label, default):

    raw = input(f"{label} [{default}]: ").strip()
    if raw:
        value = float(raw)
    else:
        value = default

    if not math.isfinite(value):
        raise ValueError("Enter a finite number.")
    return value

def main():   # main pricing engine

    print("\nOPTIONS PRICER, with base parameters in [ ]\n")
    option = input("Call or put [put]: ").strip().lower()

    if not option:
        option = "put"

    if option not in ("call", "put"):
        raise ValueError("Choose call or put.")

    cfg.S0 = number("Stock price", cfg.S0) #contract and market inputs
    cfg.K = number("Strike price", cfg.K)
    cfg.T = number("Years to expiry", cfg.T)
    cfg.sigma = number("Volatility (20% = 0.20)", cfg.sigma)
    cfg.r = number("Risk-free rate (5% = 0.05)", cfg.r)

    if min(cfg.S0, cfg.K, cfg.T, cfg.sigma) <= 0:   #input validation for stock price, strike, maturity and volatility
        raise ValueError ("Stock price, strike, maturity and volatility must be positive.")

    from binomial_tree import price_tree
    from greeks import bs_price, analytical
    from monte_carlo import price_european
    from antivar import price_antithetic

    steps = 2000   #numerical params
    paths = getattr(cfg, "N_PATHS", 10000)

    if paths < 4 or paths % 2 != 0:
        raise ValueError("Use an even number of paths.")

    european = price_tree(option, steps) #binomial tree pricing
    american = price_tree(option, steps, american=True)
    premium = american - european

    if option == "call":  #intrinsic value
        intrinsic = max(cfg.S0 - cfg.K, 0)

    else:
        intrinsic = max(cfg.K - cfg.S0, 0)

    tolerance = 1e-8  #no-arbitrage validation

    if american < max(intrinsic, european) - tolerance:
        raise ValueError("American option value below required bounds.")

    if option == "call" and cfg.q == 0 and cfg.r >= 0:
        if abs(premium) > tolerance:
            raise ValueError("Non-dividend American call equality violated.")

    bs = bs_price(option,cfg.S0, cfg.sigma, cfg.r, cfg.T) #BS pricing
    mc_price, mc_se, mc_low, mc_high = price_european(option, paths, cfg.SEED) #MC pricing
    av_price, av_se, av_low, av_high = price_antithetic(option, paths, cfg.SEED) #antithetic MC pricing

    greeks = analytical(option) #analytical European Greeks

    print("\n" + "=" * 45)
    print(f"          {option.upper()} OPTION VALUATION")
    print("=" * 45)

    print("\nCONTRACT PARAMETERS")
    print(f"Stock Price:          ${cfg.S0:.2f}")
    print(f"Strike Price:         ${cfg.K:.2f}")
    print(f"Time to Maturity:      {cfg.T} years")
    print(f"Volatility:            {cfg.sigma:.2%}")
    print(f"Risk-Free Rate:        {cfg.r:.2%}")
    print(f"Dividend Yield:        {cfg.q:.2%}")

    print("\nAMERICAN OPTION")
    print(f"Binomial Price:         ${american:.4f}")
    print(f"Intrinsic Value:        ${intrinsic:.4f}")
    print(f"Early Exercise Premium: ${premium:.4f}")

    print("\nEUROPEAN OPTION")
    print(f"Black-Scholes:        ${bs:.4f}")
    print(f"Binomial Tree:        ${european:.4f}")
    print(f"Monte Carlo:          ${mc_price:.4f}")
    print(f"Antithetic MC:        ${av_price:.4f}")


    print("\nMONTE CARLO METRICS")
    print(f"Standard MC SE:        {mc_se:.5f}")
    print(f"95% CI: [{mc_low:.4f}, {mc_high:.4f}]")
    print(f"Antithetic MC SE:      {av_se:.5f}")
    print(f"95% CI: [{av_low:.4f}, {av_high:.4f}]")


    print("\nEUROPEAN GREEKS")
    for name, value in greeks.items():
        print(f"{name:<12} {value:.6f}")
    print("\nNo-arbitrage checks passed.")

if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        print(f"Error: {error}")