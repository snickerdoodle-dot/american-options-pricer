"""Session 1: Black-Scholes pricer. Run: python3 options-pricer-session1.py"""
import math
def N(x): return 0.5*(1+math.erf(x/math.sqrt(2)))
def black_scholes(S,K,T,r,sigma,option="call"):
    d1=(math.log(S/K)+(r+0.5*sigma**2)*T)/(sigma*math.sqrt(T))
    d2=d1-sigma*math.sqrt(T)
    if option=="call": return S*N(d1)-K*math.exp(-r*T)*N(d2)
    return K*math.exp(-r*T)*N(-d2)-S*N(-d1)
if __name__=="__main__":
    # Textbook check: S=K=100, T=1, r=5%, vol=20%
    print(f"Call: {black_scholes(100,100,1,0.05,0.20,'call'):.2f}  (expect ~10.45)")
    print(f"Put:  {black_scholes(100,100,1,0.05,0.20,'put'):.2f}  (expect ~5.57)")
    # Put-call parity check: C - P should equal S - K*exp(-rT)
    c=black_scholes(100,100,1,0.05,0.20,'call'); p=black_scholes(100,100,1,0.05,0.20,'put')
    print(f"Parity: C-P={c-p:.4f}, S-Ke^-rT={100-100*math.exp(-0.05):.4f}")



