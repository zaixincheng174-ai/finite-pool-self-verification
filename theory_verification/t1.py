import numpy as np
from scipy.integrate import quad
from core import *
rng = np.random.default_rng(0)
L = 6
def lap(law0, law1, M, m, L):
    v = np.arange(L+1)/L
    phi = lambda law,t: (law*np.exp(-t*v)).sum()
    psi = lambda law,t: (law*v*np.exp(-t*v)).sum()
    f = lambda t: phi(law0,t)**(m-1)*phi(law1,t)**(M-m-1)*(psi(law0,t)*phi(law1,t)-psi(law1,t)*phi(law0,t))
    val,_ = quad(f, 0, np.inf, limit=500, epsabs=1e-13, epsrel=1e-11)
    return m*(M-m)/M*val
maxerr=0; maxrem=0; signfail=0; ntest=0
for trial in range(300):
    law0 = rng.dirichlet(np.ones(L+1)*0.5); law1 = rng.dirichlet(np.ones(L+1)*0.5)
    M = int(rng.integers(2,25)); m = int(rng.integers(1,M))
    ex = exact_drift(law0, law1, M, m, L)
    lp = lap(law0, law1, M, m, L)
    maxerr = max(maxerr, abs(ex-lp))
    mu0,s0 = moments(law0,L); mu1,s1 = moments(law1,L); q=m/M; Z=q*mu0+(1-q)*mu1
    approx = q*(1-q)*(mu0-mu1)/Z + q*(1-q)*(mu0*s1-mu1*s0)/(M*Z**3)
    bound = 11/(8*M**2*Z**4) + np.exp(-2*M*Z**2)
    rem = abs(ex-approx)
    maxrem = max(maxrem, rem/bound)
print("Laplace identity max abs err:", maxerr)
print("max |remainder|/bound (must be <=1):", maxrem)
# binary exact sign theorem
bad=0
for trial in range(2000):
    mu0,mu1 = rng.uniform(0,1,2); M=int(rng.integers(2,30)); m=int(rng.integers(1,M))
    l0=np.array([1-mu0,mu0]); l1=np.array([1-mu1,mu1])
    d = exact_drift(l0,l1,M,m,1)
    if np.sign(round(d,14)) != np.sign(round(mu0-mu1,14)): bad+=1
print("binary sign violations:", bad)
# stochastic dominance sign
bad=0
for trial in range(1000):
    a = rng.dirichlet(np.ones(L+1)); b = rng.dirichlet(np.ones(L+1))
    Fa, Fb = np.cumsum(a), np.cumsum(b)
    # make law0 <=_st law1: law0 CDF = max(Fa,Fb), law1 CDF=min
    F0 = np.maximum(Fa,Fb); F1 = np.minimum(Fa,Fb)
    l0 = np.diff(np.concatenate([[0],F0])); l1 = np.diff(np.concatenate([[0],F1]))
    M=int(rng.integers(2,20)); m=int(rng.integers(1,M))
    d = exact_drift(l0,l1,M,m,L)
    if d > 1e-13: bad+=1
print("stoch-order sign violations (expect 0):", bad)
