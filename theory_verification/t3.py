import numpy as np
from math import comb
from scipy.integrate import quad
from scipy.optimize import brentq
from core import *

def lapg(v0,p0,v1,p1,M,m):
    v0,p0,v1,p1 = map(np.asarray,(v0,p0,v1,p1))
    phi=lambda v,p,t:(p*np.exp(-t*v)).sum(); 
    kap=lambda v,p,t:(p*v*np.exp(-t*v)).sum()/(p*np.exp(-t*v)).sum()
    f=lambda t: phi(v0,p0,t)**m*phi(v1,p1,t)**(M-m)*(kap(v0,p0,t)-kap(v1,p1,t))
    val,_=quad(f,0,np.inf,limit=1000,epsabs=1e-14,epsrel=1e-12)
    return m*(M-m)/M*val
# ---- pilot curve Qwen2.5-7B V2 (R=6), hard binary weights
w1=np.array([.700,.750,.783,.800,.817,.567,.200]); w0=np.array([.067,.117,.183,.217,.350,.317,.417])
R=6
print("mean-field root of B[w0]-B[w1]:", brentq(lambda q: bern(w0,q)-bern(w1,q), 0.5, 0.999))
for M in [8,16,32]:
    m=M-1; q=m/M
    for sig in ['LOO-WR','LOO-WOR','SI-WR']:
        mu0 = panel_pmf(R,M,m,0,sig)@w0; mu1 = panel_pmf(R,M,m,1,sig)@w1
        d = exact_drift(np.array([1-mu0,mu0]),np.array([1-mu1,mu1]),M,m,1)
        print(f" M={M} q={q:.4f} {sig:8s} mu0={mu0:.4f} mu1={mu1:.4f} exact Δ={d:+.5f} (sign law: {'collapse' if mu0>mu1 else 'correct'})")
# ---- boundary-state normalization check (continuous weights, equal means)
print("boundary normalization check (exact finite summation): n^2 w^2 Δ vs (s1^2-s0^2)")
from scipy.stats import binom as _binom
# wrong weights i.i.d. on {0.2,0.8} (mean .5, var .09); lone correct weight on {0.4,0.6} (mean .5, var .01); S>0 a.s.
for M in [10,40,160,640]:
    n=M-1; B=np.arange(n+1); pB=_binom.pmf(B,n,0.5); Aw=0.2*n+0.6*B
    EWcS=sum(0.5*(pB*c/(c+Aw)).sum() for c in (0.4,0.6))
    d=1.0/M-EWcS          # exact: Δ = (1/M)P(S>0) - E[W_c/S], P(S>0)=1
    print(f"  M={M}: n^2 w^2 Δ = {n*n*0.25*d:.6f}  predicted limit (s1^2-s0^2) = {0.01-0.09:.5f}")
