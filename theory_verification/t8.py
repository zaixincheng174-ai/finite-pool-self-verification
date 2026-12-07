import numpy as np
from scipy.integrate import quad
from core import *
rng=np.random.default_rng(3); L=6
worst=0
for trial in range(400):
    l0=rng.dirichlet(np.ones(L+1)*.5); l1=rng.dirichlet(np.ones(L+1)*.5)
    M=int(rng.integers(2,40)); m=int(rng.integers(1,M)); q=m/M
    mu0,s0=moments(l0,L); mu1,s1=moments(l1,L); Z=q*mu0+(1-q)*mu1
    ex=exact_drift(l0,l1,M,m,L)
    lead=q*(1-q)*(mu0-mu1)/Z+q*(1-q)*(mu0*s1-mu1*s0)/(M*Z**3)
    bnd=43/16*min(q,1-q)/(M**2*Z**5)+2*np.exp(-M*Z**2/2)
    worst=max(worst,abs(ex-lead)/bnd)
print("sharper uniform remainder: max ratio",worst)
# binary closed form
bad=0
for t in range(300):
    mu0,mu1=rng.uniform(0.01,1,2); M=int(rng.integers(2,30)); m=int(rng.integers(1,M))
    I,_=quad(lambda x:(1-mu0*(1-x))**(m-1)*(1-mu1*(1-x))**(M-m-1),0,1,epsabs=1e-14)
    cf=m*(M-m)/M*(mu0-mu1)*I
    bad=max(bad,abs(cf-exact_drift(np.array([1-mu0,mu0]),np.array([1-mu1,mu1]),M,m,1)))
print("binary closed form max err",bad)
# opposing example: wrong deterministic w0=1/4+k/(2R) ; correct binary mean 1/2
R=3; Lg=12
c0=[]; c1=[]
for k in range(R+1):
    a=np.zeros(Lg+1); x=(0.25+k/(2*R))*Lg; a[int(round(x))]=1; c0.append(a)
    b=np.zeros(Lg+1); b[0]=.5; b[Lg]=.5; c1.append(b)
for sig in ['LOO-WR','SI-WR']:
    vals=[]
    for M in [64,256]:
        l0=slot_law(c0,panel_pmf(R,M,M//2,0,sig)); l1=slot_law(c1,panel_pmf(R,M,M//2,1,sig))
        vals.append(M*exact_drift(l0,l1,M,M//2,Lg))
    rich=(256*vals[1]-64*vals[0])/192
    dpred = (0.5 if sig.startswith('LOO') else 0) + (-0.25+1/(16*R))/(0.5*0.5)
    print(sig,"Richardson MΔ(1/2)=",round(rich,5)," predicted -Δ∞'·δ =",round(-0.25*dpred,5)," δ=",round(dpred,5))
