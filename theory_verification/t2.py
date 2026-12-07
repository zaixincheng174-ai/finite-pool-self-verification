"""Theorem 1(b): first-order coefficient Delta^(1)_sigma vs. Richardson-extrapolated exact drift.

R=3, q=1/2, three kernels x two weight types x four regimes = 24 comparisons. Each comparison is
asserted to absolute tolerance TOL; a coefficient regression fails the run.
"""
import numpy as np
from math import comb
from core import *
def bern(f, q, d=0):
    f = np.array(f, float); R = len(f)-1
    for _ in range(d): f = np.diff(f)
    n = R-d; c = np.prod(range(R-d+1, R+1)) if d else 1
    return c*sum(comb(n,k)*q**k*(1-q)**(n-k)*f[k] for k in range(n+1))
def make_cells(meanf, L, R, kind):
    cells=[]
    for k in range(R+1):
        w = meanf(k); law = np.zeros(L+1)
        if kind=='binary': law[0]=1-w; law[L]=w
        else:
            x = w*L; lo=int(np.floor(x+1e-12)); fr=x-lo
            law[lo]+=1-fr
            if fr>1e-12: law[lo+1]+=fr
        cells.append(law)
    return cells
def drift_M(c0,c1,M,m,R,sigma,L):
    l0 = slot_law(c0, panel_pmf(R,M,m,0,sigma)); l1 = slot_law(c1, panel_pmf(R,M,m,1,sigma))
    return exact_drift(l0,l1,M,m,L)
def pred1(c0,c1,q,R,sigma,L):
    v = np.arange(L+1)/L
    w0=[ (c*v).sum() for c in c0]; w1=[(c*v).sum() for c in c1]
    m20=[(c*v*v).sum() for c in c0]; m21=[(c*v*v).sum() for c in c1]
    iL = sigma.startswith('LOO'); iW = sigma.endswith('WOR')
    W0,W1 = bern(w0,q),bern(w1,q); Z=q*W0+(1-q)*W1
    s0 = bern(m20,q)-W0**2; s1 = bern(m21,q)-W1**2
    e0 = -iL*(1-q)*bern(w0,q,1) - iW*q*(1-q)*bern(w0,q,2)/2
    e1 =  iL*q*bern(w1,q,1)     - iW*q*(1-q)*bern(w1,q,2)/2
    d1 = q*(1-q)/Z**2*(W1*e0-W0*e1) + q*(1-q)*(W0*s1-W1*s0)/Z**3
    d0 = q*(1-q)*(W0-W1)/Z
    return d0,d1
R=3
examples = {
 'upward (w1=1/2, w0=1/4+k/2R)': (lambda k:0.25+k/(2*R), lambda k:0.5),
 'downward (w0=1/2, w1=3/4-k/2R)': (lambda k:0.5, lambda k:0.75-k/(2*R)),
 'curved (w0=.2+.6(k/R)^2, w1=.6-.2k/R)': (lambda k:0.2+0.6*(k/R)**2, lambda k:0.6-0.2*k/R),
}
L=12
TOL = 1e-4
errs = []
for name,(f0,f1) in examples.items():
  for kind in ['binary','determ']:
    c0=make_cells(f0,L,R,kind); c1=make_cells(f1,L,R,kind)
    print(f"== {name} [{kind}]")
    for sigma in ['SI-WR','SI-WOR','LOO-WR','LOO-WOR']:
        q=0.5; d0,d1 = pred1(c0,c1,q,R,sigma,L)
        vals=[]
        for M in [16,64,256]:
            m=M//2; vals.append(M*(drift_M(c0,c1,M,m,R,sigma,L)-d0))
        # Richardson: M(D_M-D0) = d1 + c/M  -> extrapolate from 64,256
        rich = (256*vals[2]-64*vals[1])/(256-64)
        err = abs(rich-d1); errs.append(err)
        print(f"  {sigma:8s} M(Δ_M-Δ∞)@q=.5: {[round(float(x),5) for x in vals]}  Richardson {rich:.5f}  predicted Δ^(1)={d1:.5f}  |diff|={err:.1e}")
        assert err <= TOL, (name, kind, sigma, rich, d1, err)
assert len(errs) == 24
print(f"all 24 comparisons within TOL={TOL:g}; max |Richardson - predicted| = {max(errs):.2e}")
