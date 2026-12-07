"""Theorem 2(a) hypothesis counterexample, Theorem 3(d) finite-pool
counterexample, Lemma 4.1 endpoint-maximum identity."""
import numpy as np
from fractions import Fraction as F
from itertools import product

# --- Theorem 2(a): slot independence alone does not give the binary sign law ---
# two wrong slots i.i.d. Bern(1/2); two correct slots deterministic 1 and 0 (class means both 1/2)
E=F(0)
for a,b in product([0,1],repeat=2):
    Aw=a+b; Ac=1; E+=F(1,4)*F(Aw,Aw+Ac)
print("Thm2 counterexample: E[next wrong share] =",E,"=",float(E),"(start 1/2; class means equal)")

# --- Theorem 3(d): finite-pool corrections-lost optimality fails ---
# M=4, m=1. Peer: wrong 0.25, correct 0.75 (deterministic). Blind: correct 0.5, wrong 1 w.p. .2 / .02 w.p. .8
def next_share(alpha):
    tot=0.0
    for uw,p in ((1.0,0.2),(0.02,0.8)):
        ww=(1-alpha)*0.25+alpha*uw; wc=(1-alpha)*0.75+alpha*0.5
        tot+=p*ww/(ww+3*wc)
    return tot
print(f"Thm3(d): peer-only (alpha=0) next share = {next_share(0):.5f}; blind (alpha=1) = {next_share(1):.5f}")
print("  mean ratios: peer 3.000, blind", round(0.5/0.216,4))
grid=np.linspace(0,1,11); vals=[next_share(a) for a in grid]
print("  next share over alpha grid:",[round(v,5) for v in vals])
print("  monotone in alpha:",all(np.diff(vals)<0) or all(np.diff(vals)>0),"(non-monotone: small alpha loses correction, alpha=1 gains)")

# --- Lemma 4.1: sup over [a,1] of g(alpha) equals max{g(a), g(1)} pathwise ---
rng=np.random.default_rng(7); worst=0.0; signchk=0
for t in range(20000):
    M=int(rng.integers(2,33)); m=int(rng.integers(1,M))
    W=rng.random(M)*(rng.random(M)<0.7)            # peer weights, zeros allowed
    U=0.02+0.98*rng.random(M)                      # anchor >= u_min
    a=rng.uniform(0.01,1.0)
    Aw,S=W[:m].sum(),W.sum(); Uw,Us=U[:m].sum(),U.sum()
    g=lambda al:((1-al)*Aw+al*Uw)/((1-al)*S+al*Us)
    al=np.linspace(a,1,401); gv=g(al)
    worst=max(worst,gv.max()-max(g(a),g(1)))
    d=np.diff(gv); s=np.sign(Uw*(S-Aw)-Aw*(Us-Uw))
    if s!=0 and not np.all(np.sign(d[np.abs(d)>1e-15])==s): signchk+=1
print(f"Lemma 4.1: max over 20000 realizations of [sup_grid g - max(g(a),g(1))] = {worst:.2e} (<= 0 up to floating-point round-off)")
print("Lemma 4.1: derivative-sign mismatches vs U_w A_c - A_w U_c:",signchk)
