"""Theorem 3(b)(3) -- m=M-1 need not be the worst mixed state under LOO.
M=4, R=3, LOO-WOR (each slot's panel is all M-1 other slots), deterministic weights."""
from fractions import Fraction as F
import numpy as np
from core import panel_pmf

M, R = 4, 3
w0 = [F(1,10), F(1), F(1,2), F(7,10)]       # wrong-target peer weight vs k wrong peers
w1 = [F(7,10), F(6,10), F(1,2), F(4,10)]    # correct-target peer weight vs k wrong peers
u0, u1 = F(1,4), F(3,4)                     # peer-blind anchor (deterministic)
Ju = u1 - u0

for m in range(1, M):                        # LOO-WOR with R=M-1: panel law is a point mass
    p0 = panel_pmf(R, M, m, 0, 'LOO-WOR'); p1 = panel_pmf(R, M, m, 1, 'LOO-WOR')
    assert np.isclose(p0[m-1], 1) and np.isclose(p1[m], 1)

def drift(m, a):
    W0 = (1-a)*w0[m-1] + a*u0; W1 = (1-a)*w1[m] + a*u1
    return m*W0/(m*W0 + (M-m)*W1) - F(m, M)

bnd = {}
for m in range(1, M):
    G = w0[m-1] - w1[m]                      # exact finite-pool mean gap G_M(m)
    b = G/(G+Ju) if G > 0 else F(0)          # drift<0 iff W0<W1 iff a > G/(G+Ju) (deterministic weights); G<=0: safe for all a>0
    bnd[m] = b
    eps = F(1, 10**6)
    if b > 0:
        assert drift(m, b) == 0 and drift(m, b+eps) < 0 and drift(m, b-eps) > 0
    else:
        assert all(drift(m, F(k, 100)) < 0 for k in range(101))
    print(f"m={m}: G_M(m)={float(G):+.3f}  strict-safety boundary alpha_m = {b}  (= {float(b):.6f})")
worst = max(bnd, key=bnd.get)
print(f"alpha*_M = {bnd[worst]} attained at m={worst}; boundary at m=M-1={M-1} is {bnd[M-1]}")
assert bnd[2] == F(1,2) and bnd[3] == F(1,6) and worst == 2
print("counterexample confirmed: the worst mixed state is m=2, not m=M-1")
