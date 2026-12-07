"""Theorem 3(b)(3) -- tied mean-gap states (G_M(m)=0) can bind through 1/S normalization.
Witness: wrong weights fixed 1/2; correct weights i.i.d. uniform on {1/4,3/4}; blind u0=1/4, u1=3/4 (fixed).
Class means coincide (G_M=0 at every m), s1^2=1/16, s0^2=0, J_u=1/2, w_m=1/2 => predicted alpha_m = 1/(4M)."""
import numpy as np
from fractions import Fraction as F
from itertools import product
from scipy.stats import binom
from scipy.optimize import brentq

# exact rational drift at M=4, m=2, alpha=0
d = sum(F(1,4)*F(1)/(1+a+b) for a,b in product([F(1,4),F(3,4)],repeat=2)) - F(1,2)
print("M=4, m=2, alpha=0: exact drift =", d); assert d == F(1,60)

def drift(M, m, a, g=0.0):
    """exact (finite binomial sum); wrong weight 1/2-g, correct (1-a)V+3a/4, wrong mixed (1-a)(1/2-g)+a/4"""
    n = M-m; B = np.arange(n+1); p = binom.pmf(B, n, 0.5)
    Aw = m*((1-a)*(0.5-g)+a/4); Ac = (1-a)*(n/4+B/2)+0.75*a*n
    return float((p*Aw/(Aw+Ac)).sum()) - m/M

def boundary(M, m, g=0.0):
    if drift(M, m, 0.0, g) <= 0: return 0.0
    return brentq(lambda a: drift(M, m, a, g), 0, 1, xtol=1e-15)

def predicted(M, m, g=0.0):
    """alpha_m = max{0, [G + (mu0 s1^2 - mu1 s0^2)/(M Z^2)] / (G + J_u)}  (Newton step from alpha=0)"""
    q = m/M; mu0, mu1, s0, s1, Ju = 0.5-g, 0.5, 0.0, 1/16, 0.5
    G = mu0-mu1; Z = q*mu0+(1-q)*mu1
    return max(0.0, (G+(mu0*s1-mu1*s0)/(M*Z*Z))/(G+Ju))

print("tied witness (G_M=0): boundary at m=M/2 and max over all mixed m, vs 1/(4M)")
prev = None
for M in [4, 8, 16, 32, 64, 128]:
    bs = {m: boundary(M, m) for m in range(1, M)}
    mx = max(bs, key=bs.get); err = M*M*abs(bs[M//2]-1/(4*M))
    print(f"  M={M:3d}: alpha(M/2)={bs[M//2]:.6f}  max_m alpha={bs[mx]:.6f} (m={mx})  1/(4M)={1/(4*M):.6f}  M^2|err|={err:.4f}")
    assert err < 0.1 and M*M*max(abs(b-predicted(M,m)) for m,b in bs.items()) < 0.5
assert abs(boundary(4,2)-0.05715) < 5e-6 and abs(boundary(128,64)-0.001949) < 5e-7
print("  boundary values: 0.05715 (M=4), 0.001949 (M=128)")

print("near-tie G_M = -c/M (c=1/16): exact vs first-order boundary, M^2*|err| bounded")
for M in [8, 32, 128, 512]:
    g = 1/(16*M); m = M//2
    b, pr = boundary(M, m, g), predicted(M, m, g)
    print(f"  M={M:3d}: exact={b:.7f}  formula={pr:.7f}  M^2|err|={M*M*abs(b-pr):.4f}")
    assert M*M*abs(b-pr) < 0.5
print("separated negative gap G_M = -0.1: boundary =", boundary(64, 32, 0.1), "(formula", predicted(64, 32, 0.1), ")")
assert boundary(64, 32, 0.1) == 0.0 == predicted(64, 32, 0.1)
