"""Theorem 3(b)(1): certified bracket for alpha*_M in Example 3.1 (pilot peer curve, synthetic anchor).
Within each class, W in {0,1} and U are independent, so (A_w, #high anchors among wrong) etc. are
independent binomials: every realization is enumerated exactly. Per realization, g(alpha) is monotone
on any (a,b] subset of (0,1] (Lemma 4.1), so sup_{(a,b]} E g <= E max(g(a+), g(b)): a cell is certified
safe if E max(g(a+),g(b)) - q < -tol. The last unsafe point is certified by a point evaluation > +tol.

Round-off enclosure. The pilot decimals are exact rationals. Every binomial pmf
is computed exactly in rational arithmetic and then rounded once (relative error <= u = 2^-53). Every
term P*g of an expectation is a product/quotient of nonnegative floats built in a bounded number of
roundings (count: U_w and U_c <= 3 each, U_S <= 4, numerator <= 5, denominator <= 6,
ratio g <= 12, P <= 7 (four rounded pmfs, three products), P*g <= 20; we use 25), and the expectation is a sum of N nonnegative terms
(numpy pairwise summation; the recursive bound (N-1)u covers it). Since every term is nonnegative and
E g <= 1, the absolute error of each computed expectation is at most gamma_{N+25} = (N+25)u/(1-(N+25)u),
plus 2u for forming m/M and the subtraction. A cell (or point) is certified only if its computed margin
exceeds this enclosure; the script prints the largest enclosure (must be <= 1.4e-10) and the smallest
certified margin."""
import numpy as np
from fractions import Fraction as Fr
from math import comb

w1 = np.array([.700, .750, .783, .800, .817, .567, .200]); w0 = np.array([.067, .117, .183, .217, .350, .317, .417]); R = 6
U0 = (0.1, 0.7, 0.4); U1 = (0.3, 0.9, 0.75)   # (low, high, P(high)) per class
U_RND = 2.0 ** -53; ROUNDINGS_PER_TERM = 25
w1F = [Fr(x) for x in ('.700', '.750', '.783', '.800', '.817', '.567', '.200')]
w0F = [Fr(x) for x in ('.067', '.117', '.183', '.217', '.350', '.317', '.417')]
U0F = (Fr('0.1'), Fr('0.7'), Fr('0.4')); U1F = (Fr('0.3'), Fr('0.9'), Fr('0.75'))
def binom_exact(n, p): return np.array([float(comb(n, k) * p**k * (1 - p)**(n - k)) for k in range(n + 1)])
def mu_exact(M, m, y, sig):
    """exact class mean of the hard pilot curve under WR panels (same law as core.panel_pmf)."""
    N, K = (M - 1, m - 1 if y == 0 else m) if sig.startswith('LOO') else (M, m)
    p = Fr(K, N); w = w0F if y == 0 else w1F
    return sum(comb(R, k) * p**k * (1 - p)**(R - k) * w[k] for k in range(R + 1))
def gamma(n): return n * U_RND / (1 - n * U_RND)
ENC = [0.0]; MARG = [1.0]

def tables(M, m, sig):
    n = M - m
    mu0 = mu_exact(M, m, 0, sig); mu1 = mu_exact(M, m, 1, sig)
    a = np.arange(m + 1); c = np.arange(n + 1)
    pAw = binom_exact(m, mu0); pBw = binom_exact(m, U0F[2]); pAc = binom_exact(n, mu1); pBc = binom_exact(n, U1F[2])
    Aw = a[:, None, None, None]; Uw = (U0[0] * (m - a) + U0[1] * a)[None, :, None, None]
    Ac = c[None, None, :, None]; Uc = (U1[0] * (n - c) + U1[1] * c)[None, None, None, :]
    P = pAw[:, None, None, None] * pBw[None, :, None, None] * pAc[None, None, :, None] * pBc[None, None, None, :]
    return Aw, Uw, Ac, Uc, P, m / M

def g(T, al, right_limit_at_zero=True):
    Aw, Uw, Ac, Uc, P, q = T
    num = (1 - al) * Aw + al * Uw; den = (1 - al) * (Aw + Ac) + al * (Uw + Uc)
    if al == 0:   # alpha -> 0+ : on S=0 realizations every alpha>0 gives U_w/U_S
        S = Aw + Ac
        return np.where(S > 0, Aw / np.where(S > 0, S, 1), Uw / (Uw + Uc)) + 0 * P
    return num / den + 0 * P

def enclosure(T):
    e = gamma(T[4].size + ROUNDINGS_PER_TERM) + 2 * U_RND; ENC[0] = max(ENC[0], e); return e
def drift(T, al): return float((T[4] * g(T, al)).sum()) - T[5]
def cell_bound(T, a, b): return float((T[4] * np.maximum(g(T, a), g(T, b))).sum()) - T[5]

def certify_tail(T, lo, depth=40):
    """certify E g - q < 0 on (lo, 1] by adaptive cells; returns number of cells or None."""
    stack = [(lo, 1.0, 0)]; cells = 0
    while stack:
        a, b, d = stack.pop()
        cb = cell_bound(T, a, b)
        if cb < -enclosure(T): cells += 1; MARG[0] = min(MARG[0], -cb); continue
        if d >= depth: return None
        mid = 0.5 * (a + b); stack += [(a, mid, d + 1), (mid, b, d + 1)]
    return cells

ref = {('LOO-WR', 8): 0.2377, ('LOO-WR', 16): 0.2966, ('LOO-WR', 32): 0.3217, ('LOO-WR', 64): 0.3339,
       ('SI-WR', 8): 0.0, ('SI-WR', 16): 0.1130, ('SI-WR', 32): 0.2405, ('SI-WR', 64): 0.2957}
for (sig, M), a_hat in ref.items():
    Ts = [tables(M, m, sig) for m in range(1, M)]
    eps = 1e-4
    # float endpoints chosen on the safe side of the displayed decimals
    up = float(np.nextafter(a_hat + eps, 0.0)) if a_hat > 0 else 0.0
    ncells = [certify_tail(T, up) for T in Ts]
    ok_up = all(c is not None for c in ncells)
    if a_hat > 0:
        low = float(np.nextafter(a_hat - eps, 1.0)); ds = [drift(T, low) for T in Ts]
        mstar = 1 + int(np.argmax(ds)); dl = ds[mstar - 1]; ok_low = dl > enclosure(Ts[mstar - 1])
        MARG[0] = min(MARG[0], dl)
        msg = f"unsafe at alpha={low:.4f} (max_m drift {dl:+.2e} at m={mstar})"
    else:
        ok_low = True; msg = "alpha*=0: no unsafe point needed"
    print(f"{sig:6s} M={M:2d}: certified (alpha*_M in [{max(a_hat-eps,0):.4f}, {up:.4f}]): tail safe={ok_up} "
          f"({sum(c for c in ncells if c)} cells); {msg}")
    assert ok_up and ok_low
# the exact class means agree with the float panel law used elsewhere
from core import panel_pmf
for sig in ('LOO-WR', 'SI-WR'):
    for M in (8, 64):
        for m in (1, M - 1):
            assert abs(float(mu_exact(M, m, 0, sig)) - panel_pmf(R, M, m, 0, sig) @ w0) < 1e-15
print(f"round-off enclosure: largest |computed - exact| bound = {ENC[0]:.3e} (<= 1.4e-10); "
      f"smallest certified margin = {MARG[0]:.3e}")
assert ENC[0] <= 1.4e-10 and MARG[0] > ENC[0]
print("Example 3.1 thresholds certified to +/-1e-4 (every margin exceeds the round-off enclosure)")
