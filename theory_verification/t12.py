"""Exact checks of counterexamples and witnesses stated in C5_THEOREMS_AND_PROOFS.md: Lemma 1(b,c), Lemma 2(d,e),
Prop. 1.0 zero branch, Cor. 1.1(5), Prop. 1.2(c,d), Prop. 1.3, Thm. 2 and Remark 2.1, Thm. 3(b), Thm. 4(B) and (ii)."""
import numpy as np
from fractions import Fraction as F
from itertools import product, combinations
from math import comb, log, ceil
from scipy.stats import binom

def drift_enum(laws, m):
    """exact drift for independent heterogeneous slots with finite-support laws (Fractions).
    laws[i] = list of (value, prob); slots 0..m-1 wrong. Hold rule on S=0."""
    M = len(laws); q = F(m, M); tot = F(0)
    for combo in product(*laws):
        p = F(1); v = []
        for (val, pr) in combo: p *= pr; v.append(val)
        S = sum(v); g = (sum(v[:m]) / S) if S > 0 else q
        tot += p * g
    return tot - q

def bern(mu): return [(F(1), F(mu)), (F(0), 1 - F(mu))]
def point(v): return [(F(v), F(1))]

def lemma2c_bern(M, m, mu0, mu1):
    """Lemma 2(c) closed form (homogeneous Bernoulli), exact polynomial integration."""
    from numpy.polynomial import polynomial as P
    a = P.polypow([1 - mu0, mu0], m - 1); b = P.polypow([1 - mu1, mu1], M - m - 1)
    I = P.polyval(1.0, P.polyint(P.polymul(a, b)))
    return m * (M - m) / M * (mu0 - mu1) * I

print("A2c wrong-sign certificate: M=4, m=3, R=3, LOO-WOR, wrong partition (2,1)")
laws = [point(1), point(1), point(0), bern(F(7, 10))]
d = drift_enum(laws, 3); share = d + F(3, 4)
print(f"   exact next wrong share {share}, drift {d}"); assert share == F(23, 30) and d == F(1, 60)
mu0_avg = F(2, 3); mu1 = F(7, 10)
print(f"   old two-mean test: mu0={mu0_avg} < mu1={mu1} would certify NEGATIVE drift (wrong)")
print(f"   new conservative homogeneous test: max_l mu0_l = 1 > mu1 = 7/10 -> no certificate (correct)")
# heterogeneous Laplace (Lemma 2(d)) vs enumeration on random lattice laws
rng = np.random.default_rng(12); L = 6; worst = 0.0
from numpy.polynomial import polynomial as P
def lap_het(laws_v, m):
    """laws_v[i]: prob vector over {0,1/L,...,1}. Delta = sum_{i in Iw} I_i - q sum_i I_i,
    I_i = int_0^inf psi_i prod_{j!=i} phi_j dt = L int_0^1 (psi_i(x)/x) prod phi_j(x) dx, x=e^{-t/L}."""
    M = len(laws_v); I = []
    for i in range(M):
        pv = laws_v[i]; psi_over_x = np.array([pv[v] * v / L for v in range(1, L + 1)])
        poly = psi_over_x
        for j in range(M):
            if j != i: poly = P.polymul(poly, laws_v[j])
        I.append(L * P.polyval(1.0, P.polyint(poly)))
    I = np.array(I); return I[:m].sum() - m / M * I.sum()
def conv_het(laws_v, m):
    M = len(laws_v); Aw = np.array([1.0]); Ac = np.array([1.0])
    for i in range(M):
        if i < m: Aw = np.convolve(Aw, laws_v[i])
        else: Ac = np.convolve(Ac, laws_v[i])
    a = np.arange(len(Aw))[:, None]; c = np.arange(len(Ac))[None, :]; S = a + c
    g = np.where(S > 0, a / np.where(S > 0, S, 1), m / M)
    return float((Aw[:, None] * Ac[None, :] * g).sum()) - m / M
for _ in range(200):
    M = int(rng.integers(2, 9)); m = int(rng.integers(1, M))
    laws_v = [rng.dirichlet(np.ones(L + 1) * 0.5) for _ in range(M)]
    worst = max(worst, abs(lap_het(laws_v, m) - conv_het(laws_v, m)))
print(f"   Lemma 2(d) heterogeneous Laplace vs convolution, 200 random cases: max error {worst:.1e}"); assert worst < 1e-12
# Lemma 2(e) slotwise monotone coupling: raising one wrong slot law stochastically never lowers drift
viol = 0
for _ in range(300):
    M = int(rng.integers(2, 7)); m = int(rng.integers(1, M))
    laws_v = [rng.dirichlet(np.ones(L + 1)) for _ in range(M)]
    i = int(rng.integers(0, M)); up = laws_v[i].copy()
    k = int(rng.integers(0, L)); mass = up[k] * rng.random(); up[k] -= mass; up[k + 1] += mass  # shift mass upward
    new = list(laws_v); new[i] = up
    dlt = conv_het(new, m) - conv_het(laws_v, m)
    if (i < m and dlt < -1e-14) or (i >= m and dlt > 1e-14): viol += 1
print(f"   Lemma 2(e) slotwise monotonicity, 300 random upward shifts: {viol} violations"); assert viol == 0

print("correct-answer partition: M=4, m=2, R=1, LOO, acceptance 1/2+0.3*1{agreement}")
d_distinct = drift_enum([bern(F(1, 2))] * 4, 2)
mu1 = F(1, 2) + F(3, 10) * F(1, 3)
d_equal = drift_enum([bern(F(1, 2))] * 2 + [bern(mu1)] * 2, 2)
print(f"   distinct correct labels: drift {d_distinct}; equal correct labels: mu1={mu1}, drift {d_equal} = {float(d_equal):.5f}")
assert d_distinct == 0 and d_equal < 0 and mu1 == F(3, 5)

print("zero denominator: both class laws delta_0 -> S=0 a.s., hold rule -> drift exactly 0")
assert drift_enum([point(0)] * 4, 2) == 0

print("lattice resonance: hard LOO, R=1, w0(k)=1/4+3k/8, w1(k)=3/8+k/8")
for M in [6, 8, 10, 12, 50, 51]:
    G = [F(1, 4) + F(3, 8) * F(m - 1, M - 1) - F(3, 8) - F(1, 8) * F(m, M - 1) for m in range(1, M)]
    zeros = [m for m in range(1, M) if G[m - 1] == 0]
    signs = ''.join('+' if g > 0 else ('-' if g < 0 else '0') for g in G)
    print(f"   M={M}: sign(G_M(m)) m=1..M-1: {signs}  exact zero at m={zeros} (q=1/2+1/M -> m={F(M,2)+1})")
    if M % 2 == 0: assert zeros == [M // 2 + 1]
q = F(1, 2); D = F(3, 8) - F(1, 8); Lc = (1 - q) * F(3, 8) + q * F(1, 8)
print(f"   q*=1/2, D={D}, L={Lc}, delta=L/D={Lc/D}  (=1: no integer strictly between Mq* and Mq+ for even M)")
assert Lc / D == 1

print("zero-witness boundary: M=3, R=2, wbar1=1/2, G_inf=(q-3/4)(q-7/8)/2")
Gi = lambda x: (x - F(3, 4)) * (x - F(7, 8)) / 2
w0b = lambda x: F(1, 2) + Gi(x)
b0 = [w0b(F(0)), None, w0b(F(1))]; b0[1] = (w0b(F(1, 2)) - b0[0] / 4 - b0[2] / 4) * 2
print(f"   Bernstein coefficients of wbar0: {[str(b*64)+'/64' for b in b0]}"); assert [b * 64 for b in b0] == [53, 27, 33]
dG = (F(7, 8) - F(3, 4)) / 2
print(f"   G'(7/8)={dG} > 0 (repelling); G_inf(2/3)={Gi(F(2,3))} > 0")
assert dG > 0 and Gi(F(2, 3)) == F(5, 576)
# SI-WR binary at M=3, m=2: G_M = G_inf(2/3) > 0 -> collapse (Lemma 2(c)); compute exact
mu0 = sum(F(comb(2, k)) * F(2, 3)**k * F(1, 3)**(2 - k) * b0[k] for k in range(3)); mu1 = F(1, 2)
d = drift_enum([bern(mu0)] * 2 + [bern(mu1)], 2)
print(f"   SI-WR binary, M=3, m=2: mu0={mu0}, drift {d} > 0"); assert d > 0
# (c) limit at mu0 = 0
for M in [3, 5, 9]:
    for mu1v in [F(1, 3), F(7, 10)]:
        dd = drift_enum([bern(0)] * (M - 1) + [bern(mu1v)], M - 1)
        assert dd == -F(M - 1, M) * mu1v
print("   Prop 1.2(c) at mu0=0 equals -(M-1)mu1/M exactly (M=3,5,9)")

print("peer-sharing covariance: LOO-WOR, R=2, q=1/4, W=1/2+t 1{k=1}(th1+th2), Rademacher types")
def Mcov(M, t):
    m = M // 4  # q = 1/4; take i, j both wrong (class of i,j only matters at O(1/M^2))
    tot = F(0)
    for lw in (0, 1):  # class of common peer l
        nl = (m - 2) if lw else (M - m)       # number of candidate l of this class outside {i,j}
        # given l in pi_i, the other peer is uniform over [M]\{i,l}: wrong count among them
        wrong_left = m - 1 - lw
        p_k1 = F(M - 2 - wrong_left, M - 2) if lw else F(wrong_left, M - 2)   # P(k_i=1 | l in pi_i)
        tot += nl * (F(2, M - 1) * p_k1)**2
    return M * t * t * tot
t = F(1, 4)
for M in [40, 400, 4000, 40000]:
    print(f"   M={M:6d}: M*Cov(W_i,W_j) = {float(Mcov(M,t)):.6f}")
print(f"   limit 3t^2/4 = {float(3*t*t/4):.6f}; old coefficient 9t^2/16 = {float(9*t*t/16):.6f}")
assert abs(float(Mcov(40000, t)) - 3 / 64) < 1e-4
qf = F(1, 4); R = 2
cC = sum((qf if x == 0 else 1 - qf) * (t * t) * ((1 - qf) if x == 0 else qf)**2 for x in (0, 1))  # k=1{x=0}+Bin(R-1,q): P(k=1|x)
print(f"   corrected formula R^2 sum_x p_x c^C_x = {R*R*cC} = 3t^2/4: {R*R*cC == 3*t*t/4}"); assert R * R * cC == 3 * t * t / 4

print("WR repeated-peer class-mean term: R=2, wrong W=1/2+t 1{th_p1=th_p2}, continuous types")
for M in [5, 10, 100]:
    p_rep = F(1, M - 1)   # LOO-WR, R=2: P(p1=p2)
    print(f"   M={M}: LOO-WR gap = t*P(repeat) = t/{M-1}; fresh-peer gap = 0; binom(R,2)/(M-1) = {F(comb(2,2), M-1)}")
    assert p_rep == F(comb(2, 2), M - 1)
for M, R in [(10, 3), (7, 7), (50, 4)]:
    assert F(comb(M - 1, R - 1), comb(M, R)) == F(R, M)   # SI-WOR self-hit
print("   SI-WOR self-hit probability = R/M exactly (checked); SI-WR = 1-(1-1/M)^R")

print("Theorem 2 variance definition: 4|M, q=1/2, wrong weights half 1 half 0, correct 1/2")
for M in [4, 8, 12]:
    m = M // 2
    laws = [point(1)] * (m // 2) + [point(0)] * (m // 2) + [point(F(1, 2))] * (M - m)
    d = drift_enum(laws, m)
    q = F(1, 2); mu0 = F(1, 2); mu1 = F(1, 2); Z = F(1, 2)
    spurious = q * (1 - q) * (mu0 * 0 - mu1 * F(1, 4)) / (M * Z**3)
    print(f"   M={M}: exact drift {d}; average within-slot variance term 0; selected-slot variance term {spurious} = -1/(4M)")
    assert d == 0 and spurious == -F(1, 4 * M)

print("global resampling: wrong weights 1,0; two correct Bern(3/5)")
d = drift_enum([point(1), point(0), bern(F(3, 5)), bern(F(3, 5))], 2)
J = F(3, 5) - F(1, 2)
print(f"   pooled J = {J} > 0, exact drift {d} > 0"); assert d == F(1, 50) and J == F(1, 10)

print("discrete passage times: ratios 4 and 3, log-odds distance log 2")
print(f"   rounds: {ceil(log(2)/log(4))} vs {ceil(log(2)/log(3))} (equal); continuous times {log(2)/log(4):.4f} < {log(2)/log(3):.4f}")
assert ceil(log(2) / log(4)) == ceil(log(2) / log(3)) == 1

print("threshold discontinuity: M=2, W_w=U_w=1/2, W_c=1, U_c=1/8 w.p. p else 1")
def drift_M2(a, p):
    a = F(a); g1 = F(1, 2) / (F(1, 2) + (1 - a) + a * F(1, 8)); g2 = F(1, 2) / (F(1, 2) + 1)
    return p * g1 + (1 - p) * g2 - F(1, 2)
for p in [F(5, 14) - F(1, 10**6), F(5, 14), F(5, 14) + F(1, 10**6)]:
    grid = [F(k, 200) for k in range(201)]
    safe_tail = all(drift_M2(a, p) < 0 for a in grid[1:])
    print(f"   p={float(p):.7f}: drift at alpha=1 = {float(drift_M2(1,p)):+.2e}; all alpha in (0,1] safe on grid: {safe_tail}")
Ju = lambda p: p * F(1, 8) + (1 - p) - F(1, 2)
print(f"   J_u(5/14) = {Ju(F(5,14))} > 0; alpha* jumps 0 -> 1 across p=5/14 (drift increasing in alpha: each realization's g is nondecreasing)")
assert drift_M2(1, F(5, 14)) == 0 and Ju(F(5, 14)) > 0

print("tied-state rate: SI-WR, R=1, m=1; wrong 1/2; correct 1/2 at k=0, {1/4,3/4} at k=1")
from scipy.optimize import brentq
def drift14(M, a):
    # correct slot law (SI-WR, k~Bern(1/M)): 1/2 w.p. 1-1/M; 1/4 or 3/4 w.p. 1/(2M) each; anchors u0=1/4,u1=3/4
    vals = np.array([0.5, 0.25, 0.75]); pr = np.array([1 - 1 / M, 0.5 / M, 0.5 / M])
    W1 = (1 - a) * vals + 0.75 * a; W0 = (1 - a) * 0.5 + 0.25 * a; n = M - 1
    # sum of n iid correct weights: enumerate counts (c_half, c_low, c_high)
    tot = 0.0
    from scipy.stats import multinomial
    for cl in range(n + 1):
        for ch in range(n + 1 - cl):
            ch0 = n - cl - ch; pmf = multinomial.pmf([ch0, cl, ch], n, pr)
            Ac = ch0 * W1[0] + cl * W1[1] + ch * W1[2]
            tot += pmf * W0 / (W0 + Ac)
    return tot - 1 / M
for M in [8, 16, 32]:
    s12 = (1 / M) / 16
    b = brentq(lambda a: drift14(M, a), 0, 0.5, xtol=1e-14) if drift14(M, 0) > 0 else 0.0
    print(f"   M={M}: s1^2-s0^2 = {s12:.5f} = 1/(16M); exact boundary {b:.3e}; M*boundary={M*b:.4f}; M^2*boundary={M*M*b:.4f}")
    assert M * M * b < 1.0

print("uncertified fallback: M=2, m=1, U_w=1/2, U_c in {1/8,1} equiprobable (pure anchor)")
d = drift_enum([point(F(1, 2)), [(F(1, 8), F(1, 2)), (F(1), F(1, 2))]], 1)
print(f"   pure-anchor drift {d} > 0 although J_u = {F(9,16)-F(1,2)} > 0"); assert d == F(1, 15)
# discontinuity at alpha=0: all peer weights zero
gz = lambda a: (F(1, 2) if a == 0 else (a * F(1, 4)) / (a * F(1, 4) + a * F(3, 4)))
print(f"   all-zero peer weights, U_w=1/4, U_c=3/4: g(0)={gz(0)} (hold), g(alpha>0)={gz(F(1,10))}")

print("envelope with exact bands F(0)=0, F(1)=1 on grid {0,1}")
Fplus = [F(0), F(1)]   # exact bands at u_0=0, u_1=1
Flo_at0 = min(Fplus[1:])   # old: min_{i>=j+1} F^+_i on [u_0,u_1)
print(f"   old F^lo on [0,1) = {Flo_at0} -> delta_0, violating the band F(0)=0; still a valid dominating CDF (conservative)")
assert Flo_at0 == 1
print("all witnesses verified")
