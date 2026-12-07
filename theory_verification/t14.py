"""Exact rational checks of witnesses stated in C5_THEOREMS_AND_PROOFS.md: Def. 1 presentation order; Prop. 1.3(2);
Cor. 1.1(4); Thm. 2(c) and Remarks 2.1-2.2; Thm. 3(a)(3), (b)(1)-(3); Thm. 4(B); Section 8(3)."""
from fractions import Fraction as F
from itertools import product, permutations
from math import comb
import numpy as np

def drift_enum(laws, m):
    M = len(laws); q = F(m, M); tot = F(0)
    for combo in product(*laws):
        p = F(1); v = []
        for (val, pr) in combo: p *= pr; v.append(val)
        S = sum(v); tot += p * ((sum(v[:m]) / S) if S > 0 else q)
    return tot - q
def bern(mu): return [(F(1), F(mu)), (F(0), 1 - F(mu))]
def point(v): return [(F(v), F(1))]

print("anchored sign shortcut: M=2, m=1, peer W_w=0, W_c=1, alpha=1, U_w=1/2, U_c in {1/8,1}")
a = F(1)
lw = [((1 - a) * 0 + a * F(1, 2), F(1))]
lc = [((1 - a) * 1 + a * u, F(1, 2)) for u in (F(1, 8), F(1))]
d = drift_enum([lw, lc], 1)
print(f"   peer means 0 < 1; mixed means {F(1,2)} < {F(9,16)}; exact drift {d}"); assert d == F(1, 15)

print("WOR presentation order: M=3, R=2, LOO-WOR, correct weight 1/2, wrong weight 1 iff first peer wrong")
def drift_order(classes, order_rule):
    M = len(classes); m = classes.count(0); laws = []
    for i in range(M):
        if classes[i] == 1: laws.append(point(F(1, 2))); continue
        others = [j for j in range(M) if j != i]
        if order_rule == 'increasing': pres = [tuple(others)]
        else: pres = list(permutations(others))
        pw = F(sum(1 for t in pres if classes[t[0]] == 0), len(pres))
        laws.append([(F(1), pw), (F(0), 1 - pw)])
    # reorder so wrong slots come first (drift_enum convention)
    idx = [i for i in range(M) if classes[i] == 0] + [i for i in range(M) if classes[i] == 1]
    return drift_enum([laws[i] for i in idx], m)
for rule in ['increasing', 'uniform']:
    d1 = drift_order([0, 0, 1], rule); d2 = drift_order([1, 0, 0], rule)
    print(f"   {rule:10s} order: (w,w,c) drift {d1}, (c,w,w) drift {d2}")
assert drift_order([0, 0, 1], 'increasing') == F(2, 15) and drift_order([1, 0, 0], 'increasing') == F(-2, 3)
assert drift_order([0, 0, 1], 'uniform') == drift_order([1, 0, 0], 'uniform')

print("WR repeat shift with class labels held fixed (exact enumeration over LOO-WR index pairs, R=2)")
def wr_mean(M, m, W):
    """exact mean weight of a wrong target under LOO-WR, R=2; slots 0..m-2 eligible wrong, rest correct.
    W(labels, same_index) -> weight; same_index marks p1==p2 (the verifier sees one text twice)."""
    N = M - 1; tot = F(0)
    for p1 in range(N):
        for p2 in range(N):
            lab = (int(p1 >= m - 1), int(p2 >= m - 1)); tot += W(lab, p1 == p2)
    return tot / (N * N)
for M, m in [(9, 5), (21, 11), (101, 51)]:
    N = M - 1; p = F(m - 1, N)
    # (i) count-only W_w = 1{k=2}; repeat changes nothing once labels are fixed
    W1 = lambda lab, same: F(int(lab == (0, 0)))
    exact = wr_mean(M, m, W1); mu_bin = p * p; r_new = F(0)
    p_rep = F(1, N); old_r = p - F((m - 1) * (m - 2), N * (N - 1))   # old r: repeated vs distinct-index panels
    assert exact == mu_bin + r_new / N and exact != mu_bin + old_r / N
    # (ii) type-equality rule: W_w = 1/2 + t 1{theta_p1 = theta_p2}, continuous types: equal only on a repeat
    t = F(1, 4); W2 = lambda lab, same: F(1, 2) + t * int(same)
    exact2 = wr_mean(M, m, W2); r0 = t                      # repeat: types equal; redraw (same class): a.s. unequal
    assert exact2 == F(1, 2) + r0 / N
    print(f"   M={M}: count-only exact {exact} = mu_bin + 0 (old r0 would give {float(mu_bin + old_r/N):.6f}); "
          f"type-equality exact {exact2} = 1/2 + t/N")
print("sufficient-not-necessary: constant weights 1/4 (wrong), 3/4 (correct): sign agreement at every mixed state")
for M in [3, 5, 8]:
    for m in range(1, M):
        assert drift_enum([point(F(1, 4))] * m + [point(F(3, 4))] * (M - m), m) < 0
print("   all mixed states negative, pooled J=+1/2 (agreement without Bernoulli laws)")

print("rational endpoint evaluation at p=5/14: Delta(alpha=1)")
p = F(5, 14)
def drift_M2(a):
    a = F(a); return p * F(1, 2) / (F(1, 2) + (1 - a) + a * F(1, 8)) + (1 - p) * F(1, 2) / F(3, 2) - F(1, 2)
d_exact = lambda a: p * F(1, 2) / (F(1, 2) + (1 - F(a)) + F(a) * F(1, 8)) + (1 - p) * F(1, 2) / F(3, 2) - F(1, 2)
# derivative at alpha=1 in closed form: p*(1/2)*(7/8)/(5/8)^2
dd = p * F(1, 2) * F(7, 8) / F(5, 8)**2
print(f"   Delta(1) = {drift_M2(1)} exactly -> alpha*_2 = 1 certified by exact evaluation; dDelta/dalpha(1) = {dd} (transverse)")
assert drift_M2(1) == 0 and dd == F(2, 5) and all(d_exact(F(k, 10)) < 0 for k in range(10))
print("Cor 1.1(4) needs U: hard WR, R=2, wbar1=1/2, wbar0=1/2+(q-1/3)(q-2/3)/2")
wb0 = lambda x: F(1, 2) + (x - F(1, 3)) * (x - F(2, 3)) / 2
b = [wb0(F(0)), None, wb0(F(1))]; b[1] = (wb0(F(1, 2)) - b[0] / 4 - b[2] / 4) * 2
assert all(0 <= c <= 1 for c in b); print(f"   Bernstein coefficients {[str(c) for c in b]}")
for k in [1, 3, 10, 100]:
    M = 3 * k + 2; m = k + 1
    G_SI = wb0(F(m, M)) - F(1, 2); G_LOO = wb0(F(m - 1, M - 1)) - F(1, 2)
    print(f"   M={M}, m={m} (q={float(F(m,M)):.4f}): SI-WR gap {float(G_SI):+.2e}, LOO-WR gap {float(G_LOO):+.2e}")
    assert G_SI < 0 < G_LOO      # opposite exact signs (Lemma 2(c)), near q=1/3, far from selected root 2/3

print("omission of G<=0 states is sufficient, not necessary: SI-WR, wrong Bern(q), correct Bern(1/2), anchors 1/4, 3/4")
for M in [4, 6]:
    for m in range(1, M):
        q = F(m, M)
        if q > F(1, 2): continue
        for a in [F(1, 100), F(1, 10), F(1, 2), F(1)]:
            lw = [((1 - a) * 1 + a * F(1, 4), q), ((1 - a) * 0 + a * F(1, 4), 1 - q)]
            lc = [((1 - a) * 1 + a * F(3, 4), F(1, 2)), ((1 - a) * 0 + a * F(3, 4), F(1, 2))]
            assert drift_enum([lw] * m + [lc] * (M - m), m) < 0
print("   every q<=1/2 (including the tie q=1/2) strictly safe for alpha in {0.01,0.1,0.5,1}")

print("sign of the second-moment term in the drift (Example 1.1, deterministic weights, SI)")
# at q*=1/2, mbar20-mbar21 = q(1-q)/(4R) > 0; drift normalization term = q(1-q)(mu0 s1^2 - mu1 s0^2)/(M Z^3) with s1^2=0
R = 3; q = F(1, 2); w = F(1, 2); diff = q * (1 - q) / (4 * R)    # mbar20 - mbar21 = s0^2 - s1^2 at equal means
term = q * (1 - q) * (w * 0 - w * diff) / w**3                   # times 1/M
print(f"   mbar20-mbar21 = {diff} > 0; M x drift term = {term} = -q(1-q)/w*^2 x diff: {term == -q*(1-q)/w**2*diff}")
assert term == -q * (1 - q) / w**2 * diff
print("sign-law and presentation-order witnesses verified")

# ---------------- anchor bands, position pairs, final cell ----------------
print("binary anchors at alpha=1 use anchor bands, not peer bands: M=2, m=1, peer 0/1, anchors identically 1")
lw = [(F(1), F(1))]; lc = [(F(1), F(1))]                    # resampling weights at alpha=1 = anchors = 1
d_exact = drift_enum([lw, lc], 1)
def lemma2c(mu0, mu1, M, m):                                # sign/value of Lemma 2(c) closed form (exact quadrature of a polynomial)
    from numpy.polynomial import polynomial as P
    poly = P.polypow([1 - mu0, mu0], m - 1); poly = P.polymul(poly, P.polypow([1 - mu1, mu1], M - m - 1))
    integ = sum(F(c).limit_denominator(10**12) / (j + 1) for j, c in enumerate(poly))
    return F(m * (M - m), M) * (F(mu0) - F(mu1)) * integ
d_peer = lemma2c(0.0, 1.0, 2, 1); d_anchor = lemma2c(1.0, 1.0, 2, 1)
print(f"   exact drift {d_exact}; peer-band closed form {d_peer} (would certify negative); anchor-band closed form {d_anchor}")
assert d_exact == 0 and d_peer < 0 and d_anchor == 0

print("repeat shift averaged over position pairs: LOO-WR, R=3, wrong weight 1{theta_pi(1)=theta_pi(2)}, atomless types")
for M in (9, 21):
    N = M - 1
    exact = F(sum(1 for a in range(N) for b in range(N) for c in range(N) if a == b), N**3)
    r_pairs = {(1, 2): F(1), (1, 3): F(0), (2, 3): F(0)}       # labels-fixed shift per designated position pair
    r_avg = sum(r_pairs.values()) / 3                          # designated pair uniform among C(3,2) pairs
    pred_avg = comb(3, 2) * r_avg / N; pred_fixed = comb(3, 2) * r_pairs[(1, 2)] / N
    print(f"   M={M}: exact {exact} = 1/N; averaged-pair prediction {pred_avg}; fixed-pair prediction {pred_fixed} = 3/N")
    assert exact == F(1, N) == pred_avg and pred_fixed == F(3, N)

print("final cell needs g(1-) and a separate endpoint check: M=2, m=1, W_w~Bern(11/20), W_c~Bern(1/2), U_w=0, U_c~Bern(1/10)")
q = F(1, 2)
real = [((ww, wc, uc), pw * pc * pu) for ww, pw in ((1, F(11, 20)), (0, F(9, 20))) for wc, pc in ((1, F(1, 2)), (0, F(1, 2)))
        for uc, pu in ((1, F(1, 10)), (0, F(9, 10)))]
def gpt(r, al):
    (Aw, Ac, Uc) = r; Uw = 0; S = Aw + Ac; US = Uw + Uc
    if al == '0+': return F(Aw, S) if S else (F(Uw, US) if US else q)
    if al == '1-': return F(Uw, US) if US else (F(Aw, S) if S else q)
    al = F(al); Sa = (1 - al) * S + al * US
    return ((1 - al) * Aw + al * Uw) / Sa if Sa else q
Eg = lambda al: sum(pr * gpt(r, al) for r, pr in real)
print(f"   E g(0+) = {Eg('0+')}, E g(1-) = {Eg('1-')}, E g(1) = {Eg(1)}")
assert (Eg('0+'), Eg('1-'), Eg(1)) == (F(411, 800), F(189, 400), F(9, 20))
vals = [Eg(F(k, 20)) for k in range(1, 20)]
assert all(x > y for x, y in zip(vals, vals[1:]))           # interior expectation strictly decreasing
hold_part = sum(pr * max(gpt(r, F(999, 1000)), gpt(r, 1)) for r, pr in real if r[2] == 0)
assert hold_part == F(459, 800)
for a in (F(9, 10), F(99, 100), F(999, 1000)):
    with_g1 = sum(pr * max(gpt(r, a), gpt(r, 1)) for r, pr in real)
    with_g1m = sum(pr * max(gpt(r, a), gpt(r, '1-')) for r, pr in real)
    assert with_g1 > q and (a < F(99, 100) or with_g1m < q)
print(f"   U_c=0 event alone contributes {hold_part} > 1/2 to E max(g(a+),g(1)) for every final cell (a,1];")
print("   with g(1-) the final cell (0.99,1) certifies (< 1/2), and g(1)=9/20 < 1/2 is checked separately")
print("anchor-band, position-pair and final-cell witnesses verified")

# ---------------- left-limit condition, normalization channel, zero conventions ----------------
print("left-limit condition: M=2, m=1, W_w=1, W_c=1/2, U_w in {0,1/4} equiprobable, U_c~Bern(5/11)")
q = F(1, 2)
realB = [((uw, uc), pw * pc) for uw, pw in ((F(0), F(1, 2)), (F(1, 4), F(1, 2))) for uc, pc in ((F(1), F(5, 11)), (F(0), F(6, 11)))]
def gB(r, al):
    uw, uc = r; Aw, Ac = F(1), F(1, 2); US = uw + uc
    if al == '1-': return uw / US if US else Aw / (Aw + Ac)
    al = F(al); Sa = (1 - al) * (Aw + Ac) + al * US
    return ((1 - al) * Aw + al * uw) / Sa if Sa else q
DB = lambda al: sum(pr * gB(r, al) for r, pr in realB) - q
formula = lambda a: 3 * (1 - a) * (18 * a * a - 91 * a + 66) / (11 * (6 - 5 * a) * (3 - a) * (6 - a))
assert all(DB(F(k, 50)) == formula(F(k, 50)) for k in range(50))
root = (91 - 3529 ** 0.5) / 36
assert DB('1-') == 0 and DB(1) == F(-1, 22)
assert DB(F(877, 1000)) > 0 > DB(F(878, 1000)) and all(DB(F(k, 1000)) < 0 for k in range(878, 1000, 7))
for a in (F(9, 10), F(99, 100), F(9999, 10000)):
    assert sum(pr * max(gB(r, a), gB(r, '1-')) for r, pr in realB) - q >= 0
print(f"   Delta = closed form on [0,1); simple root {root:.6f}; Delta(1-) = {DB('1-')}, Delta(1) = {DB(1)};")
print("   E max(g(a+), g(1-)) - 1/2 >= 0 for every final cell: left-limit condition fails, cells cannot certify; exact root isolation does")
J_u = F(5, 11) - F(1, 8); assert J_u > 0

print("third channel (finite-pool normalization nu): one prompt, M=2, m=1, W_w=1/2, W_c in {1/8,1}")
Jagg = (F(1, 8) + 1) / 2 - F(1, 2); dr = drift_enum([[(F(1, 2), F(1))], [(F(1, 8), F(1, 2)), (F(1), F(1, 2))]], 1)
Z = q * F(1, 2) + q * F(9, 16); between = -(1 / Z) * (q * (1 - q) * Jagg)    # covariances vanish (one prompt)
nu = dr - between
print(f"   J_agg = {Jagg} > 0, exact drift {dr} > 0; between-prompt part {between}; nu = {nu} > 0")
assert Jagg == F(1, 16) and dr == F(1, 15) and nu == dr + F(1, 34) and nu > 0

print("zero conventions: alpha=0 all-zero peer weights -> hold rule, drift 0; R=1 has no position pairs")
assert drift_enum([[(F(0), F(1))], [(F(0), F(1))], [(F(0), F(1))]], 2) == 0 and comb(1, 2) == 0
print("left-limit, normalization-channel and zero-convention witnesses verified")

# ---------------- Theorem 2, Remark 2.2 ----------------
print("Rem. 2.2 within-pool covariance C = Cov(Y,T): Delta = (q(1-q)D - C)/Z exactly; two-replicate estimator mean C; plug-in mean C/2")
def joint_YT(laws, m):
    M = len(laws); q = F(m, M); out = []
    for combo in product(*laws):
        p = F(1); v = []
        for (val, pr) in combo: p *= pr; v.append(val)
        S = sum(v); out.append(((sum(v[:m]) / S) if S > 0 else q, S / M, p))
    return out
def check_cov(laws, m):
    M = len(laws); q = F(m, M); J = joint_YT(laws, m)
    EY = sum(p * y for y, t, p in J); ET = sum(p * t for y, t, p in J); EYT = sum(p * y * t for y, t, p in J)
    C = EYT - EY * ET
    a0 = sum((val * pr for i in range(m) for val, pr in laws[i]), F(0)) / M
    a1 = sum((val * pr for i in range(m, M) for val, pr in laws[i]), F(0)) / M
    Z = a0 + a1
    assert EYT == a0 and ET == Z
    if Z > 0: assert EY - q == ((1 - q) * a0 - q * a1 - C) / Z
    if m in (0, M): assert C == 0
    est = sum(p1 * p2 * (y1 - y2) * (t1 - t2) / 2 for y1, t1, p1 in J for y2, t2, p2 in J)
    plug = sum(p1 * p2 * ((y1 * t1 + y2 * t2) / 2 - (y1 + y2) * (t1 + t2) / 4) for y1, t1, p1 in J for y2, t2, p2 in J)
    assert est == C and plug == C / 2
    return C, Z, EY - q, a0, a1
C, Z, dr, a0, a1 = check_cov([[(F(1, 2), F(1))], [(F(1, 8), F(1, 2)), (F(1), F(1, 2))]], 1)
print(f"   witness: C = {C}, Z = {Z}, nu = -C/Z = {-C / Z}, drift {dr}")
assert C == F(-49, 960) and Z == F(17, 32) and -C / Z == F(49, 510) and dr == F(1, 15)
import random
rng = random.Random(20261204); ncase = 0
for _ in range(200):
    M = rng.randint(2, 4); m = rng.randint(0, M)
    laws = []
    for i in range(M):
        v1, v2 = F(rng.randint(0, 8), 8), F(rng.randint(0, 8), 8); pr = F(rng.randint(1, 3), 4)
        laws.append([(v1, pr), (v2, 1 - pr)] if v1 != v2 else [(v1, F(1))])
    check_cov(laws, m); ncase += 1
print(f"   {ncase} random heterogeneous pools (M<=4, pure states included): identity, E[estimator] = C, E[plug-in] = C/2 exact")
# fixed initial prevalence: Cov(q_x, Z_x) = 0, so Theorem 2(b) gives J_agg = -E[D_x]
Q = F(1, 2); prompts = [(F(1, 5), F(3, 5)), (F(7, 10), F(9, 10)), (F(1, 2), F(1, 4))]          # (mu0, mu1), equal weights
TPR = sum(m1 for _, m1 in prompts) / len(prompts); FPR = sum(m0 for m0, _ in prompts) / len(prompts)
ED = sum(m0 - m1 for m0, m1 in prompts) / len(prompts)
assert TPR - FPR == -ED
print(f"   fixed prevalence q=1/2: J_agg = {TPR - FPR} = -E[D] = {-ED}")
print("Remark 2.2 checks verified")
