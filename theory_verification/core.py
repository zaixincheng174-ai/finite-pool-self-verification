import numpy as np
from math import comb
from scipy.stats import binom, hypergeom

def panel_pmf(R, M, m, y, sigma):
    """pmf of k (#wrong peers) for target of class y (0=wrong,1=correct); real-valued m allowed for WR."""
    loo = sigma.startswith('LOO'); wr = sigma.endswith('-WR')
    if loo:
        N = M-1; K = m-1 if y==0 else m
    else:
        N = M; K = m
    if wr:
        p = K/N
        return np.array([comb(R,k)*p**k*(1-p)**(R-k) for k in range(R+1)])
    assert R <= N
    return np.array([hypergeom.pmf(k, N, K, R) for k in range(R+1)])

def slot_law(cell_laws, pk):
    """cell_laws[k] = prob vector over lattice values; returns mixture."""
    return sum(pk[k]*cell_laws[k] for k in range(len(pk)))

def conv_power(law, n):
    out = np.array([1.0])
    base = law.copy()
    while n:
        if n & 1: out = np.convolve(out, base)
        base = np.convolve(base, base); n >>= 1
    return out

def exact_drift(law0, law1, M, m, L):
    """law_y over lattice {0,1/L,...,1}; exact E[1{S>0}A_w/S + 1{S=0} q] - q."""
    q = m/M
    Aw = conv_power(law0, m); Ac = conv_power(law1, M-m)
    a = np.arange(len(Aw))[:,None]; c = np.arange(len(Ac))[None,:]
    S = a + c
    with np.errstate(invalid='ignore', divide='ignore'):
        g = np.where(S>0, a/np.where(S>0,S,1), q)
    return float((Aw[:,None]*Ac[None,:]*g).sum()) - q

def moments(law, L):
    v = np.arange(len(law))/L
    mu = (law*v).sum(); m2 = (law*v*v).sum()
    return mu, m2-mu*mu

def bern(f, q, d=0):
    f = np.array(f, float); R = len(f)-1
    for _ in range(d): f = np.diff(f)
    n = R-d; c = np.prod(range(R-d+1, R+1)) if d else 1
    return c*sum(comb(n,k)*q**k*(1-q)**(n-k)*f[k] for k in range(n+1))
