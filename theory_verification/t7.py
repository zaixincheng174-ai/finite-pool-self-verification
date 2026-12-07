import numpy as np
from scipy.stats import binom
from core import *
bd=lambda mu0,mu1,M,m: exact_drift(np.array([1-mu0,mu0]),np.array([1-mu1,mu1]),M,m,1)
print("(ii) concentration: conc", bd(.7,.5,4,3), " disp", bd(.3,.5,4,3))
print("(i) duplicates: distinct", bd(.5,.5,4,2), " duplicated", bd(.5+.4/3,.5,4,2))
w1=np.array([.700,.750,.783,.800,.817,.567,.200]); w0=np.array([.067,.117,.183,.217,.350,.317,.417]); R=6; M=8
sig='LOO-WR'
mus={m:(panel_pmf(R,M,m,0,sig)@w0, panel_pmf(R,M,m,1,sig)@w1) for m in range(1,M)}
D={m:bd(*mus[m],M,m) for m in range(1,M)}
print("pilot-curve LOO-WR M=8 exact drift:", {m:round(D[m],4) for m in D})
print("(iii) pop1 all at 6/8:", D[6], "  pop2 2/3 at 7/8 + 1/3 at 4/8:", (2*D[7]+D[4])/3)
# exact Markov chain for binary weights
P=np.zeros((M+1,M+1)); P[0,0]=P[M,M]=1
for m in range(1,M):
    mu0,mu1=mus[m]
    pa=binom.pmf(np.arange(m+1),m,mu0); pc=binom.pmf(np.arange(M-m+1),M-m,mu1)
    for a,pa_ in enumerate(pa):
        for c,pc_ in enumerate(pc):
            if a+c==0: P[m,m]+=pa_*pc_
            else: P[m]+=pa_*pc_*binom.pmf(np.arange(M+1),M,a/(a+c))
assert np.allclose(P.sum(1),1)
# check E[m'/M]-m/M equals drift
print("chain mean check:", max(abs((P[m]@np.arange(M+1))/M-m/M-D[m]) for m in range(1,M)))
# fixation probs
A=np.eye(M-1)-P[1:M,1:M]; phi=np.linalg.solve(A,P[1:M,M])
print("fixation-at-all-wrong phi(m):", {m:round(phi[m-1],4) for m in range(1,M)}, " vs q:", {m:round(m/M,3) for m in range(1,M)})
e=np.zeros(M+1); e[7]=1
for T in [1,4]:
    dist=e@np.linalg.matrix_power(P,T); print(f"T={T}: E[q_T]-q_0 from m0=7: {dist@np.arange(M+1)/M-7/M:+.4f}; P(all-wrong)={dist[M]:.4f}")
e=np.zeros(M+1); e[4]=1
for T in [1,4]:
    dist=e@np.linalg.matrix_power(P,T); print(f"T={T}: E[q_T]-q_0 from m0=4: {dist@np.arange(M+1)/M-4/M:+.4f}; P(all-wrong)={dist[M]:.4f}")
