import numpy as np
from core import *
# Theorem 2 finite example: two equal-weight prompts, constant (peer-independent) binary rates, M=10
def bin_drift(mu0,mu1,M,m): return exact_drift(np.array([1-mu0,mu0]),np.array([1-mu1,mu1]),M,m,1)
for M in [10,20,40,10**9]:
    if M<10**6:
        dA=bin_drift(.2,.1,M,int(.9*M)); dB=bin_drift(.85,.9,M,int(.1*M))
    else:
        dA=.9*.1*.1/.19; dB=.1*.9*(-.05)/.895
    print(f"M={M}: drift A={dA:+.5f}, B={dB:+.5f}, mean={(dA+dB)/2:+.5f}")
# identity check
q=np.array([.9,.1]); mu0=np.array([.2,.85]); mu1=np.array([.1,.9]); pi=np.array([.5,.5])
Q=pi@q; Z=q*mu0+(1-q)*mu1; D=mu0-mu1
TPR=pi@((1-q)*mu1)/(1-Q); FPR=pi@(q*mu0)/Q; J=TPR-FPR
cov=pi@(q*Z)-Q*(pi@Z)
print("J_agg",J," lhs",-Q*(1-Q)*J," rhs",pi@(q*(1-q)*D)+cov)
lhs=pi@(q*(1-q)*D/Z); Einv=pi@(1/Z); c2=pi@(q*(1-q)*D/Z)-(pi@(q*(1-q)*D))*Einv
print("single identity:",lhs, -Einv*(Q*(1-Q)*J+cov)+c2)
print("Cov(q,Z)=",cov," E[q(1-q)D]=",pi@(q*(1-q)*D)," Cov(q(1-q)D,1/Z)=",c2)
