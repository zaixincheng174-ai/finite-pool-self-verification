import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from core import *
def lapg(v0,p0,v1,p1,M,m):
    v0,p0,v1,p1 = map(lambda a: np.asarray(a,float),(v0,p0,v1,p1))
    a0,a1=v0.min(),v1.min()
    def f(t):
        e0=p0*np.exp(-t*(v0-a0)); e1=p1*np.exp(-t*(v1-a1))
        k0=(e0*v0).sum()/e0.sum(); k1=(e1*v1).sum()/e1.sum()
        logw = m*(np.log(e0.sum())-t*a0)+(M-m)*(np.log(e1.sum())-t*a1)
        return np.exp(min(logw,0.0))*(k0-k1)   # phi_y<=1, so logw<=0 exactly; clamp round-off
    val,_=quad(f,0,np.inf,limit=2000,epsabs=1e-15,epsrel=1e-12)
    return m*(M-m)/M*val
w1=np.array([.700,.750,.783,.800,.817,.567,.200]); w0=np.array([.067,.117,.183,.217,.350,.317,.417]); R=6
uv1,up1=np.array([.3,.9]),np.array([.25,.75]); uv0,up0=np.array([.1,.7]),np.array([.6,.4])
u1,u0=uv1@up1,uv0@up0; Ju=u1-u0
qs=np.linspace(0,1,2001); G=np.array([bern(w0,q)-bern(w1,q) for q in qs]); Gp=G.max()
print(f"u1={u1:.3f} u0={u0:.3f} Ju={Ju:.3f} G+={Gp:.4f} at q={qs[G.argmax()]:.3f}  alpha*_MF={Gp/(Gp+Ju):.4f}")
def mixlaw(mu,uv,up,a):
    vals=np.concatenate([(1-a)*0+a*uv,(1-a)*1+a*uv]); pr=np.concatenate([(1-mu)*up,mu*up]); return vals,pr
def drift_alpha(M,m,a,sig):
    mu0=panel_pmf(R,M,m,0,sig)@w0; mu1=panel_pmf(R,M,m,1,sig)@w1
    v0,p0=mixlaw(mu0,uv0,up0,a); v1,p1=mixlaw(mu1,uv1,up1,a)
    return lapg(v0,p0,v1,p1,M,m), mu0, mu1
for sig in ['LOO-WR','SI-WR']:
  for M in [8,16,32,64]:
    def worst(a): return max(drift_alpha(M,m,a,sig)[0] for m in range(1,M))
    grid=np.linspace(0.,0.7,36); vals=[worst(a) for a in grid]
    mono = all(np.diff(np.sign(np.round(vals,13)))<=0)
    aM=0.0 if worst(0.0)<0 else brentq(worst,0.0,0.7,xtol=1e-7)
    argm=max(range(1,M),key=lambda m:drift_alpha(M,m,max(aM-1e-3,0.0),sig)[0])
    # boundary prediction
    _,mu0,mu1=drift_alpha(M,M-1,0,sig); GM=mu0-mu1
    sp0,sp1=mu0*(1-mu0),mu1*(1-mu1); su0=(uv0**2)@up0-u0**2; su1=(uv1**2)@up1-u1**2
    def eq(a):
        w=(1-a)*mu0+a*u0
        return (1-a)*GM-a*Ju+((1-a)**2*(sp1-sp0)+a**2*(su1-su0))/((M-1)*w)
    apred=0.0 if eq(0)<0 else brentq(eq,0,1); a0=max(GM,0)/(max(GM,0)+Ju)
    print(f"{sig} M={M:3d}: exact alpha*_M={aM:.4f} (worst m={argm}/{M}), sign-monotone in alpha on grid={mono}; leading G_M-only={a0:.4f}; +normalization={apred:.4f}")

# Linearized first-order formula (Theorem 3(b)(3)) at the worst state m=M-1
print("Linearized (b3):")
for sig in ['LOO-WR','SI-WR']:
  for M in [8,16,32,64]:
    _,mu0,mu1=drift_alpha(M,M-1,0,sig); GM=mu0-mu1
    if GM<=0: print(f"  {sig} M={M}: G_M<=0 -> 0"); continue
    a0=GM/(GM+Ju); wm=(1-a0)*mu0+a0*u0
    sp0,sp1=mu0*(1-mu0),mu1*(1-mu1); v0=(uv0**2)@up0-u0**2; v1=(uv1**2)@up1-u1**2
    a1=a0+((1-a0)**2*(sp1-sp0)+a0**2*(v1-v0))/(M*(GM+Ju)*wm)
    print(f"  {sig} M={M}: alpha_(M-1) first-order = {a1:.4f}")
