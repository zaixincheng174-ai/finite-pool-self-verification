import numpy as np
rng=np.random.default_rng(1)
R=3; w=0.5
a={0:0.2,1:0.1}; b={(0,0):0.3,(1,0):-0.3,(0,1):0.0,(1,1):0.1}
def sim(M,m,N,chunk=20000):
    C=np.array([0]*m+[1]*(M-m))
    gs=[];Aws=[];Acs=[]
    for _ in range(N//chunk):
        th=rng.choice([-1.,1.],size=(chunk,M))
        # LOO-WR panels: draw from M-1 others
        r=rng.integers(0,M-1,size=(chunk,M,R)); idx=np.arange(M)[None,:,None]
        pan=r+(r>=idx)
        pc=C[pan]; pth=np.take_along_axis(th[:,None,:].repeat(M,1),pan,axis=2)
        Ci=C[None,:].repeat(chunk,0)
        bb=np.where(Ci[...,None]==0, np.where(pc==0,b[(0,0)],b[(0,1)]), np.where(pc==0,b[(1,0)],b[(1,1)]))
        mean=w+np.where(Ci==0,a[0],a[1])*th+(bb*pth).sum(-1)/R
        W=(rng.random((chunk,M))<mean).astype(float)
        Aw=W[:,:m].sum(1); Ac=W[:,m:].sum(1); S=Aw+Ac
        g=np.where(S>0,Aw/np.where(S>0,S,1),m/M)
        gs.append(g);Aws.append(Aw);Acs.append(Ac)
    g=np.concatenate(gs);Aw=np.concatenate(Aws);Ac=np.concatenate(Acs)
    return g.mean()-m/M, g.std()/np.sqrt(len(g)), Aw.var(), Ac.var(), np.cov(Aw,Ac)[0,1]
for M in [32,64]:
    m=M//2;q=m/M
    gww=q*q*(2*b[(0,0)]*a[0]+q*b[(0,0)]**2+(1-q)*b[(0,1)]**2)
    gcc=(1-q)**2*(2*b[(1,1)]*a[1]+q*b[(1,0)]**2+(1-q)*b[(1,1)]**2)
    gwc=q*(1-q)*(b[(0,1)]*a[1]+b[(1,0)]*a[0]+q*b[(0,0)]*b[(1,0)]+(1-q)*b[(0,1)]*b[(1,1)])
    s2=w*(1-w)
    d,se,vAw,vAc,cwc=sim(M,m,400000)
    pred=(q*gcc-(1-q)*gww+(2*q-1)*gwc)/w**2
    print(f"M={M}: Var(Aw)/M={vAw/M:.4f} pred {q*s2+gww:.4f} | Var(Ac)/M={vAc/M:.4f} pred {(1-q)*s2+gcc:.4f} | Cov/M={cwc/M:+.4f} pred {gwc:+.4f}")
    print(f"       M*Δ_M={M*d:+.4f} ± {2*M*se:.4f} (2se)   predicted M*Δ (first order)={pred:+.4f}")
