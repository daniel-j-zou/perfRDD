"""Literal implementation of the drafted algorithm box, against the study code."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import minimize_scalar
import experiments.scripts.ds_four_role_coverage as C
from experiments.scripts.ds_local_efficiency_sim import generate
d=C.COVERAGE_DESIGNS['displayed']; truth=C.make_truth(d,C.population_summary(d))
def knots(a,b,m): return np.r_[[a]*4,np.linspace(a,b,m-2)[1:-1],[b]*4]
def B(x,t):
    m=len(t)-4; return BSpline(t,np.eye(m),3,extrapolate=False)(x)
def run(s,I):
    n=len(s.Q); Xt=np.c_[np.ones(n),s.X]; ph=[];grid=np.linspace(*d.policy,61)
    for k in range(4):
        g,b,T,U=[I[(k+j)%4] for j in range(4)]
        gam=np.linalg.lstsq(Xt[g],s.Q[g],rcond=None)[0]; That=Xt@gam; eta=s.Q-That
        f=b[(eta[b]>=d.J[0])&(eta[b]<=d.J[1])]; D=s.D[f][:,None]
        nm=min(D.sum(),(1-D).sum()); K=max(3,int(round(nm**(11/60))))+4
        tk=knots(*d.J,K); N=B(eta[f],tk)
        th=np.linalg.lstsq(np.c_[D*N,N,s.X[f],D*s.X[f]],s.Y[f],rcond=None)[0]
        al=lambda e:B(np.clip(e,*d.J),tk)@th[:K]; b2=th[-s.X.shape[1]:]
        L=max(8,int(round(2*len(T)**(11/60)))); tl=knots(*d.T_support,L)
        x,w=np.polynomial.legendre.leggauss(6); br=np.unique(tl)
        xs=np.concatenate([(p+q)/2+(q-p)/2*x for p,q in zip(br,br[1:])]); ws=np.concatenate([(q-p)/2*w for p,q in zip(br,br[1:])])
        Nx=B(xs,tl); G=Nx.T@(ws[:,None]*Nx)
        Om=np.linalg.solve(G,np.nan_to_num(B(That[T],tl)).T@Xt[T]/len(T))
        A=BSpline(tl,Om,3).antiderivative(); hi=d.T_support[1]
        tail=lambda v:A(hi)-A(np.clip(v,*d.T_support))
        l,u=d.phi0-np.quantile(That[T],1-d.eps),d.phi0-np.quantile(That[T],d.eps)
        e=eta[U]; e=e[(e>=l)&(e<=u)]; a=al(e)-d.cost
        def val(p):
            h=tail(p-e); return (a@h[:,0]+(h[:,1:]@b2).sum())/len(U)
        v=[val(p) for p in grid]; i=int(np.argmax(v))
        ph.append(minimize_scalar(lambda p:-val(p),bounds=(grid[max(i-1,0)],grid[min(i+1,60)]),method='bounded',options={'xatol':1e-9}).x)
    return np.mean(ph),ph[0]
for n in (4000,16000,64000):
  for seed in (1,2):
    s=generate(d,n,seed); I=np.array_split(np.random.default_rng(seed).permutation(n),4)
    a=run(s,I); o=C.estimate(s,d,truth,None,False,blocks=I)
    print(n,seed,'box',a,'code',o['avg'],o['fixed'],'diff',a[0]-o['avg'])
