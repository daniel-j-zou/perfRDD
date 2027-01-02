import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss
rng=np.random.default_rng(1); gx,gw=leggauss(8)
f=[lambda x:np.sin(3*x)+np.abs(x-.37)**3, lambda x:3*np.cos(3*x)+3*(x-.37)*np.abs(x-.37), lambda x:-9*np.sin(3*x)+6*np.abs(x-.37)]
# f''' is bounded (constant jump-free here)
jmp=lambda x:np.exp(x)*((x>.231)&(x<.7123))
rows=[]
for K in (16,32,64,128):
    m=K-3; w=np.ones(m); w[1::3]=2; w[0]=w[-1]=1; w[1]=w[-2]=1; br=np.r_[0,np.cumsum(w)/w.sum()]; br[-1]=1
    t=np.r_[[0]*3,br,[1]*3]
    cuts=np.unique(np.r_[br,.231,.7123]); h=np.diff(cuts)
    x=(cuts[:-1,None]+h[:,None]*(gx+1)/2).ravel(); W=(h[:,None]*gw/2).ravel()
    B=[np.array([BSpline(t,np.eye(K)[i],3,extrapolate=True).derivative(j)(x) if j else BSpline(t,np.eye(K)[i],3)(x) for i in range(K)]).T for j in range(3)]
    nrm=np.sqrt(W@B[0]**2); N=[b/nrm for b in B]
    G=(N[0]*W[:,None]).T@N[0]; ev=np.linalg.eigvalsh(G)
    env=[np.sqrt((n**2).sum(1)).max() for n in N]
    c=np.linalg.solve(G,(N[0]*W[:,None]).T@f[0](x)); sm=[abs(f[j](x)-N[j]@c).max() for j in range(3)]
    cj=np.linalg.solve(G,(N[0]*W[:,None]).T@jmp(x)); e=jmp(x)-N[0]@cj
    P=N[0]@np.linalg.solve(G,(N[0]*W[:,None]).T); lam=abs(P).sum(1).max()
    # continuation by 1/K outside
    xo=np.r_[-np.linspace(0,1/K,20),1+np.linspace(0,1/K,20)]
    No=[np.array([(BSpline(t,np.eye(K)[i],3,extrapolate=True).derivative(j) if j else BSpline(t,np.eye(K)[i],3,extrapolate=True))(xo) for i in range(K)]).T/nrm for j in range(3)]
    eo=[np.sqrt((n**2).sum(1)).max() for n in No]; so=[abs(f[j](xo)-No[j]@c).max() for j in range(3)]
    rows.append([ev[0],ev[-1]]+[env[j]/K**(.5+j) for j in range(3)]+[sm[j]*K**(3-j) for j in range(3)]+[(W@abs(e))*K,np.sqrt(W@e**2)*K**.5,lam]+[eo[j]/K**(.5+j) for j in range(3)]+[so[j]*K**(3-j) for j in range(3)])
print("each column should stay bounded in K (eig min away from 0)")
print("  K eigmin eigmax | env0 env1 env2 | sm0 sm1 sm2 (xK^3-j) | L1xK L2xK^.5 | Lebesgue | outside env | outside sm")
for K,r in zip((16,32,64,128),rows): print(K,' '.join('%.3g'%v for v in r))
