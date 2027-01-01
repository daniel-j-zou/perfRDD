# (1) representer full/restricted by orthogonal parts vs (2) direct feasible outcome expansion, using estimated membership S-hat
import numpy as np
from scipy.stats import norm
from scipy.interpolate import BSpline
rng=np.random.default_rng(1)
gam=np.array([.8,.6]);phi0=0.;phs=.3;q=1.2815515655;J=(-1.6,1.6);b2=np.array([.5,-.3])
al=lambda e:.3+.8*e+.3*np.sin(e);dal=lambda e:.8+.3*np.cos(e)
b=lambda e:np.cos(e);db=lambda e:-np.sin(e)
# T~N(0,1), X~N(0,I2), eta~N(0,1)
def mu(e,d):
    s=phi0-e
    return (norm.pdf(s)/norm.sf(s) if d else -norm.pdf(s)/norm.cdf(s))[:,None]*gam
def pi(e,d): return norm.sf(phi0-e) if d else norm.cdf(phi0-e)
def varT(e,d):
    s=phi0-e
    l=norm.pdf(s)/norm.sf(s) if d else -norm.pdf(s)/norm.cdf(s)
    return 1+s*l-l**2
g=lambda e:norm.pdf(phs-e)
gr=np.linspace(-1.6,1.6,20001);w=norm.pdf(gr)*(gr[1]-gr[0]);I=(abs(gr)<=q)
ell2=((w*I*g(gr)*(phs-gr))[:,None]*gam).sum(0)
P=np.eye(2)-np.outer(gam,gam)
Gam=[(w*pi(gr,d)).sum()*P+(w*pi(gr,d)*varT(gr,d)).sum()*np.outer(gam,gam) for d in(0,1)]
mb=[((w*I*g(gr))[:,None]*mu(gr,d)).sum(0) for d in(0,1)]
a=[ell2-mb[0],ell2-mb[1]]
# general slope space: (k0,k1)=B c ; omega = B (B' diag(Gam) B)^-1 B'(-a0,a1)
def omega(B):
    M=np.block([[Gam[0],np.zeros((2,2))],[np.zeros((2,2)),Gam[1]]])
    o=B@np.linalg.solve(B.T@M@B,B.T@np.r_[-a[0],a[1]]);return o[:2],o[2:]
full=np.eye(4);res=np.array([[1,0,0],[0,1,0],[1,0,1],[0,1,0.]])
o=omega(full);print('full vs lemma',o[0]+np.linalg.solve(Gam[0],a[0]),o[1]-np.linalg.solve(Gam[1],a[1]))
o=omega(res);print('restricted system resid',Gam[0]@o[0]+Gam[1]@o[1]-(mb[0]-mb[1]),(Gam[1]@o[1]-ell2+mb[1])[0],'C diff',(o[1]-o[0])[1])
o=omega(full)
def r(D,e,X):
    S=(abs(e)<=1.6);out=np.zeros(len(e))
    for d in(0,1):
        m=S&(D==d);out[m]=(2*d-1)*(abs(e[m])<=q)*g(e[m])/pi(e[m],d)+(X[m]-mu(e[m],d))@o[d]
    return out
nk=8;kn=np.r_[[J[0]]*3,np.linspace(*J,nk+2),[J[1]]*3];K=nk+4
bs=BSpline(kn,np.eye(K),3,extrapolate=True)
Bg=bs(gr);la=((w*I*g(gr))[:,None]*Bg).sum(0)
L0=(w*I*g(gr)*al(gr)).sum()+ell2@b2
def draw(n):
    X=rng.normal(size=(n,2));e=rng.normal(size=n);D=(X@gam+e>phi0)*1;return X,e,D
X,e,D=draw(4000000);rr=r(D,e,X);Xt=np.c_[np.ones(len(e)),X]
A=((rr*(D*dal(e)+db(e)))[:,None]*Xt).mean(0);print('A_out',A,'e1 check',(w*I*g(gr)*dal(gr)).sum())
for n in(4000,64000):
    R=[]
    for _ in range(200):
        X,e,D=draw(n);Xt=np.c_[np.ones(n),X];RY=rng.normal(size=n)*(1+.5*D)
        Y=b(e)+D*al(e)+X@np.array([1,-1.])+D*(X@b2)+RY
        dl=rng.normal(size=3)*2/np.sqrt(n);eh=e-Xt@dl;s=abs(eh)<=1.6
        N=bs(eh[s]);Z=np.c_[N*D[s][:,None],N,X[s],X[s]*D[s][:,None]]
        th=np.linalg.solve(Z.T@Z,Z.T@Y[s]);est=la@th[:K]+ell2@th[-2:]-L0
        lin=(r(D,e,X)*RY).mean();R.append((est,est-lin,est-lin-A@dl))
    R=np.array(R)*np.sqrt(n);print(n,'sd sqrt n*(err, minus noise, minus noise & A delta):',R.std(0),'mean last',R[:,2].mean())
