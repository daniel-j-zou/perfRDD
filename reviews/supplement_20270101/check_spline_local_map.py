import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss
gx,gw=leggauss(12)
def const(K,pat,best):
    m=K-3;w=np.resize(pat,m).astype(float);br=np.r_[0,np.cumsum(w)/w.sum()];br[-1]=1;t=np.r_[[0]*3,br,[1]*3];n=np.full((K,4),np.nan)
    for b in range(m):
        l,h=br[b],br[b+1];x=(l+h)/2+(h-l)/2*gx
        A=np.array([BSpline(t,np.eye(K)[k],3)(x) for k in range(b,b+4)]).T;W=np.sqrt(gw)
        n[b:b+4,:][range(4),range(4)]=abs(np.linalg.pinv(A*W[:,None])*W).sum(1)
    return (np.nanmin if best else np.nanmax)(n,axis=1).max()
for pat in ([1],[1,3],[1,1,3,3],[3,1,1]):
    print(pat,'worst choice',[round(const(K,pat,0),1) for K in (8,16,32,64,128)],'best choice',[round(const(K,pat,1),1) for K in (8,16,32,64,128)])
