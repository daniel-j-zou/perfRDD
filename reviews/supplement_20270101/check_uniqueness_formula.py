import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
def setup(f,al,lam,lo,hi,g=norm.pdf,m=40001):
    e=np.linspace(lo,hi,m);de=e[1]-e[0]
    tr=np.ones(m);tr[0]=tr[-1]=.5;tr*=de
    def W(p):
        w=g(p-e)*f(e);w=w/(w*tr).sum()
        c=np.concatenate([[0],np.cumsum((w[1:]+w[:-1])/2*de)]);return w,c
    def tau(p):
        w,_=W(p);return (w*(al(e)+lam(p-e))*tr).sum()
    def kap(p,h=1e-4):
        w,_=W(p);return -(W(p+h)[1]-W(p-h)[1])/(2*h)/w
    return e,tr,W,tau,kap
def chk(name,f,al,dal,lam,dlam,lo,hi,ph):
    e,tr,W,tau,kap=setup(f,al,lam,lo,hi)
    for p in ph:
        w,_=W(p);k=kap(p);h=1e-4
        fd=(tau(p+h)-tau(p-h))/(2*h)
        fm=(w*(k*dal(e)+(1-k)*dlam(p-e))*tr).sum()
        print(name,p,'fd %.5f split %.5f kappa[min,max] %.4f %.4f ends %.1e %.1e Ekappa %.4f'%(fd,fm,k.min(),k.max(),k[0],k[-1],(w*k*tr).sum()))
q=1.2815515655
chk('aligned',norm.pdf,np.exp,np.exp,lambda t:t**3/9+t,lambda t:t**2/3+1,-q,q,[-2,0,.5,2])
ff=lambda e:.5*norm.pdf(e,-1.1,.15)+.5*norm.pdf(e,1.1,.15)
chk('bimodal',ff,lambda e:0*e,lambda e:0*e,lambda t:t,lambda t:0*t+1,-q,q,[0,.5,2])
e,tr,W,tau,k=setup(norm.pdf,lambda e:.35+.9*e-.25,lambda t:-.3*t,-q,q)
print('opposing zeros',[round(brentq(tau,a,b),3) for a,b in((-4,-1.8),(-1.5,0),(2,6))])
