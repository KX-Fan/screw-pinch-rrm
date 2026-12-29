"""Verify a negative local direction on an unmodified cylindrical strip.
Cross-check with the static ideal-MHD energy principle, no surface terms.
"""
import numpy as np
from scipy.special import roots_legendre
from iterate import LO, HI, Cylinder, SCALE, GAMMA, p, save
from annulus import dp

def check(eq,x0,width,m,n,beta,N,eta):
    # Split on the exact rational surface to resolve the regularization layer.
    t,weights=roots_legendre(N)
    t=np.r_[-(1+t)/2,(1+t)/2]
    weights=np.tile(weights/2,2)
    x=x0+width*t
    r=np.sqrt(x)
    assert x.max()<LO or x.min()>HI
    bz=eq.b(x);bt=r*bz*eq.om(x)
    mag=(bz**2+bt**2)/2;P=p(x)
    u=(1-t*t)**4
    ur=-16*r*t*(1-t*t)**3/width
    delta=.03
    f0=(1+t*t/delta**2)**(-.25)
    ur=f0*(ur - r*t*u/(width*(t*t+delta**2)))
    u=u*f0
    d=ur+u*(1/r+beta*r)
    k=-n/2
    f=m*bt/r+k*bz
    a2=u*ur+u*u*(1/r+beta*r)/2
    bt1=u*bt/r-r*f*d/m
    bt2=a2*bt/r-u*f*d/m
    q=((u*f)**2/2+bt1**2/2+bt*bt2+bt*bt1*beta*r*u
       +(mag+P)*beta*(u*u/2+r*a2)
       +(mag-P+GAMMA*P*(eta**2/(eta**2+f*f))**2)*(beta*r*u)**2/2)
    # Second, independent form. The parallel part leaves curl(xi x B) unchanged.
    lam=-beta*r*u*f/(f*f+eta**2)
    T=r*d/m+lam*bt
    Z=lam*bz
    H=ur+u/r-m*T/r-k*Z
    C=T*bz-Z*bt
    bzr=2*r*eq.b(x,1)
    btr=bt*(1/r+bzr/bz-2*r*eq.k/eq.q(x))
    Jt=-bzr
    Jz=btr+bt/r
    Qr=f*u
    Qt=-k*C-ur*bt-u*btr
    Qz=m*C/r-ur*bz-u*(bzr+bz/r)
    direct=(Qr**2+Qt**2+Qz**2+GAMMA*P*H**2+2*r*dp(x)*u*H
            -u*(Jt*Qz-Jz*Qt)-(T*Jz-Z*Jt)*Qr)/2
    return SCALE*width*(weights@q),SCALE*width*(weights@direct)

if __name__=='__main__':
    results=[]
    for shear,m,n,beta,eta in [(0.,2,1,-.12,1.),(.45,40,21,-.133,1.e-5)]:
        eq=Cylinder(shear)
        x0=.4+(m/n-2)/eq.k if shear else .18
        w=.009
        for N in [96,192,384,768]:
            a,b=check(eq,x0,w,m,n,beta,N,eta)
            print(shear,m,n,x0,N,a,b)
            results.append(dict(k=shear,m=m,n=n,x0=x0,width=w,beta=beta,
                                eta=eta,N_half=N,Wpp_flow_J=a,Wpp_direct_J=b))
        assert a<0 and abs(a-b)<1e-6
    save('local.csv',results)
