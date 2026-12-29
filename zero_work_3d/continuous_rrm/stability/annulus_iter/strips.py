"""Test finite steps of the residual localized displacements identified by local.py."""
import numpy as np
from scipy.special import roots_legendre
from iterate import Cylinder, SCALE, GAMMA, p, save, kick

def narrow(r,beta,x0,width):
    t=(r*r-x0)/width
    d=.03
    A=1-t*t
    f=(1+t*t/d**2)**(-.25)
    ft=-.5*t/(d*d+t*t)
    ftt=.5*(t*t-d*d)/(d*d+t*t)**2+ft*ft
    u=A**4*f
    ut=f*(-8*t*A**3+ft*A**4)
    utt=f*(-8*A**3+48*t*t*A*A-16*t*A**3*ft+ftt*A**4)
    ur=ut*2*r/width
    urr=utt*(2*r/width)**2+ut*2/width
    g=1/r+beta*r
    return u,ur,urr,ur+g*u,urr+g*ur+(beta-1/r**2)*u,None

def finite(eq,m,n,beta,eta,x0,width,h,N,M):
    t,weights=roots_legendre(N)
    t=np.r_[-(1+t)/2,(1+t)/2][:,None]
    weights=np.tile(weights/2,2)[:,None]
    x=x0+width*t
    r=np.sqrt(x)
    bz=eq.b(x);bt=r*bz*eq.om(x)
    phase=(np.arange(M)+.5)*2*np.pi/M
    radial=lambda r,beta:narrow(r,beta,x0,width)
    u=radial(r,beta)[0]
    f=m*bt/r-n*bz/2
    # Exact prior slide along B: physical field invariant, density and p change.
    lam=-beta*r*u*f/(eta*eta+f*f)
    angle=phase
    for _ in range(4):
        angle=phase-h*lam*f*np.cos(angle)
    Jac=1-h*lam*f*np.sin(angle)
    assert np.max(abs(angle+h*lam*f*np.cos(angle)-phase)) < 1.e-13
    volume=weights*width/M
    # Integrate internal energy in the material phase of the parallel slide.
    logJ=np.log1p(-h*lam*f*np.sin(phase))
    pre=SCALE*np.sum(volume*p(x)*np.expm1((1-GAMMA)*logJ))/(GAMMA-1)
    data=(r,phase,0*r,bt,bz,p(x)/Jac**GAMMA,volume)
    data,invJ,dm,dt=kick(data,1,beta,0.,h,radial=radial,
                         limits=(x0-width,x0+width),helical=(m,n))
    J=Jac/invJ
    return pre+dm+dt,J.min(),J.max()

if __name__=='__main__':
    results=[]
    for shear,m,n,beta,eta in [(0.,2,1,-.12,1.),(.45,40,21,-.133,1.e-5)]:
        eq=Cylinder(shear)
        x0=.4+(m/n-2)/eq.k if shear else .18
        w=.009
        for N,M in [(192,32),(384,48),(768,64)]:
            for h in (1e-4,5e-5,2.5e-5,1e-5):
                a,jlo,jhi=finite(eq,m,n,beta,eta,x0,w,h,N,M)
                b,_,_=finite(eq,m,n,beta,eta,x0,w,-h,N,M)
                print(shear,N,M,h,a,b,(a+b)/h**2)
                results.append(dict(k=shear,m=m,n=n,x0=x0,width=w,beta=beta,
                                    eta=eta,N_half=N,M=M,h=h,dWp=a,dWm=b,
                                    Wpp_fd=(a+b)/h**2,J_min=jlo,J_max=jhi))
    save('strips.csv',results)
