"""Check a combined Fourier subspace after the eight single-mode rounds."""
import csv
import numpy as np
from scipy.linalg import null_space
from iterate import HERE, GAMMA, SCALE, MODES, BETAS, CASES, Cylinder, initial, kick, envelope, save

def matrix(data,beta):
    # S = sum(a sin(jv)+b cos(jv)), C'=-S.
    r,v,br,bt,bz,P,vol=data
    u,ur,urr,d,dr,drr=envelope(r,beta)
    j=np.asarray(list(MODES))[:,None,None]
    s,c=np.sin(j*v),np.cos(j*v)
    S=np.concatenate([s,c])
    C=np.concatenate([c/j,-s/j])
    Sp=np.concatenate([c*j,-s*j])
    Spp=np.concatenate([-s*j*j,-c*j*j])
    b=2*bt/r-.5*bz
    ar=u*S
    da=br*ur*S+b*u*Sp
    dv=br*dr*C-b*d*S
    L1=beta*r*ar
    bt1=ar*bt/r+r*dv/2
    mag=.5*(br**2+bt**2+bz**2)
    first=br*da+bt*bt1
    wp=SCALE*np.sum(vol*(first+(mag+P)*L1),axis=(1,2))
    # Symmetric Hessian of the energy along the autonomous flow.
    def bilinear(A,B,k=1.):
        return (A*(k*vol)).reshape(len(S),-1)@B.reshape(len(S),-1).T
    Q=(bilinear(da,da)+bilinear(bt1,bt1)
       +bilinear(L1,first,2)+bilinear(L1,L1,mag+(GAMMA-1)*P)
       +bilinear(ar,ar,beta*(mag+P))+bilinear(ar,dv,bt))
    # r''=u*ur*S^2 + u*d*S'*C
    coeff=bt**2/r+beta*r*(mag+P)
    Q+=bilinear(S,S,coeff*u*ur)+bilinear(Sp,C,coeff*u*d)
    # br B.grad r''
    Q+=(bilinear(S,S,br**2*(ur**2+u*urr))+bilinear(Sp,C,br**2*(ur*d+u*dr))
        +bilinear(S,Sp,br*b*(2*u*ur-u*d))+bilinear(Spp,C,br*b*u*d))
    # v''=(u*dr-d*d)*S*C
    coeff=.5*r*bt
    Q+=(bilinear(S,C,coeff*br*(ur*dr+u*drr-2*d*dr))
       +bilinear(Sp,C,coeff*b*(u*dr-d**2))-bilinear(S,S,coeff*b*(u*dr-d**2)))
    Q=SCALE*(Q+Q.T)/2
    N=null_space(wp[None,:])
    lam,V=np.linalg.eigh(N.T@Q@N)
    vec=N@V[:,0]
    return wp,Q,lam[0],vec

def reconstruct(k,alpha,n):
    eq=Cylinder(k)
    data,J,x=initial(eq,alpha,n)
    with (HERE/'trajectory.csv').open() as file:
        for row in csv.DictReader(file):
            if float(row['k'])!=k:
                continue
            data,f,*_=kick(data,*(float(row[key]) for key in ['j','beta','delta','h']))
            J/=f
    return data,J,x

if __name__=='__main__':
    results=[]
    for k,alpha in CASES:
        for n in [96,128,192]:
            data,J,x=reconstruct(k,alpha,n)
            for beta in BETAS:
                wp,Q,lam,vec=matrix(data,beta)
                print(k,n,beta,wp@vec,lam,flush=True)
                results.append(dict(k=k,N=n,beta=beta,wp=wp@vec,wpp=lam,
                                    **{f'{p}{j}':a for (p,j),a in zip(
                                        ((p,j) for p in 'ab' for j in MODES),vec)}))
    save('mixed.csv',results)
