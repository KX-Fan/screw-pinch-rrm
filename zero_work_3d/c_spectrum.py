"""Second variations for ideal maps with independent (m,n) phase.
Project physical-radius moments on polynomials, exact through degree N-1.
The initial helical phase is integrated at the original B-spline quadrature.
"""
from c_chart import *
from scipy.special import roots_legendre
from scipy.linalg import eigh
from numpy.polynomial.legendre import legvander
def moments(c,N,P,nr=64):
    coef=np.zeros((7,nr))
    for d in c.batches(N,P,False,True):
        w=d['w']*d['S']
        br,bt,bz,p,rho=d['V']
        y=2*d['X']-1
        ws=(np.array([br**2,bt**2,bz**2,bt*bz/d['R'],p,rho,np.ones_like(p)])*w).reshape(7,-1)
        prev=1.;cur=y;coef[:,0]+=ws.sum(1);coef[:,1]+=ws@y.ravel()
        for i in range(2,nr):
            prev,cur=cur,((2*i-1)*y*cur-(i-1)*prev)/i
            coef[:,i]+=ws@cur.ravel()
    x,w=roots_legendre(nr)
    a=coef@((2*np.arange(nr)+1)*legvander(x,nr-1)).T*(w/2)
    R=np.sqrt((1+x)/2);a[3]*=R
    assert np.max(abs(a[-1]-w/2))<1e-9
    return R,a
def basis(R,m,n,K):
    # gradients in the unperturbed orthonormal polar frame
    y=R[:,None]**2
    def pol(j):
        x=2*y-1
        mat=legvander(x[:,0],K-1)
        h=y**(j/2)*(1-y)**3
        dy=np.column_stack([np.polynomial.legendre.Legendre.basis(k).deriv()(x[:,0])*2 for k in range(K)])
        return h*mat,2*R[:,None]*h*((j/(2*y)-3/(1-y))*mat+dy)
    a,ad=pol(m-1);b,bd=pol(m+1);c,cd=pol(m);z=0*a
    f=np.c_[a,b,z];fr=np.c_[ad,bd,z];t=np.c_[-a,b,z];tr=np.c_[-ad,bd,z]
    h=np.c_[z,z,c];hr=np.c_[z,z,cd]
    k=n/2;rr=R[:,None]
    # Cos and sin coefficient matrices of G.
    C=np.array([[fr,0*f,0*f],[0*f,(m*t+f)/rr,-k*t],[0*f,m*h/rr,-k*h]])
    S=np.array([[0*f,(-m*f-t)/rr,k*f],[tr,0*f,0*f],[hr,0*f,0*f]])
    return C,S,np.stack([f,t,h])
def hessian(R,mom,m,n,K):
    rr,tt,zz,tz,p,rho,w=mom
    C,S,V=basis(R,m,n,K)
    H=np.zeros((3*K,3*K));G=H.copy()
    def gram(a,b,c):return a.T@(b[:,None]*c)
    tot=rr+tt+zz+2*p
    for a in [C,S]:
        tr=a.trace(axis1=0,axis2=1)
        H+=gram(tr,g*p-.5*tot,tr)
        for i in range(3):
            M=a[i].copy();M[i]-=tr
            H+=sum(gram(q,b,q) for b,q in zip((rr,tt,zz),M))+2*gram(M[1],tz,M[2])
            for j in range(3):H+=.5*gram(a[i,j],tot,a[j,i])
    for v in V:G+=gram(v,rho,v)
    # factors 1/2 from phase averaging cancel
    val,vec=eigh((H+H.T)/2,G)
    return val,vec,C,S,V
def scan(c,N,P,nr,K):
    R,mom=moments(c,N,P,nr)
    ans=[]
    for m in range(1,11):
        for n in range(-1,m//2+3):
            if m==2*n:continue
            val,vec,C,S,V=hessian(R,mom,m,n,K)
            ans.append([m,n,val[0],int((val<0).sum())])
    ans.sort(key=lambda r:r[2])
    print(N,P,K,ans[:6],flush=True)
    return dict(N=N,P=P,nr=nr,K=K,values=ans)
if __name__=='__main__':
    c=Chart(json.loads((OUT/'extended_72.json').read_text()))
    data=[scan(c,*s) for s in [(18,400,48,5),(20,480,60,7),(22,512,72,9),(24,640,80,10)]]
    (OUT/'spectrum.json').write_text(json.dumps(data,indent=2))
