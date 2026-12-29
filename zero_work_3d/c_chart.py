"""Helical Cauchy map in x=r0², u=m(Theta-Z/4). Optimise the mass angle,
independently of the transverse geometry and the regular axial slip."""
from pathlib import Path
import numpy as np, json,sys
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/C'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT.parent/'constant_pitch'))
from m3_ideal import read, Shape,hq,p0,om,b2,g,E0,W0
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import minimize

def states(x,X,S,U,bb,h,j,m,delta,mode='minimum',constants=None):
    mean=lambda a:a.mean(axis=-1,keepdims=True)
    l=.25;D=1+l*l*X
    C=(1+l*h*mean(X/D))/mean(S/D) if constants is None else constants[0]
    z0=(C-l*h*X/S)/D
    beta=delta**2/(delta**2+h*h)
    # tau_u and the difference T-M are fixed. Solve for the mass angle.
    inv=1/j
    e=beta*(inv-z0)
    pbar=p0(x)*inv**g
    eta=-e/(1+g*pbar*j*j/(bb*D))
    lam=0*x if constants is None else constants[1]
    if mode=='legacy':
        eta=-e*(1-beta*g*pbar*j*j/(bb+g*pbar*j*j))
    else:
        for _ in range(5):
            V=e+eta
            if mode=='repair':
                f=bb*(C+.5*D*V)*V+pbar*np.expm1(g*np.log1p(j*eta))
                fp=bb*(C+D*V)+g*pbar*j*(1+j*eta)**(g-1)
            else:
                f=bb*D*V+g/(g-1)*pbar*j*np.expm1((g-1)*np.log1p(j*eta))
                fp=bb*D+g*pbar*j**2*(1+j*eta)**(g-2)
            if constants is None:lam=mean(S*(f/fp-eta))/mean(S/fp)
            eta+=(lam-f)/fp
    t=z0+e+eta;rho=inv+eta;R=np.sqrt(X);b=np.sqrt(bb)
    vals=(b*m*h*U/(2*R*S),b*R*(h/S+l*t),b*t,p0(x)*rho**g,rho)
    return vals,(C,lam),S*t,S*rho

class Chart:
    def __init__(self,a,mode='minimum'):
        self.a=a;self.mode=mode
        self.m=a['m'];self.delta=a['delta'];self.l=.25
        self.kn=np.array(a['kn'])
        B=hq.basis(self.kn,a['k'])
        self.f=BSpline(B.t,B.c@np.array(a['coefficients']),B.k)
        self.k=np.arange(a['L']+1)
    def chart(self,x,u,deriv=False):
        x=np.asarray(x).reshape(-1,1);u=np.asarray(u).reshape(1,-1)
        t=np.clip(x[:,0],self.kn[0],self.kn[-1])
        m=self.m; h=om(x)-self.l; bb=b2(x)
        F,A=self.f(t),self.f(t,1); j=1+A[:,0:1]
        C=np.cos(self.k[:,None]*u);D=-self.k[:,None]*np.sin(self.k[:,None]*u)
        X=x+F@C;S=1+A@C;U=F@D
        assert X.min()>0 and S.min()>0
        def ev(*arg,constants=None):return states(*arg,m,self.delta,self.mode,constants)
        V,cc,T,M=ev(x,X,S,U,bb,h,j)
        assert T.min()>0 and M.min()>0
        ret=dict(x=x,S=S,X=X,U=U,R=np.sqrt(X),T=T,M=M,V=V,j=j,h=h,b=np.sqrt(bb))
        if deriv:
            H=self.f(t,2)
            ox=-15*np.maximum(np.sqrt(x)-.25,0.)**2/(np.sqrt(x)*(2+20*np.maximum(np.sqrt(x)-.25,0.)**3)**2)
            bx=(-bb*om(x)**2+.8*(1-x)**7-bb*(om(x)**2+2*x*om(x)*ox))/(1+x*om(x)**2)
            e=1.e-24j
            Dx=ev(x+e,X+e*S,S+e*(H@C),U+e*(A@D),bb+e*bx,h+e*ox,j+e*H[:,:1])[0]
            Du=ev(x,X+e*U,S+e*(A@D),U-e*((F*self.k**2)@C),bb,h,j,constants=cc)[0]
            dr=np.array([2*np.sqrt(X)/S*d.imag/e.imag for d in Dx])
            du=np.array([(v-d*U/S).imag/e.imag for d,v in zip(Dx,Du)])
            ret.update(dr=dr,du=du)
        return ret
    def batches(self,N,P,deriv=True,full=False):
        q=Shape(self.kn,self.m,self.m//2,self.a['L'],N,P,self.delta,self.a['k'])
        x=q.r.ravel();w=q.w.ravel()
        if full:
            x1,w1=hq.rule(np.array([0.,self.kn[0]]),N)
            x2,w2=hq.rule(np.linspace(self.kn[-1],1.,6),N)
            x=np.r_[x1,x,x2];w=np.r_[w1,w,w2]
        for k in range(0,len(x),48):
            u=np.pi*(np.arange(P)+.5)/P
            d=self.chart(x[k:k+48],u,deriv)
            d.update(w=w[k:k+48,None]/P,u=u[None,:])
            yield d

def audit(c,N,P):
    put=np.zeros(7);peak=div=flux=entropy=mass=diffp=0;minJ=minS=minT=1; maxJ=1
    for d in c.batches(N,P,True,True):
        x,S,U,R,w,h,b,T,M=[d[k] for k in ('x','S','U','R','w','h','b','T','M')]
        br,bt,bz,p,rho=d['V'];m=c.m; L=c.l
        dr=d['dr'];dt=m/R*d['du'];dz=-m*L*d['du']
        cr,ct,cz=dt[2]-dz[1],dz[0]-dr[2],dr[1]+bt/R-dt[0]
        f=np.array([ct*bz-cz*bt-dr[3],cz*br-cr*bz-dt[3],cr*bt-ct*br-dz[3]])
        ff=np.sum(f**2,axis=0)
        grad=dr[3]**2+dt[3]**2+dz[3]**2
        peak=max(peak,np.sqrt(ff.max()))
        div=max(div,np.max(abs(dr[0]+br/R+dt[1]+dz[2])))
        flux=max(flux,abs((S*bz).mean(1,keepdims=True)-b).max(),abs((S*bt/R).mean(1,keepdims=True)-b*om(x)).max(),
                 abs(2*R*br-U*m*(bt/R-L*bz)).max(),abs(S*m*(bt/R-L*bz)-b*m*h).max())
        mass=max(mass,np.max(abs(M.mean(1)-1)))
        entropy=max(entropy,abs(p/rho**g-p0(x)).max())
        diffp=max(diffp,np.ptp(p,axis=1).max())
        minJ=min(minJ,(1/rho).min());maxJ=max(maxJ,(1/rho).max());minS=min(minS,S.min());minT=min(minT,T.min())
        put+=np.array([(w*z).sum() for z in [S*br**2/2,(S*bt**2-x*(b*om(x))**2)/2,(S*bz**2-b*b)/2,(S*p-p0(x))/(g-1),S*ff,S*grad,S*(br*dr[3]+bt*dt[3]+bz*dz[3])**2]])
    return dict(N=N,P=P,dBr=put[0]*E0,dBt=put[1]*E0,dBz=put[2]*E0,dU=put[3]*E0,dB=sum(put[:3])*E0,
            release=-sum(put[:4])*E0,w=W0+sum(put[:4]),relative=np.sqrt(put[4]/put[5]),peak=peak,div=div,
            mass=mass,entropy=entropy,flux=flux,J_min=minJ,J_max=maxJ,S_min=minS,T_min=minT,
            gradp=np.sqrt(put[5]),force=np.sqrt(put[4]),bdotp=np.sqrt(put[6]),max_ptp_p=diffp)
if __name__=='__main__':
    test={}
    for name in ('star_2_1','star_4_2','star_6_3','candidate','peak_candidate'):
        for mode in (('legacy','minimum','repair') if 'candidate' in name else ('minimum',)):
            c=Chart(read(name),mode)
            trials=[]
            for N,P in ([(8,180),(14,360),(24,720)] if 'candidate' in name else [(10,96),(14,160),(20,256)]):
                r=audit(c,N,P)
                print(name,mode,N,P,r['release'],r['relative'],r['peak'],r['div'],r['flux'],flush=True)
                trials.append(r)
            test[name+'_'+mode]=trials
            (OUT/'thermal.json').write_text(json.dumps(test,indent=2))
