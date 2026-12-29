"""Nested bundle helicity bounds. No symmetry or equilibrium of final field assumed."""
import numpy as np, json,sys
from pathlib import Path
from scipy.integrate import solve_ivp
from scipy.optimize import minimize,brentq
from scipy.special import roots_legendre
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'constant_pitch'))
from m3_bound import ode,pressure,omega

def setup(n,step):
    z,g=roots_legendre(n)
    sol=solve_ivp(ode,[0,.0625],[1.1,0.,0.,0.],method='DOP853',rtol=5e-14,atol=1e-15,max_step=step,dense_output=True)
    outer=solve_ivp(ode,[.0625,1.],sol.y[:,-1],method='DOP853',rtol=5e-14,atol=1e-15,max_step=step,dense_output=True)
    _,F,H,w0=outer.y[:,-1]
    x,w,V=np.hstack([(t,g*(b-a)/2,s.sol(t)[0]) for a,b,s in [(0,.0625,sol),(.0625,1,outer)] for t in [a+(1+z)*(b-a)/2]])
    p=pressure(x); b2=(V-2*p)/(1+x*omega(x)**2)
    def compress(l):
        K=(1-l)*b2
        def vol(m):
            j=np.sqrt(.5*K/m)
            for _ in range(12):
                v=K/j**2; u=p*j**(-5/3)
                j*=1+(u+.5*v-m)/(v+5*u/3)
            return j
        m=brentq(lambda v:w@vol(v)-1,.01,2,xtol=1e-15)
        j=vol(m)
        return w@(1.5*p*j**(-2/3)+.5*K/j)+.5*l*F*F,.5*(F*F-w@(b2/j))
    return w0,outer,compress

def solve(n,step,N,settings=None):
    w0,outer,compress=setup(n,step)
    knots=np.linspace(.0625,1,N+1)[1:]
    if settings is not None: knots=np.array([e['x'] for e in settings['terms']]);N=len(knots)
    assert knots[-1]==1 and np.all(np.diff(knots)>0)
    _,f,h,_=outer.sol(knots)
    c=np.sqrt(2)/np.pi
    lo=np.minimum.outer(f,f); hi=np.maximum.outer(f,f)
    Q0=lo**2/8
    Q1=lo/16+c*(lo+hi)/np.sqrt(8)
    # These coefficients bound the JOINT chord-space squared norm,
    # not necessarily individual cross terms of the projected K fields.
    # Diagonal: straight-line chord estimate on each subdomain, full disk exact linear term.
    np.fill_diagonal(Q1,1.426*f/8)
    Q1[-1,-1]=f[-1]/np.sqrt(48)
    Q2=np.full_like(Q1,c*c)
    def fun(X,ret=False):
        v=X[:-1];l=X[-1]
        T,Td=compress(l)
        A=Q0@v;B=Q1@v;C=Q2@v
        u=v@B;coef=l/2-2*v@C
        if coef<=1e-6:
            return (1-coef)*1e3,np.r_[4*C,-.5]*1e3
        t=u/coef
        low=T+v@h-2*v@A-u*t
        if ret:
            return dict(n=N,w0=w0,lower_w=low,upper_release_J=(w0-low)*np.pi*1e7,
                        upper_pct=(w0-low)/w0*100,lambda_=l,T=T,Q0=float(v@A),Q1=u,Q2=float(v@C),coef=coef,
                        terms=[dict(x=x,F=F,H=H,a=a) for x,F,H,a in zip(knots,f,h,v) if a>0])
        return (w0-low)*1e4,1e4*np.r_[4*A-h+4*t*B+4*t*t*C,-Td-.5*t*t]
    x=np.r_[np.full(N,.18/N),.48]
    if settings is not None: return fun(np.r_[[e['a'] for e in settings['terms']],settings['lambda_']],True)
    opt=minimize(fun,x,jac=True,method='L-BFGS-B',bounds=[(0,.4)]*N+[(.05,.88)],
                 options=dict(maxiter=500,gtol=2e-9,ftol=1e-14,maxcor=30))
    data=fun(opt.x,True)
    print(n,N,len(data['terms']),data['upper_release_J'],data['lambda_'],opt.nit,flush=True)
    return data
if __name__=='__main__':
    results=[solve(72,.002,i) for i in (2,4,8,16,32,64)]
    best=min(results,key=lambda r:r['upper_release_J'])
    results.append(solve(110,.0006,0,best))
    print(results[-1]['upper_release_J'])
    (base/'results/bounds.json').write_text(json.dumps(results,indent=2))
