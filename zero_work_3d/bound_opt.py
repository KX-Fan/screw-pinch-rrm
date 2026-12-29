"""Optimize the radii as well as the dual multipliers. Re-evaluate with bounds.solve."""
from bounds import *
def search(n,cache):
    w0,outer,compress=cache
    c=np.sqrt(2)/np.pi
    # Barrier constraints on separation through ordered endpoint bounds/linear constraints.
    def obj(z):
        x=np.r_[z[:n-1],1.];v=z[n-1:-1];l=z[-1]
        V,f,h,y=outer.sol(x)
        b=np.sqrt((V-2*pressure(x))/(1+x*omega(x)**2))
        lo=np.minimum.outer(f,f);hi=np.maximum.outer(f,f)
        Q=lo**2/8
        L=lo/16+c*(lo+hi)/np.sqrt(8)
        np.fill_diagonal(L,1.426*f/8)
        L[-1,-1]=f[-1]/np.sqrt(48)
        T,Td=compress(l)
        A=Q@v;B=L@v;C=c*c*v.sum()
        u=v@B;coef=l/2-2*C*v.sum()
        if coef<1e-5:return 1e3*(1-coef),np.r_[np.zeros(n-1),np.full(n,4*C),-.5]*1e3
        t=u/coef
        low=T+v@h-2*v@A-u*t
        dv=4*A-h+4*t*B+4*t*t*C
        right=v.sum()-v.cumsum()
        dQ=.25*f*v*(v+2*right)
        dL=2*v*(right/16+c/np.sqrt(8)*(v.sum()-v))+1.426*v*v/8
        dx=b*(-f*omega(x)*v+2*dQ+2*t*dL)
        return (w0-low)*1e3,1e3*np.r_[dx[:-1],dv,-Td-.5*t*t]
    z=np.r_[np.linspace(.39,.86,n)[:-1],np.full(n-1,.105/(n-1)),.06,.56]
    bounds=[(.063,.999)]*(n-1)+[(0,.4)]*n+[(.1,.88)]
    s=minimize(obj,z,method='SLSQP',jac=True,bounds=bounds,constraints=dict(type='ineq',fun=lambda w:np.diff(w[:n-1])-.0001),
         options=dict(maxiter=300,ftol=1.e-13))
    assert s.success
    zz=s.x
    settings=dict(terms=[dict(x=x,a=a) for x,a in zip(np.r_[zz[:n-1],1.],zz[n-1:-1]) if a>0],lambda_=zz[-1])
    ans=solve(76,.002,n,settings)
    assert abs((ans['w0']-ans['lower_w'])*1e3-s.fun)<1.e-8
    print(n,ans['upper_release_J'],np.round(zz,4),flush=True)
    return ans
if __name__=='__main__':
    cache=setup(76,.002)
    rows=[search(n,cache) for n in range(3,10)]
    best=min(rows,key=lambda v:v['upper_release_J'])
    rows.append(solve(144,.0005,0,best))
    (base/'results/optimized_bounds.json').write_text(json.dumps(rows,indent=2))
