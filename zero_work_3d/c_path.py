"""Admissible interpolation of the helical shape, recomputing the two angle measures."""
from c_chart import Chart, OUT, b2, p0, E0, g, om
import numpy as np
import json

def along(a,t,N,P):
    c=Chart(a)
    c.f.c*=t
    dm=dt=0.
    smin=mmin=tmin=jmin=1.
    err=0.
    for d in c.batches(N,P,False,True):
        x,w,S,T,M,b=(d[k] for k in ('x','w','S','T','M','b'))
        br,bt,bz,p,rho=d['V']
        dm+=np.sum(.5*w*(S*(br**2+bt**2+bz**2)-b**2*(1+x*om(x)**2)))
        dt+=np.sum(w*(S*p-p0(x))/(g-1))
        smin=min(smin,S.min());mmin=min(mmin,M.min());tmin=min(tmin,T.min())
        jmin=min(jmin,(1/rho).min())
        err=max(err,*[abs(z.mean(1)-1).max() for z in (M,T)])
    return dict(t=t,release=-(dm+dt)*E0,dB=dm*E0,dU=dt*E0,S_min=smin,M_min=mmin,T_min=tmin,J_min=jmin,err=err)
if __name__=='__main__':
    a=json.loads((OUT/'extended_72.json').read_text())
    results=[]
    for N,P,n in [(8,288,17),(14,504,33)]:
        r=[along(a,t,N,P) for t in np.linspace(0,1,n)]
        print(N,P,min(d['release'] for d in r[1:]),max(d['release'] for d in r),r[-1],flush=True)
        results.append(dict(N=N,P=P,rows=r))
    (OUT/'path.json').write_text(json.dumps(results,indent=2))
