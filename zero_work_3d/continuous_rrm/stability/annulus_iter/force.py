"""Independent Eulerian force check by inverting the accepted ideal map."""
import csv
import numpy as np
from iterate import CASES, Cylinder, LO,HI,GAMMA,p,HERE,save,kick,shape
from annulus import dp

def eulerian(eq,alpha,r,v,steps):
    z=np.zeros_like(r+v)
    tmp=(r,v,z,z,z,z,z)
    for j,beta,delta,h in steps[::-1]:
        tmp=kick(tmp,j,beta,delta,-h)[0]
    R,V=tmp[:2]
    norm,inv,H=eq.coordinate(alpha)
    y=R*R
    w=norm(y)
    f,fp,fpp=shape(w)
    phi=V
    for _ in range(9):
        phi=phi-(phi+fp*np.sin(phi)-V)/(1+fp*np.cos(phi))
    assert np.max(abs(phi+fp*np.sin(phi)-V)) < 1e-12
    s,c=np.sin(phi), np.cos(phi)
    x=inv(w+f*c)
    D=1+fp*c
    b0,by=eq.b(x),eq.b(y)
    J=(b0/by)**alpha
    y_phi=H/by**alpha*f*s/D
    v_phi=D+fpp*f*s*s/D
    mismatch=2*eq.om(x)-.5
    bz=b0/J
    br=bz*mismatch*y_phi/(2*R)
    bt=bz*R*(.5+mismatch*v_phi)/2
    P=p(x)/J**GAMMA
    data=R,V,br,bt,bz,P,z
    for args in steps:
        data=kick(data,*args)[0]
    assert np.max(abs(data[0]-r))+np.max(abs(data[1]-v))<2e-12
    return np.stack(data[2:6])

def evaluate(eq,alpha,N,M,steps):
    lo,hi=np.sqrt([LO,HI])
    dr=(hi-lo)/N
    r=lo+dr*(np.arange(N+4)[:,None]-1.5)
    v=2*np.pi*(np.arange(M)+.5)/M
    fields=np.empty((4,N+4,M))
    for i in range(2,N+2,32):
        end=min(i+32,N+2)
        fields[:,i:end]=eulerian(eq,alpha,r[i:end],v,steps)
    for ix in (slice(None,2),slice(-2,None)):
        x=r[ix]**2
        bz=eq.b(x)
        fields[:,ix]=np.stack([np.zeros_like(x),np.sqrt(x)*bz*eq.om(x),bz,p(x)])
    _,bt_r,bz_r,P_r=(fields[:,:-4]-8*fields[:,1:-3]+8*fields[:,3:-1]-fields[:,4:])/(12*dr)
    fields=fields[:,2:-2]
    r=r[2:-2]
    m=np.arange(M//2+1)
    br_v,bt_v,bz_v,P_v=np.fft.irfft(np.fft.rfft(fields)*1j*m,n=M)
    br,bt,bz,P=fields
    Jr=2*bz_v/r+.5*bt_v
    Jt=-.5*br_v-bz_r
    Jz=bt_r+bt/r-2*br_v/r
    grad=np.array([P_r,2*P_v/r,-.5*P_v])
    lor=np.array([Jt*bz-Jz*bt,Jz*br-Jr*bz,Jr*bt-Jt*br])
    F=lor-grad
    rms=lambda q:np.sqrt(np.sum(r*np.sum(q*q,axis=0))/(M*r.sum()))
    p0r=2*r*dp(r*r)
    norm=np.sqrt(np.sum(r*p0r**2)/r.sum())
    peak=np.max(np.sqrt(np.sum(F**2,axis=0)))
    return dict(k=eq.k,Nr=N,Nv=M,steps=len(steps),rms=rms(F),peak=peak,
                gradp_rms=rms(grad),lorentz_rms=rms(lor),gradp_cyl_rms=norm,
                relative_gradp=rms(F)/rms(grad),relative_fixed=rms(F)/norm)

if __name__=='__main__':
    rows=[]
    for k,alpha in CASES:
        eq=Cylinder(k)
        with (HERE/'trajectory.csv').open() as file:
            steps=[tuple(float(row[key]) for key in ('j','beta','delta','h'))
                   for row in csv.DictReader(file) if float(row['k'])==k]
        for N,M in [(96,128),(192,256),(384,512),(768,1024)]:
            for path in [[],steps]:
                row=evaluate(eq,alpha,N,M,path)
                rows.append(row)
                print(k,N,M,len(path),row['rms'],row['peak'],row['relative_gradp'],row['relative_fixed'],flush=True)
    save('force.csv',rows)
