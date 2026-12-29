"""Frozen-in finite restacks driven by on-state directional energy curvature.
Run with -B from the project environment. Writes only in this directory.
"""
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from annular_flow import envelope, fields, curvature, Cylinder, LO, HI, GAMMA, SCALE, p, shape

CASES = [(0., 2.041249345952497), (.45, 2.3994809402339903)]
BETAS = (-.08, -.1, -.12, -.14)
MODES = range(1,7)

def initial(eq, alpha, n):
    data = fields(eq,alpha,n)
    _, inv, _ = eq.coordinate(alpha)
    w = (1+roots_legendre(n)[0][:,None])/2
    x = inv(w+shape(w)[0]*np.cos((np.arange(n)+.5)*2*np.pi/n))
    J = (eq.b(x)/eq.b(inv(w)))**alpha
    return data,J,x

def kick(data,j,beta,delta,h,radial=envelope,limits=(LO,HI),helical=(2,1)):
    """Symmetric composition of a type-2 generating function and its adjoint.
    Push both positions and the B-directed tangent. Fixed physical z.
    """
    r,v,br,bt,bz,P,vol = data
    m,n=helical
    t = h/2
    phase = j*v+delta
    s,c = np.sin(phase),np.cos(phase)
    w = r*np.exp(beta*r**2/2)
    # Q(R)-Q(r)=t*A(R)*sin(phase), w=dQ/dr and A=w*U.
    R = r
    for _ in range(6):
        u,_,_,d,dr,_ = radial(R,beta)
        W = R*np.exp(beta*R**2/2)
        a = W*u
        err = np.exp(beta*r**2/2)*np.expm1(beta*(R**2-r**2)/2)/beta-t*a*s
        if np.max(abs(err))<1.e-15:
            break
        R = R-err/(W*(1-t*d*s))
    assert np.max(abs(err))<2e-14
    y0 = j*(m*bt/r-.5*n*bz)
    X = (w*br+t*a*c*y0)/(W*(1-t*d*s))
    Y = (1-t*d*s)*y0+t*dr*X*c
    # Inverse of the opposite half-step.
    phase_half = phase+t*d*c
    ph = phase_half
    for _ in range(6):
        S,C = np.sin(ph),np.cos(ph)
        err = ph-phase_half-t*d*C
        if np.max(abs(err))<5e-15:
            break
        ph = ph - err/(1+t*d*S)
    assert np.max(abs(err))<2.e-14
    Qdiff = t*a*S
    r1 = np.sqrt(R**2 + 2*np.log1p(beta*Qdiff*np.exp(-beta*R**2/2))/beta)
    assert r1.min()**2 > limits[0] and r1.max()**2 < limits[1]
    Y1 = (Y+t*dr*X*C)/(1+t*d*S)
    X1 = ((1+t*d*S)*W*X + t*a*C*Y1)/(r1*np.exp(beta*r1**2/2))
    logf = beta*(r1**2-r**2)/2
    f = np.exp(logf)
    Bt1 = r1*(Y1/j+.5*n*bz)/m
    dm = ((X1-br)*(X1+br)+(Bt1-bt)*(Bt1+bt)
          +(X1**2+Bt1**2+bz**2)*np.expm1(logf))/2
    dt = P*np.expm1((GAMMA-1)*logf)/(GAMMA-1)
    new = r1,(ph-delta)/j,X1*f,Bt1*f,bz*f,P*np.exp(GAMMA*logf),vol/f
    return new,f,SCALE*np.sum(vol*dm),SCALE*np.sum(vol*dt)

def probes(data):
    """At each j,beta choose phase with zero slope and a steep descent phase."""
    r,v,*other=data
    for j in MODES:
        for beta in BETAS:
            a,b=curvature(data,j,beta)
            c,d=curvature((r,v+np.pi/(2*j),*other),j,beta)
            shift = np.arctan2(c,a) if np.hypot(a,c)>1e-14 else np.pi/2
            for kind,delta in [('restack',shift-np.pi/2),('relax',shift+np.pi)]:
                wp,wpp=curvature((r,v+delta/j,*other),j,beta)
                yield dict(kind=kind,j=j,beta=beta,delta=delta,
                           wp=SCALE*wp,wpp=SCALE*wpp)

def line(data,probe,hs):
    j,beta,delta=[probe[k] for k in ['j','beta','delta']]
    trial = [(h,*kick(data,j,beta,delta,h)) for h in hs]
    return min(trial,key=lambda t:t[-2]+t[-1])

def save(name,rows):
    with (HERE/name).open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def run(eq,alpha,n=64,count=8):
    data,J,x=initial(eq,alpha,n)
    W=eq.trial(alpha,n)['dW_J']
    rows=[]; scans=[]
    for it in range(1,count+1):
        for kind in ('restack','relax'):
            candidates=[row for row in probes(data) if row['kind']==kind]
            scans.extend([dict(k=eq.k,it=it,**row) for row in candidates])
            if kind=='restack':
                probe=min(candidates,key=lambda row:row['wpp'])
                if probe['wpp']>=-1e-4:
                    continue
                hs=np.array([-.012,-.006,-.003,.003,.006,.012])
            else:
                probe=min(candidates,key=lambda row:row['wp'])
                hs=np.array([.0001,.0003,.001,.002,.004,.008])
            h,new,f,dm,dt=line(data,probe,hs)
            if dm+dt>=-1e-8:
                continue
            data,J,W=new,J/f,W+dm+dt
            row=dict(k=eq.k,it=it,**probe,h=h,dW_step=dm+dt,dW_total=W,
                     J_min=J.min(),J_max=J.max())
            print(eq.k,it,kind,probe['j'],round(probe['wp'],5),round(probe['wpp'],5),h,
                  round(dm+dt,7),round(W,7),flush=True)
            rows.append(row)
    return rows,scans

def replay(eq,alpha,n,rows):
    data,J,x=initial(eq,alpha,n)
    ref=eq.trial(alpha,n)
    wm,wt=ref['dWM_J'],ref['dWT_J']
    out=[]
    for row in rows:
        j,beta,delta,h=[row[key] for key in ['j','beta','delta','h']]
        wp,wpp=curvature((data[0],data[1]+delta/j,*data[2:]),j,beta)
        eps=1e-4
        plus,minus=[sum(kick(data,j,beta,delta,t)[2:]) for t in (eps,-eps)]
        new,f,dm,dt=kick(data,j,beta,delta,h)
        J/=f
        wm+=dm;wt+=dt
        data=new
        out.append(dict(k=eq.k,N=n,it=row['it'],kind=row['kind'],j=j,wp=SCALE*wp,
                        wpp=SCALE*wpp,wpp_fd=(plus+minus)/eps**2,
                        dW_step=dm+dt,dWM=wm,dWT=wt,dW_total=wm+wt,
                        J_min=J.min(),J_max=J.max(),mass=abs(np.sum(data[-1]/J)/(HI-LO)-1),
                        volume=abs(np.sum(data[-1])/(HI-LO)-1),
                        K_max=np.max(np.abs(data[-2]*J**GAMMA/p(x)-1))))
    print('replay',eq.k,n,out[-1],flush=True)
    return out

def main():
    trajectories=[];probes_all=[];audits=[];terminal=[]
    for k,alpha in CASES:
        eq=Cylinder(k)
        rows,scans=run(eq,alpha)
        trajectories.extend(rows)
        probes_all.extend(scans)
        for n in (64,128,192):
            audits.extend(replay(eq,alpha,n,rows))
        data,J,x=initial(eq,alpha,128)
        for row in rows:
            data=kick(data,*(row[key] for key in ['j','beta','delta','h']))[0]
        terminal.extend([dict(k=k,**row) for row in probes(data)])
    save('trajectory.csv',trajectories)
    save('probes.csv',probes_all)
    save('audit.csv',audits)
    save('terminal.csv',terminal)

if __name__=='__main__':
    main()
