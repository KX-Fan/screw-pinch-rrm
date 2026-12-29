"""Local equilibrium test in unchanged subdomains. r and z are in units of a."""
import sys
from pathlib import Path
import csv
import numpy as np
from scipy.special import roots_legendre
folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'annulus'))
from annulus import Cylinder, GAMMA, p, LO
sys.path.insert(0,str(folder.parents[2]/'constant_pitch'))
from m3_audit import total_equilibrium, wprime

def annulus(s, N):
    eq = Cylinder(s)
    nodes, weights = roots_legendre(N)
    if s:
        m, n = 21, 11
        rs = np.sqrt((m/n-2)/s + .4)
        t = 3.5*(1+nodes)
        d = .01*np.exp(-t)
        r = rs-d
        left, right = rs-.01, rs-.01*np.exp(-7)
        arg = np.pi*t/7
        u = np.exp(t/2)*np.sin(arg)**3
        du = (u/2+3*np.pi/7*np.exp(t/2)*np.sin(arg)**2*np.cos(arg))/d
        dr = 3.5*d*weights
    else:
        m, n = 2, 1
        left, right = .426, .446
        r = .436+.010*nodes
        u = (1-nodes**2)**3
        du = -6*nodes*(1-nodes**2)**2/.010
        dr = weights*.010
    assert eq.edges[0] < left < right < np.sqrt(LO)
    x = r*r
    b, q, gp = eq.b(x), eq.q(x), GAMMA*p(x)
    A = b/(2*q)
    A2r = 4*r*A*A*(eq.b(x,1)/b-s/q)
    T, k, U = m/r, -n/2, du+u/r
    F = A*(m-n*q)
    if s:
        C = (F*U-2*A*T*u)/(T*T+k*k)
        V, W = (2*A*u+T*C)/F, k*C/F
        reduced = (F*F-4*A*A-r*A2r)*u*u + (F*U-2*A*T*u)**2/(T*T+k*k)
    else:
        optimal = 2*r*A*A*u/(r*r*A*A+b*b+gp)
        V, W = (U-optimal)/T, 0.
        reduced = (-r*A2r-4*r*r*A**4/(r*r*A*A+b*b+gp))*u*u
    D = U-T*V-k*W
    full = ((F*F-4*A*A-r*A2r)*u*u+(F*V+r*A*D-2*A*u)**2+
            (F*W+b*D)**2+gp*D**2)
    Q, Q2 = (r*dr)@full, (r*dr)@reduced
    assert Q<0 and abs(Q-Q2)<1.e-13
    return ['annulus',s,N,m,n,left,right,Q,Q2]

def old(N):
    c = .003
    z, w = roots_legendre(N)
    r = (1+z)*c/2
    u = r/c*(1-(r/c)**2)**3
    hp = wprime(r,total_equilibrium()(r))
    assert hp.min()>0 and c*c<1.e-5
    return ['M3D-C1','',N,2,1,0,c,-(w@(r*r*hp*u*u))*c/2,'']

if __name__=='__main__':
    with (folder/'local.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['case','shear','N','m','n','left','right','Wpp_over_E','reduced'])
        for N in [32,64,128,256]:
            for line in [old(N),annulus(0.,N),annulus(.45,N)]:
                print(line)
                out.writerow(line)
