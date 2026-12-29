"""Symmetry-odd radial interchange at a nonstationary trial state.
Independent energy check by finite integration of the flow and its tangent.
"""
from pathlib import Path
import sys
import csv
import numpy as np
from scipy.special import roots_legendre
folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent / "annulus"))
from annulus import Cylinder, GAMMA, LO, HI, EPS, SCALE, p, shape, HERE


def fields(eq, alpha, n):
    _, inverse, H = eq.coordinate(alpha)
    z, weights = roots_legendre(n)
    w = (1+z[:, None])/2
    phi = (np.arange(n)+.5)*(2*np.pi/n)
    s, c = np.sin(phi), np.cos(phi)
    f, fp, fpp = shape(w)
    x = inverse(w+f*c)
    y = inverse(w)
    D = 1 + fp*c
    b0, by = eq.b(x), eq.b(y)
    J = (b0/by)**alpha
    y_phi = H/by**alpha * f*s/D
    v_phi = D + fpp*f*s*s/D
    lam = 2*eq.om(x)-.5
    bz = b0/J
    br = bz*lam*y_phi/(2*np.sqrt(y))
    bt = bz*np.sqrt(y)*(.5 + lam*v_phi)/2
    pressure = p(x)/J**GAMMA
    vol = weights[:, None]*H*D/(2*n*by**alpha)
    return np.sqrt(y), phi+fp*s, br, bt, bz, pressure, vol


def envelope(r, beta):
    h = HI-LO
    t = (r*r-LO)/h
    a = 4*t*(1-t)
    ar = 8*r*(1-2*t)/h
    arr = 8*(1-2*t)/h-32*r*r/h**2
    arrr = -96*r/h**2
    u = a**4
    ur = 4*a**3*ar
    urr = 12*a*a*ar**2 + 4*a**3*arr
    urrr = 24*a*ar**3 + 36*a*a*ar*arr + 4*a**3*arrr
    g = 1/r + beta*r
    gr = beta - 1/r**2
    return (u, ur, urr, ur+g*u, urr+g*ur+gr*u,
            urrr+g*urr+2*gr*ur+2*u/r**3)


def curvature(data, j, beta):
    r, v, br, bt, bz, P, vol = data
    m, k = 2*j, -j/2
    u, ur, urr, d, dr, drr = envelope(r, beta)
    D, Dr, Drr = d/m, dr/m, drr/m
    ss, cc = np.sin(j*v), np.cos(j*v)
    phaseB = m*bt/r + k*bz
    ar = u*ss
    da = br*ur*ss + phaseB*u*cc
    dd = br*Dr*cc - phaseB*D*ss
    g = 1/r + beta*r
    a2 = u*ur + u*u*g*cc**2
    da2 = (br*(ur**2+u*urr+(2*u*ur*g+u*u*(beta-1/r**2))*cc**2)
           - 2*phaseB*u*u*g*cc*ss)
    dd2 = (br*(ur*Dr+u*Drr-2*m*D*Dr)*ss*cc
           +phaseB*(u*Dr-m*D**2)*(cc**2-ss**2))
    bt1 = ar*bt/r + r*dd
    bt2 = a2*bt/r + 2*ar*dd + r*dd2
    # L=log(1/J). Here br,bt,bz are the original Eulerian fields.
    L1 = beta*r*ar
    L2 = beta*(ar*ar+r*a2)
    mag = .5*(br**2+bt**2+bz**2)
    first = br*da + bt*bt1
    second = da*da + br*da2 + bt1*bt1 + bt*bt2
    wp = np.sum(vol*(first+(mag+P)*L1))
    wpp = np.sum(vol*(second+2*first*L1+(mag+P)*L2+(mag+(GAMMA-1)*P)*L1**2))
    return wp, wpp


def finite(data, j, beta, h, steps=8):
    # Push the tangent through the flow. X and Y are B.grad r(t), B.grad theta(t).
    r, v, br, bt, bz, P, vol = data
    m, k = 2*j, -j/2
    def rhs(z):
        R, phase, X, Y = z
        a = (R**2-LO)/(HI-LO)
        assert np.min(a)>0 and np.max(a)<1
        u = (4*a*(1-a))**4
        ur = 4*(4*a*(1-a))**3*8*R*(1-2*a)/(HI-LO)
        urr = (12*(4*a*(1-a))**2*(8*R*(1-2*a)/(HI-LO))**2
               +4*(4*a*(1-a))**3*(8*(1-2*a)/(HI-LO)-32*R**2/(HI-LO)**2))
        D = (ur+u/R+beta*R*u)/m
        Dr = (urr+ur/R-u/R**2+beta*(u+R*ur))/m
        s, c = np.sin(phase), np.cos(phase)
        return np.array([u*s, m*D*c, ur*X*s+u*c*(m*Y+k*bz),
                         Dr*X*c-D*s*(m*Y+k*bz)])
    z = np.array(np.broadcast_arrays(r, j*v, br, bt/r))
    step = h/steps
    for _ in range(steps):
        a = rhs(z)
        b = rhs(z+step*a/2)
        c = rhs(z+step*b/2)
        d = rhs(z+step*c)
        z += step*(a+2*b+2*c+d)/6
    R, _, X, Y = z
    L = beta*(R*R-r*r)/2
    dm = ((X-br)*(X+br)+(R*Y-bt)*(R*Y+bt)+
          (X*X+(R*Y)**2+bz*bz)*np.expm1(L))/2
    dt = P*np.expm1((GAMMA-1)*L)/(GAMMA-1)
    return np.sum(vol*(dm+dt))


def main():
    raw = np.genfromtxt(HERE/'energy.csv', names=True, delimiter=',')
    with (folder/'annular_flow.csv').open('w',newline='') as file:
        out = csv.writer(file)
        out.writerow(['k','alpha','N','m','n','beta','dW_deps_J',
                      'Wp_over_E','Wpp_over_E','h','dW_plus_J','dW_minus_J','Wpp_fd_over_E'])
        for row in raw[raw['N']==192]:
            eq = Cylinder(row['k'])
            alpha = row['alpha']
            step = 1e-5
            slope = (eq.trial(alpha,eps=EPS+step)['dW_J']-
                     eq.trial(alpha,eps=EPS-step)['dW_J'])/(2*step)
            for n in (64,128,192):
                fields0 = fields(eq, alpha, n)
                for j, beta in ((1,-.1),(2,0.),(2,-.1)):
                    wp, wpp = curvature(fields0, j, beta)
                    assert abs(wp)<1.e-12
                    confirm = n==128 and j==2 and beta==-.1
                    for h in ((.001,.0005,.00025) if confirm else (0.,)):
                        plus = minus = fd = ''
                        if confirm:
                            plus = finite(fields0,j,beta,h)
                            minus = finite(fields0,j,beta,-h)
                            fd = (plus+minus)/h**2
                            assert plus<0 and minus<0
                            if h==.00025:
                                assert abs(fd/wpp-1)<.001
                            plus, minus = SCALE*plus, SCALE*minus
                        out.writerow([eq.k,alpha,n,2*j,j,beta,slope,wp,wpp,h,plus,minus,fd])
                    if n==192 and j==2 and beta==-.1:
                        print(eq.k,alpha,wp,wpp,slope)
                        assert wpp<0


if __name__=='__main__':
    main()
