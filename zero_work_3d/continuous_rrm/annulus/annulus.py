"""Finite ideal, off-axis maps. No force relaxation or ground-state claim."""
import csv
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent
GAMMA = 5 / 3
SCALE = np.pi * 1e7  # J, a=1 m, B*=1 T, Lz=4*pi*a and mu0=4*pi*1e-7
LO, HI = 0.20, 0.60  # squared radii
EPS = 0.18


def p(x):
    return 0.05 + 0.6 * x * (x*x/3 - 0.4*x + 0.16*0.64)


def dp(x):
    return 0.6 * (x-0.16) * (x-0.64)


def shape(w, eps=EPS):
    a = 4*w*(1-w)
    return (eps*a**3, 12*eps*a**2*(1-2*w),
            eps*(96*a*(1-2*w)**2 - 24*a**2))


def forward(w0, phi, eps=EPS):
    # Monotone implicit equation at fixed old phase. Outside is the identity.
    w = np.broadcast_arrays(w0, phi)[0].copy()
    for _ in range(12):
        f, fp, _ = shape(w, eps)
        w -= (w + f*np.cos(phi) - w0)/(1 + fp*np.cos(phi))
    f, fp, _ = shape(w, eps)
    assert np.max(abs(w + f*np.cos(phi) - w0)) < 2e-14
    return w, phi + fp*np.sin(phi)


class Cylinder:
    def __init__(self, shear):
        self.k = shear
        grid = np.linspace(0., 1., 8193)

        def rhs(x, y):
            return [(-2*dp(x)-2*self.om(x)**2*(1-x*shear/self.q(x))*y[0])
                    / (1+x*self.om(x)**2)]

        s = solve_ivp(rhs, (0, 1), [1.], t_eval=grid, method='DOP853',
                      rtol=3e-14, atol=1e-15, max_step=0.02)
        assert s.success and np.min(s.y) > 0 and p(grid).min() > 0
        self.grid = grid
        self.b = CubicSpline(grid, np.sqrt(s.y[0]))
        self.edges = np.sqrt([brentq(self.suydam, 0., .4),
                              brentq(self.suydam, .4, 1.)])
        assert np.count_nonzero(np.diff(np.signbit(self.suydam(grid)))) == 2
        assert self.edges[0]**2 < LO < HI < self.edges[1]**2
        mid = (grid[:-1] + grid[1:])/2
        self.radial_residual = np.max(abs(2*self.b(mid)*self.b(mid, 1)
                                        - rhs(mid, [self.b(mid)**2])[0]))

    def q(self, x):
        return 2 + self.k * (x-.4)

    def om(self, x):
        return .5/self.q(x)

    def suydam(self, x):
        # [8 dp/dr + r b^2 (d ln q/dr)^2] / (16 r) for r>0
        return dp(x) + x/4 * (self.k*self.b(x)/self.q(x))**2

    def coordinate(self, alpha):
        F = CubicSpline(self.grid, self.b(self.grid)**alpha).antiderivative()
        H = F(HI)-F(LO)
        norm = lambda x: (F(x)-F(LO))/H
        return norm, CubicSpline(norm(self.grid), self.grid), H

    def trial(self, alpha, n=96, material=False, eps=EPS):
        # Integrate either in (new w, old phase) or in original (x, old phase).
        if abs(eps)*192/(25*np.sqrt(5)) >= 1:
            raise ValueError('Amplitude does not guarantee invertibility')
        norm, inv, H = self.coordinate(alpha)
        z, weights = roots_legendre(n)
        z, weights = (1+z[:, None])/2, weights[:, None]/(2*n)
        phi = (np.arange(n)+.5)*(2*np.pi/n)
        s, c = np.sin(phi), np.cos(phi)
        if material:
            x = LO + (HI-LO)*z
            w, _ = forward(norm(x), phi, eps)
        else:
            w = z
            x = inv(w + shape(w, eps)[0]*c)
        y = inv(w)
        f, fp, fpp = shape(w, eps)
        D = 1 + fp*c
        b0, by = self.b(x), self.b(y)
        J = (b0/by)**alpha
        # Derivatives at fixed original radius under a change of old phase.
        y_phi = H/by**alpha * f*s/D
        v_phi = D + fpp*f*s*s/D
        mismatch = 2*self.om(x)-.5
        bz = b0/J
        br = bz*mismatch*y_phi/(2*np.sqrt(y))
        bt = bz*np.sqrt(y)*(.5 + mismatch*v_phi)/2
        pressure = p(x)/J**GAMMA
        if material:
            # Integrate pulled-back energies against initial volume.
            coord = x
            volume = weights*(HI-LO)
            factor = J
        else:
            # Compare energy densities on the same Eulerian grid.
            coord = y
            volume = weights*H*D/by**alpha
            factor = 1.
        mag0 = self.b(coord)**2*(1+coord*self.om(coord)**2)
        dm = SCALE*np.sum(volume*((br**2+bt**2+bz**2)*factor-mag0))/2
        dt = SCALE*np.sum(volume*(pressure*factor-p(coord)))/(GAMMA-1)
        return dict(k=self.k, alpha=alpha, eps=eps, N=n,
                    r_inner=self.edges[0], r_outer=self.edges[1],
                    dWM_J=dm, dWT_J=dt, dW_J=dm+dt,
                    Br_max_sample=np.max(abs(br)), J_min_sample=J.min(),
                    J_max_sample=J.max(), D_min_sample=D.min(),
                    mass_rel=abs(np.sum(volume*factor/J)/(HI-LO)-1),
                    entropy_rel=abs(np.sum(volume*(factor/J*np.log(pressure*J**GAMMA)
                                                   -np.log(p(coord))))/(HI-LO)),
                    residual_initial_b2=self.radial_residual)


def main():
    rows = []
    for k in (0., .45):
        eq = Cylinder(k)
        best = minimize_scalar(lambda a: eq.trial(a, n=80)['dW_J'],
                               bounds=(0., 4.), method='bounded').x
        for alpha in (1., 2., best):
            for n in (48, 96, 192):
                row = eq.trial(alpha, n)
                ref = eq.trial(alpha, n, material=True)
                row['material_dW_J'] = ref['dW_J']
                row['max_component_diff_J'] = max(abs(row[key]-ref[key])
                                                  for key in ('dWM_J','dWT_J'))
                rows.append(row)
            assert abs(rows[-1]['dW_J']-rows[-2]['dW_J']) < 1e-7
            assert row['max_component_diff_J'] < 1e-7 and row['J_min_sample'] > 0
            assert row['mass_rel'] < 1e-10 and row['entropy_rel'] < 1e-10
            print(k, alpha, row['dWM_J'], row['dWT_J'], row['dW_J'],
                  row['max_component_diff_J'], row['Br_max_sample'])
        assert abs(eq.trial(1., eps=0.)['dW_J']) < 1e-7
        assert eq.radial_residual < 1e-9
    with (HERE/'energy.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
