"""Diagnostic only: compressible ideal MHD with isotropic viscosity in momentum.

Uses constant density one and nu measured in a v_A. Induction and pressure
remain ideal. Perturbation (u,i v,i w) exp[i(m theta - n z/2)] has all three
components zero at r=1 (no slip). Axis regularity imposes u=v=w=0 for
m>=2, u=v and w=0 for m=1, u=v=0 for m=0. No M3D-C1 discretization
or other transport is modeled. Each block is discretized using conforming
piecewise polynomials in radius and integrated with extra Gaussian points.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg.lapack import dpbtrf
from scipy.special import roots_legendre
from scipy.optimize import brentq
from m3_audit import q, p, gam, wprime, total_equilibrium


class Viscous:
    def __init__(self, nr=128, degree=3):
        self.nr = nr
        self.degree = d = degree
        x, w = roots_legendre(2 * d + 3)
        rg = (np.arange(nr)[:, None] + (1 + x[None, :]) / 2) / nr
        self.r = rg[:, :, None]
        self.weights = self.r * w[None, :, None] / (2 * nr)
        h = total_equilibrium()(rg.ravel()).reshape(self.r.shape)
        self.A = np.sqrt(h)
        self.b = 2 * q(self.r) * self.A
        self.drive = -4 * h - self.r * wprime(self.r, h)
        # Interleave components at each interpolation point.
        nloc = 3 * (d + 1)
        grid = -np.cos(np.pi * np.arange(d + 1) / d)
        u = np.zeros((1, len(x), nloc))
        du = np.zeros_like(u)
        for i in range(d + 1):
            poly = np.polynomial.Polynomial.fromroots(np.delete(grid, i))
            u[0, :, 3 * i] = poly(x) / poly(grid[i])
            du[0, :, 3 * i] = 2 * nr * poly.deriv()(x) / poly(grid[i])
        self.u, self.v, self.w = [np.roll(u, i, axis=2) for i in range(3)]
        self.du, self.dv, self.dw = [np.roll(du, i, axis=2) for i in range(3)]
        i, j = np.tril_indices(nloc)
        self.ij = (i, j)
        self.ind = (i - j, 3 * d * np.arange(nr)[:, None] + j)
        self.K = {
            axis: self.assemble((1, self.u), (1, self.v), (1, self.w), axis=axis)
            for axis in (0, 1, 2)
        }

    def assemble(self, *terms, axis=2):
        nr, d = self.nr, self.degree
        i, j = self.ij
        band = np.zeros((3 * (d + 1), 3 * (nr * d + 1)), order="F")
        for c, T in terms:
            gram = T.transpose(0, 2, 1) @ (self.weights * c * T)
            if axis == 1:
                # At the first node use dof #2 for the common value of u and v.
                gram[0, 2, :] = gram[0, 0, :] + gram[0, 1, :]
                gram[0, :, 2] = gram[0, :, 0] + gram[0, :, 1]
            np.add.at(band, self.ind, gram[:, i, j])
        return np.asfortranarray(band[:, (3 if axis >= 2 else 2) : -3])

    def matrices(self, m, n):
        if m < 0:
            raise ValueError("Use conjugation to make m nonnegative")
        axis = min(2, m)
        K = self.K[axis]
        k = -n / 2
        u, v, w = self.u, self.v, self.w
        r, A, b = self.r, self.A, self.b
        F = A * (m - n * q(r))
        D = self.du + (u - m * v) / r - k * w
        Q = self.assemble(
            (F * F + self.drive, u),
            (1, F * v + r * A * D - 2 * A * u),
            (1, F * w + b * D),
            (gam * p(r), D),
            axis=axis,
        )
        G = (
            self.assemble(
                (1, self.du),
                (1, self.dv),
                (1, self.dw),
                (1 / r**2, m * u - v),
                (1 / r**2, u - m * v),
                (m * m / r**2, w),
                axis=axis,
            )
            + k * k * K
        )
        return Q, G, K

    def solve(self, m, n, nus=(5e-6,)):
        Q, G, K = self.matrices(m, n)

        def pd(lam, nu):
            mat = Q + lam * (nu * G + lam * K)
            return dpbtrf(mat, lower=1, overwrite_ab=1)[1] == 0

        def growth(nu):
            lo, hi = 0.0, 0.2
            if pd(lo, nu):
                return 0.0
            assert pd(hi, nu)
            for _ in range(39):
                mid = (lo + hi) * 0.5
                if pd(mid, nu):
                    hi = mid
                else:
                    lo = mid
            return (hi + lo) * 0.5

        return [growth(nu) for nu in nus]


def threshold(model, other):
    def difference(nu):
        return model.solve(4, 2, [nu])[0] - model.solve(2 * other, other, [nu])[0]

    nu = brentq(difference, 1e-6, 5e-4, xtol=2e-13)
    return dict(
        other_n=other,
        nu=nu,
        rates=[model.solve(2 * n, n, [nu])[0] for n in range(1, 13)],
    )


def comparison(model, low, high):
    # All positive growth rates are nonincreasing with viscosity. An upper
    # endpoint rate of n=2 beats every n>=4 at the previous lower endpoint.
    grid = np.geomspace(low, high, 17)
    rows = np.array([model.solve(2 * n, n, grid) for n in range(1, 13)]).T
    margins = rows[1:, 1] - rows[:-1, 3:].max(axis=1)
    assert min(margins) > 0
    assert np.all(rows[1:-1].argmax(axis=1) == 1)
    return dict(nus=grid.tolist(), rates=rows.tolist(), min_margin_4_to_12=min(margins))


def offbranch(model):
    candidates = []
    max_m = 40
    max_n = 12
    for n in range(-max_n, max_n + 1):
        for m in range(max_m + 1):
            if m == 2 * n or (m == 0 and n < 0):
                continue
            gamma = model.solve(m, n)[0]
            if gamma >= 1e-6:
                candidates.append(dict(m=m, n=n, growth=gamma))
    return dict(
        nr=model.nr,
        degree=model.degree,
        nu=5e-6,
        m_range=[0, max_m],
        n_range=[-max_n, max_n],
        exclude="m=2n and redundant conjugate of m=0",
        threshold=1e-6,
        above=sorted(candidates, key=lambda row: -row["growth"]),
    )


def main():
    nn = list(range(1, 13))
    rows = []
    for nr, d in [(32, 3), (64, 3), (128, 3), (256, 3), (128, 4)]:
        model = Viscous(nr, d)
        vals = [model.solve(2 * n, n)[0] for n in nn]
        print(nr, d, vals, flush=True)
        rows.append(dict(nr=nr, degree=d, rates=vals))
    nus = [0.0, 1e-6, 2.5e-6, 5e-6, 1e-5, 2e-5, 4e-5, 8e-5, 1.6e-4]
    scan = np.array([model.solve(2 * n, n, nus) for n in nn]).T
    print(list(zip(nus, scan)), flush=True)
    thresholds = []
    for test in (Viscous(64, 3), model):
        endpoints = [threshold(test, other) for other in (3, 1)]
        print("crossings", endpoints, flush=True)
        thresholds.append(dict(nr=test.nr, degree=test.degree, endpoints=endpoints))
    interior = comparison(model, *[e["nu"] for e in endpoints])
    off = [offbranch(Viscous(nr, 3)) for nr in (32, 64)] + [offbranch(model)]
    print("off branch", off, flush=True)
    target = Path(__file__).resolve().parent / "results/m3/linear_visc.json"
    target.write_text(
        json.dumps(
            dict(
                n=nn,
                m=[2 * n for n in nn],
                nu=5e-6,
                rates=rows[-1]["rates"],
                convergence=rows,
                thresholds=thresholds,
                interior=interior,
                offbranch=off,
                scan=[
                    dict(nu=nu, rates=rates.tolist()) for nu, rates in zip(nus, scan)
                ],
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
