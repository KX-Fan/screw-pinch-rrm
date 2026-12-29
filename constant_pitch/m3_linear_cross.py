"""Independent radial stability calculation via the ideal MHD energy principle.

At each trial growth squared, eliminate both tangential displacements analytically
including inertia. Solve the remaining quadratic form by Galerkin finite elements.
Positive-definiteness determines the largest unstable eigenvalue by bisection.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import cholesky_banded, eig_banded
from scipy.special import roots_legendre
from m3_audit import total_equilibrium, q, p, wprime, gam

EQ = total_equilibrium()


class Cross:
    def __init__(self, nr=256, L=3, ng=10):
        self.L = L
        self.nr = nr
        self.ng = ng
        self.rnodes = np.linspace(0, 1, nr + 1)
        s, w = roots_legendre(ng)
        r = (np.arange(nr)[:, None] + (s[None, :] + 1) / 2) / nr
        self.r = r
        self.weight = r * w[None, :] / (2 * nr)
        rs = np.linspace(-1.0, 1.0, L + 1)
        U = np.zeros((ng, L + 1))
        Up = np.zeros_like(U)
        for i in range(L + 1):
            poly = np.polynomial.Polynomial.fromroots(np.delete(rs, i))
            U[:, i] = poly(s) / poly(rs[i])
            Up[:, i] = poly.deriv()(s) * 2 * nr / poly(rs[i])
        mat = np.tril_indices(L + 1)
        vi, vj = mat
        self.grams = np.stack(
            [
                (U[:, vi] * U[:, vj]),
                U[:, vi] * Up[:, vj] + U[:, vj] * Up[:, vi],
                Up[:, vi] * Up[:, vj],
            ],
            axis=0,
        )
        j = np.arange(nr)[:, None] * L + vj[None, :]
        self.ind = (np.broadcast_to((vi - vj)[None, :], j.shape), j)
        self.u, self.up = U, Up
        self.a = np.sqrt(EQ(r.ravel()).reshape(r.shape))
        self.b = 2 * q(r) * self.a
        self.drive = -(4 * self.a**2 + r * wprime(r, self.a**2))
        self.R = gam * p(r)

    def make(self, m, n, closure="adiabatic"):
        assert m >= 1
        if closure not in ("adiabatic", "incompressible"):
            raise ValueError("Unknown pressure closure")
        k = -n / 2.0
        r = self.r
        h = np.hypot(m / r, k)
        alpha = m / r / h
        beta = k / h
        A = alpha * self.b - beta * r * self.a
        C = 2 * self.a * beta
        F = self.a * (m - n * q(r))
        offset = 0 if m == 1 else 1
        Y = F / h
        Qzero = F * F + self.drive + (Y / r - 2 * self.a * alpha) ** 2
        Qcross = (Y / r - 2 * self.a * alpha) * Y

        def qf(lam, mode=False):
            P = lam / h**2
            T = lam / (lam + F**2)
            inv = 1 / (self.R + P + T * A * A) if closure == "adiabatic" else 0.0
            u0 = T * A * C - P / r
            X = Qzero + lam + P / r**2 + T * C**2 - u0 * u0 * inv
            Y1 = Qcross + P / r + u0 * P * inv
            Z = Y**2 + P - P * P * inv
            val = sum((self.weight * c) @ G for c, G in zip((X, Y1, Z), self.grams))
            band = np.zeros((self.L + 1, self.nr * self.L + 1))
            np.add.at(band, self.ind, val)
            band = band[:, offset:-1].copy()
            band[1:, -1] = 0
            for i in range(1, self.L + 1):
                band[i, -i:] = 0.0
            if mode:
                eig, vec = eig_banded(band, lower=True, select="i", select_range=(0, 0))
                f = np.pad(vec[:, 0], (offset, 1))
                f /= np.max(abs(f))
                ix = (
                    np.arange(self.nr)[:, None] * self.L
                    + np.arange(self.L + 1)[None, :]
                )
                u = f[ix] @ self.u.T
                up = f[ix] @ self.up.T
                Q = up + u / r
                D = (P * Q - T * A * C * u) * inv
                Vt = (Q - D) / h
                Vn = -F * (A * D + C * u) / (lam + F**2)
                v = alpha * Vt - beta * Vn
                w = beta * Vt + alpha * Vn
                energy = (
                    (F**2 + self.drive) * u**2
                    + (F * v + r * self.a * D - 2 * self.a * u) ** 2
                    + (F * w + self.b * D) ** 2
                    + self.R * D**2
                )
                norm = u * u + v * v + w * w
                # Direct check against B1=curl(xi cross B0), j0, and pressure work
                ap = wprime(r, self.a**2) / (2 * self.a)
                from m3_audit import dp, dq

                bp = 2 * q(r) * ap + 2 * dq(r) * self.a
                mt = F * v + r * self.a * D + r * ap * u
                mz = F * w + self.b * D + bp * u
                current = (2 * self.a + r * ap) * (mt + F * v) + bp * (mz + F * w)
                eq2 = (
                    (F * u) ** 2
                    + mt**2
                    + mz**2
                    - u * current
                    + self.R * D**2
                    + u * dp(r) * D
                )

                def I(x):
                    return np.sum(self.weight * x)

                return dict(
                    max_err=float(np.max(abs(energy - eq2))),
                    lambda_check=-I(eq2) / I(norm),
                    kinetic_core=I(norm * (r <= 0.25)) / I(norm),
                    kinetic_radius=I(norm * r) / I(norm),
                    peak_radius=np.argmax(abs(f)) / (self.L * self.nr),
                    compression=I(D * D) / I(norm),
                )
            try:
                cholesky_banded(band, lower=True, check_finite=False)
                return True
            except np.linalg.LinAlgError:
                return False

        return qf

    def solve(self, m, n, closure="adiabatic", mode=False):
        qf = self.make(m, n, closure)
        a, b = 1e-14, 0.3
        if qf(a):
            return 0.0
        assert qf(b)
        for _ in range(46):
            l = (a + b) * 0.5
            if qf(l):
                b = l
            else:
                a = l
        answer = np.sqrt((a + b) * 0.5)
        if not mode:
            return answer
        return dict(m=m, n=n, growth=answer, closure=closure, **qf(answer**2, True))


def run():
    (Path(__file__).resolve().parent / "results/m3").mkdir(parents=True, exist_ok=True)
    rows = []
    nn = [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        16,
        20,
        24,
        32,
        48,
        64,
        80,
        100,
        160,
        256,
        512,
    ]
    for nr, l in [(32, 3), (64, 3), (128, 3), (256, 3), (256, 5)]:
        test = Cross(nr, l, l + 6)
        vals = [test.solve(n * 2, n) for n in nn]
        print(nr, l, list(zip(nn, np.round(vals, 10))), flush=True)
        rows.append(dict(nr=nr, degree=l, rates=vals))
    modes = [test.solve(2 * n, n, mode=True) for n in [1, 2, 3, 4, 6, 12, 24, 48, 100]]
    assert all(
        abs(x["growth"] ** 2 - x["lambda_check"]) < 1e-10 and x["max_err"] < 1e-12
        for x in modes
    )
    print(modes, flush=True)
    inc = [test.solve(2 * n, n, "incompressible") for n in nn]
    print("incompressible", list(zip(nn, inc)), flush=True)
    out = Path(__file__).resolve().parent / "results/m3/linear_cross.json"
    out.write_text(
        json.dumps(
            dict(n=nn, convergence=rows, modes=modes, incompressible=inc), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
