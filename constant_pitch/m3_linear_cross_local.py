"""Local high-n limit along m/n tending to q(r_s), Γ=5/3, rho0=1.

ξ=K_s (r-r_s). Parameter λ is dimensionless growth squared.
The positive parity ground mode of the local whole-line problem is even.
A scalar Gaussian finite element form is used with the inertial weight
(1+|d/dξ|²). The two algebraic tangential components are eliminated exactly.
"""
from pathlib import Path
import numpy as np
import json
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre
from scipy.linalg import cholesky_banded
from m3_audit import q, dq, p, dp, gam, total_equilibrium

EQ = total_equilibrium()


class Local:
    def __init__(self, L=40, nr=100, d=4):
        z, w = roots_legendre(d + 4)
        r = (np.arange(nr)[:, None] + (z + 1) * 0.5) * L / nr
        mat = np.tril_indices(d + 1)
        vi, vj = mat
        ix = np.arange(nr)[:, None] * d + vj[None, :]
        self.ind = (np.broadcast_to((vi - vj)[None, :], ix.shape), ix)
        self.shape = (d + 1, d * nr + 1)
        loc = np.linspace(-1.0, 1.0, d + 1)
        U, Up = [], []
        for i in range(d + 1):
            poly = np.polynomial.Polynomial.fromroots(np.delete(loc, i))
            U.append(poly(z) / poly(loc[i]))
            Up.append(poly.deriv()(z) * 2 * nr / L / poly(loc[i]))
        self.G = (np.array(U)[vi] * np.array(U)[vj] * w).T
        self.Gp = (np.array(Up)[vi] * np.array(Up)[vj] * w).T
        self.xi = r

    def solve(self, r):
        a2 = float(EQ(r))
        B2 = (4 * q(r) ** 2 + r * r) * a2
        S2 = a2 * dq(r) ** 2 / ((q(r) / r) ** 2 + 0.25)
        G = 2 * r * a2 * dp(r) / B2
        C = 4 * r * r * a2 * a2 / B2
        AP = gam * p(r)
        H = S2 * self.xi**2

        def test(lam):
            T = H + lam
            V = G + C * AP * lam / (AP * T + lam * B2)
            val = (T + V) @ self.G + T @ self.Gp
            band = np.zeros(self.shape)
            np.add.at(band, self.ind, val)
            try:
                cholesky_banded(band[:, :-1], lower=True, check_finite=False)
                return True
            except np.linalg.LinAlgError:
                return False

        lo, hi = 1.0e-13, 0.01
        if test(lo):
            return 0.0
        assert test(hi)
        for _ in range(42):
            mid = 0.5 * (lo + hi)
            if test(mid):
                hi = mid
            else:
                lo = mid
        return np.sqrt((lo + hi) * 0.5)


def run():
    (Path(__file__).resolve().parent / "results/m3").mkdir(parents=True, exist_ok=True)
    out = []
    for L, nr, d in [(20, 50, 3), (32, 80, 4), (40, 128, 5), (60, 320, 5)]:
        solver = Local(L, nr, d)
        sol = minimize_scalar(
            lambda t: -solver.solve(t),
            bounds=(0.25001, 0.450154),
            method="bounded",
            options={"xatol": 1.0e-8},
        )
        r = sol.x
        val = dict(
            L=L,
            nr=nr,
            d=d,
            r_s=r,
            q_s=float(q(r)),
            n_per_offset=1 / (q(r) - 2),
            growth=-sol.fun,
        )
        out.append(val)
        print(val, flush=True)
    rs = np.linspace(0.2502, 0.4102, 161)
    data = dict(convergence=out, r_s=rs.tolist(), growth=list(map(solver.solve, rs)))
    (Path(__file__).resolve().parent / "results/m3/linear_cross_local.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
