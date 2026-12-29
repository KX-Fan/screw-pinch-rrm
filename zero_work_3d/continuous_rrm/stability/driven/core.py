"""Feedback-controlled ideal exchanges in the actual helical M3D-C1 candidates.
Distances in a, fields in B*, pressures in B*^2/mu0. Angles in radians.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import eigh, null_space
from numpy.polynomial import chebyshev as T

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from run import build, plans, force, ell, g, s, E0
from iterate import au

L = ell**2
Y1, Y2, U = 0.025**2, 0.425**2, 0.74
K = 0.05885
DEG = (3, 5)


def weight(x):
    z = 1 - x * x
    return z**4, -8 * x * z**3, 8 * z**2 * (7 * x * x - 1)


def basis(x, n):
    w, d, dd = weight(x)
    I = np.eye(n + 1)
    v = T.chebvander(x, n)
    b = v[:, :-1] @ T.chebder(I)
    c = v[:, :-2] @ T.chebder(I, 2)
    return (
        w[:, None] * v,
        d[:, None] * v + w[:, None] * b,
        dd[:, None] * v + 2 * d[:, None] * b + w[:, None] * c,
    )


def evaluation(c, dt, dh, t, h):
    a, b, d = weight(t)
    u, v, z = weight(h)

    def poly(i, j):
        cc = T.chebder(T.chebder(c, i, axis=0), j, axis=1)
        return T.chebval2d(t, h, cc)

    f = poly(0, 0)
    if dt == 2:
        return u * (d * f + 2 * b * poly(1, 0) + a * poly(2, 0))
    if dh == 2:
        return a * (z * f + 2 * v * poly(0, 1) + u * poly(0, 2))
    if dt and dh:
        return b * v * f + a * v * poly(1, 0) + b * u * poly(0, 1) + a * u * poly(1, 1)
    if dt:
        return (b * f + a * poly(1, 0)) * u
    return (v * f + u * poly(0, 1)) * a


class Generator:
    """Scalar stream function on the square, including its first two derivatives."""

    def __init__(self, c):
        self.c = c
        self.cc = [
            [T.chebder(T.chebder(c, i, axis=0), j, axis=1) for j in range(3 - i)]
            for i in range(3)
        ]

    def partial(self, x, y, axis):
        # Newton evaluation with respect to x. Return derivative in y and mixed.
        a, b, _ = weight(x)
        u, v, _ = weight(y)
        f, fy, fx, fxy = [
            T.chebval2d(x, y, self.cc[i][j] if axis == 0 else self.cc[j][i].T)
            for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))
        ]
        return a * (v * f + u * fy), b * (v * f + u * fy) + a * (v * fx + u * fxy)

    def step(self, t, h, amp, deriv=True):
        # type 2 generator at half step, followed by adjoint half step
        a = amp / 2

        def solve(old, other, axis, fac):
            x = old
            for _ in range(12):
                slope, mix = self.partial(x, other, axis)
                f = x - old + fac * slope
                if np.max(abs(f)) < 1.5e-14:
                    return x, 1 + fac * mix
                x = x - f / (1 + fac * mix)
            raise ValueError("nonconverged Newton step")

        m, b = solve(t, h, 0, a)
        k = h + a * evaluation(self.c, 1, 0, m, h)
        H, d = solve(k, m, 1, -a)
        T1 = m - a * evaluation(self.c, 0, 1, m, H)
        assert max(abs(T1).max(), abs(H).max()) < 1.000000000001
        if not deriv:
            return T1, H
        # U=dt_mid/dt, V=dt_mid/dh, A=dh_mid/dt, B=dh_mid/dh
        u = 1 / b
        v = -a * evaluation(self.c, 0, 2, m, h) * u
        r = a * evaluation(self.c, 2, 0, m, h)
        z = r + a * evaluation(self.c, 2, 0, m, H)
        m21 = z * u / d
        m22 = (b + z * v) / d
        j = -a * evaluation(self.c, 0, 2, m, H)
        return T1, H, (d * u + j * m21, d * v + j * m22, m21, m22)

    def bound(self, n=192):
        # Uniform angle mesh in Chebyshev coordinates and Bernstein trig inequality
        x = np.cos(np.arange(n + 1) * np.pi / n)
        b = basis(x, self.c.shape[0] - 1)[1]
        d = basis(x, self.c.shape[1] - 1)[1]
        sup = abs(b @ self.c @ d.T).max()
        return sup / (1 - np.pi * (sum(self.c.shape) + 12) / (2 * n))


def product(A, B):
    a, b, c, d = A
    u, v, w, z = B
    return a * u + b * w, a * v + b * z, c * u + d * w, c * v + d * z


def chart(y, k):
    w1, w2 = -np.expm1(-k * np.array([Y1, Y2])) / k
    m = 0.5 * (w1 + w2)
    l = 0.5 * (w2 - w1)
    return (-np.expm1(-k * y) / k - m) / l, l * np.exp(k * y), m, l


def make_state(branch, mesh):
    c, S, M = build(plans[branch], mesh)
    base = force(c, S, M)
    a = c.last
    Y = a["Y"]
    q = (Y > Y1) & (Y < Y2) & (c.u[None, :] < U)
    edge = np.min(Y[(c.x[:, 0] == s)][:, c.u < U])
    assert edge > Y2 and np.all(c.core[q.nonzero()[0]])

    def half(v, odd=False):
        b = v[q]
        return np.concatenate([b, -b if odd else b])

    y = half(Y)
    v = half(np.broadcast_to(c.u, Y.shape), True)
    bz = half(a["bz"])
    p = half(a["p"])
    rho = half(a["rho"])
    dv = half(c.w * S) * 0.5
    py = c.dx(a["p"]) / S
    pv = au(a["p"]) - py * a["U"]
    fr, ft, fz = a["f"]
    Piy = -half(fr) / (2 * np.sqrt(y)) - L * bz**2 / 2
    Piv = -half(ft, True) * np.sqrt(y) / 2
    ty = (Piy - half(py) - L * bz**2 / 2) / ((1 + L * y) * bz)
    tv = (Piv - half(pv, True)) / ((1 + L * y) * bz)
    inp = (y, v, bz, p, rho, dv, half(py), half(pv, True), ty, tv)
    other = {key: float(a[key][~q].max()) for key in ["force", "grad"]}
    other.update(Jmin=1 / a["rho"][~q].max(), Jmax=1 / a["rho"][~q].min())
    base["r_edge"] = np.sqrt(edge)
    return State(inp, base, other)


class State:
    def __init__(self, inp, base, other, geo=None):
        self.inp, self.base, self.other = inp, base, other
        y, v, b, p, rho, dv, py, pv, by, bv = inp
        if geo is None:
            geo = (y, v, (1.0, 0.0, 0.0, 1.0), 0.0, 0.0, 0.0)
        Y, V, F, l, ly, lv = geo
        self.geo = geo
        self.y, self.v = Y, V
        self.j = j = np.exp(l)
        self.b = b / j
        self.p = p / j**g
        self.rho = rho / j
        self.dv = dv * j
        self.Pi = self.p + 0.5 * (1 + L * Y) * self.b**2

    def diagnostics(self):
        y, v, b, p, rho, dv, py, pv, by, bv = self.inp
        Y, V, F, l, ly, lv = self.geo
        A, B, C, D = F
        det = A * D - B * C

        def grad(a, b):
            return (D * a - C * b) / det, (-B * a + A * b) / det

        p1, p2 = grad((py - g * p * ly) / self.j**g, (pv - g * p * lv) / self.j**g)
        b1, b2 = grad((by - b * ly) / self.j, (bv - b * lv) / self.j)
        w = (1 + L * Y) * self.b
        P1 = p1 + w * b1 + 0.5 * L * self.b**2
        P2 = p2 + w * b2
        self.grads = P1, P2, b1, b2, p1, p2
        f2 = Y * (2 * P1 + L * self.b**2) ** 2 + (4 / Y + 0.25) * P2**2
        grad2 = 4 * Y * p1**2 + (4 / Y + 0.25) * p2**2

        def norm(z):
            return (self.dv * z).sum()

        return dict(
            f2=norm(f2),
            grad2=norm(grad2),
            peak=max(self.other["force"], np.sqrt(f2.max())),
            gradpeak=max(self.other["grad"], np.sqrt(grad2.max())),
            local_peak=np.sqrt(f2.max()),
            local_gradpeak=np.sqrt(grad2.max()),
            Jmin=min(self.other["Jmin"], 1 / self.rho.max()),
            Jmax=max(self.other["Jmax"], 1 / self.rho.min()),
            det_err=np.max(abs(det - self.j)),
            mass=np.max(abs(self.rho * det - rho)),
            entropy=np.max(abs(self.p / self.rho**g - p / rho**g)),
            axial=np.max(abs(det * self.b - b)),
            poloidal=np.max(abs(ell * (det * self.b - b))),
            volume=abs(np.sum(dv * np.expm1(l))),
            max_dR=np.max(abs(np.sqrt(Y) - np.sqrt(y))),
            max_du=np.max(abs(V - v)),
        )

    def modes(self, k=K, deg=DEG, full=False):
        """Compute the energy gradient, path Hessian and kinetic metric here."""
        # Current physical field, not a frozen matrix from the seed
        t, P, m, l = chart(self.y, k)
        h = self.v / U
        b2 = self.b**2
        r = 0.55 - L * self.y / 2
        C = L * (b2 - 1) / 2 - k * (self.Pi - r)
        D = (
            b2 * (k * k * (1 + L * self.y) - 2 * k * L) / 2
            + (g - 1) * self.p * k * k
            + k * k * r
            - k * L
        )
        a, b, d = basis(t, deg[0])
        x, z, w = basis(h, deg[1])

        def outer(A, B):
            return (A[:, :, None] * B[:, None, :]).reshape(len(A), -1)

        gh = outer(a, z)
        gt = outer(b, x)
        gth = outer(b, z)
        ghh = outer(a, w)

        def dot(a, b, w):
            return a.T @ (w[:, None] * b)

        V = self.dv * E0
        slope = gh.T @ (-V * C * P)
        H = (
            dot(gh, gh, V * (D + k * C) * P**2)
            + dot(gh, gth, V * C * P)
            - dot(gt, ghh, V * C * P)
        )
        H = (H + H.T) / 2
        I = dot(gh, gh, self.dv * self.rho * P**2 / (4 * self.y)) + dot(
            gt, gt, self.dv * self.rho * self.y * U**2 / 4
        )
        # Normalize inertia by a fixed full-column reference
        I = (I + I.T) / 2
        N = (
            null_space(slope[None, :])
            if np.linalg.norm(slope) > 1e-12
            else np.eye(len(slope))
        )
        ev, q = eigh(N.T @ H @ N, N.T @ I @ N)
        if full:
            return slope, H, I, ev, N @ q

        def probe(z):
            G = Generator(z.reshape(deg[0] + 1, deg[1] + 1))
            z = z / G.bound()
            return dict(
                c=z.reshape(G.c.shape).tolist(),
                k=k,
                wp=z @ slope,
                wpp=z @ H @ z,
                inertia=z @ I @ z,
                lam=(z @ H @ z) / (z @ I @ z) / E0,
                negative=int(np.sum(ev < 0)),
            )

        return probe(N @ q[:, 0]), probe(-np.linalg.solve(I, slope))

    def apply(self, mode, amp, short=False):
        k = mode["k"]
        Y, V, F, logj, ly, lv = self.geo
        t, P, m, l = chart(Y, k)
        res = Generator(np.array(mode["c"])).step(t, V / U, amp, not short)
        T1, H = res[:2]
        dy = -np.log1p(-k * P * (T1 - t)) / k
        Y1 = Y + dy
        dl = k * dy
        dm = 0.5 * self.b**2 * ((1 + L * Y) * np.expm1(-dl) + L * dy * np.exp(-dl))
        dt = self.p * np.expm1((1 - g) * dl) / (g - 1)
        correction = (0.55 - L * Y / 2) * np.expm1(dl) - L * dy * np.exp(dl) / 2

        def inte(a):
            return E0 * np.sum(self.dv * a)

        e = dict(
            magnetic=inte(dm),
            internal=inte(dt),
            null=inte(correction),
            dW=inte(dm + dt + correction),
        )
        if short:
            return e
        a, b, c, d = res[2]
        j = np.exp(dl)
        M = (a * j, b * P * j / U, c * U / P, d)
        F1 = product(M, F)
        geo = Y1, U * H, F1, logj + dl, ly + k * (F1[0] - F[0]), lv + k * (F1[1] - F[1])
        return State(self.inp, self.base, self.other, geo), e
