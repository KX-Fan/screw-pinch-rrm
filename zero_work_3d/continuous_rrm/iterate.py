"""Smooth tube restacking and pressure relaxation in a helical equilibrium chart."""
import numpy as np
import json, sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from c_chart import Chart, OUT, om, p0, g, E0, W0, hq


def load():
    return json.loads((OUT / "extended_72.json").read_text())


from m3_core import F, s, finv, b as bz0
from scipy.special import roots_jacobi
from scipy.fft import dct, idct, dst, idst

from numpy.polynomial.legendre import legvander, Legendre

fs = F(s)
ell = 0.25


def avg(v):
    return v.mean(axis=1, keepdims=True)


def maxabs(v):
    return float(np.max(np.abs(v)))


def inte(A):
    P = A.shape[1]
    return idst(
        np.column_stack([dct(A, axis=1)[:, 1:] / np.arange(1, P), np.zeros(len(A))]),
        axis=1,
    )


def au(v):
    P = v.shape[1]
    return idst(
        np.column_stack([-dct(v, axis=-1)[:, 1:] * np.arange(1, P), np.zeros(len(v))]),
        axis=-1,
    )


def ua(v):
    P = v.shape[1]
    return idct(
        np.column_stack([np.zeros(len(v)), dst(v, axis=-1)[:, :-1] * np.arange(1, P)]),
        axis=-1,
    )


class Grid:
    def __init__(self, N=10, P=384, source=None, scale=1.0, split=1):
        a = source if source is not None else load()
        self.c = c = Chart(a)
        c.f.c[:, 1:] *= scale
        self.P = P
        self.N = N
        width = (c.delta / 2.5) ** (1 / 3)
        extra = (0.25 + width * 2.0 ** np.arange(-3.0, 4.0)) ** 2
        knots = np.unique(np.r_[c.kn, extra, np.linspace(c.kn[-1], 1.0, 9)])
        if split > 1:
            cuts = np.full(len(knots) - 1, split)
            if split >= 3:
                cuts[knots[:-1] < 0.064] = split + 1
            knots = np.r_[
                np.concatenate(
                    [
                        np.linspace(a, b, k, endpoint=False)
                        for a, b, k in zip(knots, knots[1:], cuts)
                    ]
                ),
                knots[-1],
            ]
        self.kn = knots
        z = np.r_[-1, roots_jacobi(N - 2, 1.0, 1.0)[0], 1.0]
        self.z = z
        w = 2 / (N * (N - 1) * Legendre.basis(N - 1)(z) ** 2)
        self.half = np.diff(knots)[:, None] / 2
        self.x = x = (knots[:-1, None] + self.half * (1 + z)).reshape(-1, 1)
        x[::N, 0] = knots[:-1]
        x[N - 1 :: N, 0] = knots[1:]
        self.wx = self.half.reshape(-1, 1, 1) * w.reshape(1, -1, 1)
        self.w = self.wx.reshape(-1, 1) / P
        V = legvander(z, N - 1)
        self.D = np.column_stack(
            [Legendre.basis(i).deriv()(z) for i in range(N)]
        ) @ np.linalg.inv(V)
        self.I = np.column_stack(
            [Legendre.basis(i).integ(lbnd=-1)(z) for i in range(N)]
        ) @ np.linalg.inv(V)
        self.I[0] = 0
        self.I[-1] = w
        self.u = u = np.pi * (np.arange(P) + 0.5) / P
        d = c.chart(x, u, False)
        self.X, self.S, self.U, self.b, self.h, self.M, self.T = [
            d[k] for k in ("X", "S", "U", "b", "h", "M", "T")
        ]
        self.o = om(x)
        self.ax = x[0, 0]
        self.core = x[:, 0] <= s
        self.sub = (x[:, 0] < s) & (x[:, 0] > self.ax)
        self.fl = F(x[self.sub]) / fs
        self.chi = self.u + inte(self.M[self.sub])
        self.E = E0
        self.pi_axis = float(
            p0(x[0, 0]) + 0.5 * self.b[0, 0] ** 2 * (1 + self.ax * ell**2)
        )
        self.wb = float(F(self.ax) / fs)
        assert c.m == 2 and np.any(x == s)

    def dx(self, v):
        n = v.shape[1]
        a = self.D @ v.reshape(-1, self.N, n)
        return (a / self.half[:, None, :]).reshape(-1, n)

    def integral(self, v):
        n = v.shape[1]
        y = (self.I @ v.reshape(-1, self.N, n)) * self.half[:, None, :]
        s = y[:, -1, :].cumsum(0)
        y[1:] += s[:-1, None, :]
        return y.reshape(-1, n)

    def intx(self, v):
        return ((self.w * self.P) * v).sum(0, keepdims=True)

    def restack(self, seq):
        """Compose flux-preserving maps in the q=2 core, leaving Eulerian B fixed."""
        w, v = self.fl, self.chi
        # action = (radial power d, ((cos amplitude, harmonic), ...)).
        for radial, terms in reversed(seq):
            assert radial in (0, 1, 2)
            # Inverse canonical map on the cylinder of field-line labels.
            z = (w - self.wb) / (1 - self.wb)
            f = (4 * z * (1 - z)) ** 3 * (1 - self.wb)
            fp = 192 * (z * (1 - z)) ** 2 * (1 - 2 * z)
            if radial:
                y = 2 * z - 1
                fp = fp * y**radial + f * 2 * radial * y ** (radial - 1) / (
                    1 - self.wb
                )
                f = f * y**radial
            assert (
                sum(abs(z[0]) for z in terms)
                * (3.435 if not radial else (2.01 if radial == 1 else 1.10))
                < 0.94
            )

            def dh(x):
                return sum(A * np.cos(K * x) for A, K in terms)

            def h(x):
                return sum((A / K) * np.sin(K * x) for A, K in terms)

            phi = v + 0.0
            for _ in range(9):
                phi -= (phi - v + fp * h(phi)) / (1 + fp * dh(phi))
            assert maxabs(phi - v + fp * h(phi)) < 5.0e-10
            w = w + f * dh(phi)
            v = phi
        self.w_source = w
        self.v_source = v
        self.labels = self.x + np.zeros_like(self.M)
        self.labels[self.sub] = finv(w * fs)
        self.srcB = self.b + np.zeros_like(self.M)
        self.srcB[self.sub] = bz0(self.labels[self.sub])
        self.K = p0(self.labels)
        self.factor = self.b / self.srcB

    def init(self, seq=()):
        self.restack(seq)
        return self.S.copy(), self.M.copy()

    def geometry(self, S):
        Y = self.X + self.integral(S - self.S)
        U = self.U + au(Y - self.X)
        return Y, U

    def prim(self, S, M):
        T = self.T + (M - self.M)
        A = self.b * (self.h + ell * T)
        L = self.b * self.h
        B = self.b * T
        Q = self.K * (M * self.factor) ** g
        return A, L, B, Q, T

    def vals(self, S, M):
        Y, U = self.geometry(S)
        A, L, B, Q, T = self.prim(S, M)
        R = np.sqrt(Y)
        bz = B / S
        bt = R * A / S
        br = L * U / (R * S)
        p = Q / S**g
        rho = M * self.factor / S
        Pi = p + 0.5 * (bt * bt + bz * bz + br * br)
        return Y, U, R, br, bt, bz, p, rho, Pi

    def radial(self, S, M):
        Y, U, R, br, bt, bz, p, rho, Pi = self.vals(S, M)
        qX = S * (bt * bt - br * br) / (2 * Y)
        qU = br * self.b * self.h / R
        p1 = -qX + ua(qU)
        desired = self.pi_axis + self.integral(p1)
        return Pi, desired, 2 * (Pi - p) + g * p

    def energy(self, S, M):
        Y, U, R, br, bt, bz, p, rho, Pi = self.vals(S, M)
        x, b, w = self.x, self.b, self.w
        e = (
            np.array(
                [
                    np.sum(w * y)
                    for y in [
                        0.5 * S * br**2,
                        0.5 * (S * bt**2 - x * b * b * self.o**2),
                        0.5 * (S * bz**2 - b * b),
                        (S * p - p0(x)) / (g - 1),
                    ]
                ]
            )
            * self.E
        )
        return -e.sum(), e

    def diag(self, S, M):
        """Independent curl(B) cross B minus grad(p), in Eulerian cylindrical components."""
        Y, U, R, br, bt, bz, p, rho, Pi = self.vals(S, M)
        x, b, w = self.x, self.b, self.w

        def der(q, odd=False):
            qx = self.dx(q)
            return 2 * R * qx / S, (ua(q) if odd else au(q)) - qx * U / S

        ar, at = der(br, True)
        tr, tt = der(bt)
        zr, zt = der(bz)
        pr, pt = der(p)
        cr, ct, cz = 2 * zt / R + 0.5 * tt, -0.5 * at - zr, tr + bt / R - 2 * at / R
        f = np.array(
            [
                ct * bz - cz * bt - pr,
                cz * br - cr * bz - 2 * pt / R,
                cr * bt - ct * br + 0.5 * pt,
            ]
        )
        ff = np.sum(f * f, axis=0)
        gg = pr**2 + (4 / Y + 0.25) * pt**2
        self.last = dict(
            Y=Y,
            U=U,
            R=R,
            br=br,
            bt=bt,
            bz=bz,
            p=p,
            rho=rho,
            Pi=Pi,
            force=np.sqrt(ff),
            grad=np.sqrt(gg),
        )
        rms = lambda v: float(np.sqrt((w * S * v).sum()))
        i, j = np.unravel_index(ff.argmax(), ff.shape)
        l, es = self.energy(S, M)
        ret = dict(
            release=l,
            components=es.tolist(),
            force=rms(ff),
            peak=float(np.sqrt(ff.max())),
            gradp=rms(gg),
            relative=rms(ff) / rms(gg),
            peak_x=float(x[i, 0]),
            peak_r=float(R[i, j]),
            peak_u=float(self.u[j]),
            gradpeak=float(np.sqrt(gg.max())),
            Jmin=1 / rho.max(),
            Jmax=1 / rho.min(),
            Smin=S.min(),
            Mmin=M.min(),
            flux=max(maxabs(avg(S * bz) - b), maxabs(avg(S * bt / R) - b * self.o)),
            wall=maxabs(Y[-1] - 1),
            vol=np.sum(w * S) + self.ax,
            div=maxabs(ar + br / R + 2 * tt / R - 0.5 * zt),
            div_rms=rms((ar + br / R + 2 * tt / R - 0.5 * zt) ** 2),
            bdotp=rms((br * pr + (2 * bt / R - 0.5 * bz) * pt) ** 2),
            mass=np.sum(w * S * rho) + self.ax - 1,
            entropy=maxabs(p / rho**g - self.K),
            core_force=rms(ff * self.core[:, None]),
            angle=maxabs(avg(M) - 1),
            peakJ=maxabs(np.sqrt(cr**2 + ct**2 + cz**2)),
        )
        return ret
