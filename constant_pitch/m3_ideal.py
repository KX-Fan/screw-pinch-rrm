"""Ideal helical, nested material surfaces. The input field is evaluated by radial balance."""
from pathlib import Path
import json, numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.optimize import minimize
import highq_map as hq

root = Path(__file__).resolve().parent / "results" / "m3"
root.mkdir(exist_ok=True, parents=True)
g = 5 / 3


def p0(x):
    return 0.05 * (1 - x) ** 8


def om(x):
    return 0.25 / (1 + 10 * np.maximum(np.sqrt(x) - 0.25, 0.0) ** 3)


def total(x, Y):
    return -(Y - p0(x)) * om(x) ** 2 / (1 + x * om(x) ** 2)


sol = solve_ivp(
    total,
    (0.0, 1.0),
    [0.55],
    rtol=3e-14,
    atol=1.0e-15,
    method="DOP853",
    dense_output=True,
    max_step=0.003,
)


def b2(x):
    return 2 * (sol.sol(x.ravel())[0].reshape(x.shape) - p0(x)) / (1 + x * om(x) ** 2)


W0 = 0.54290601089649
E0 = np.pi * 1.0e7


def knots(m, n, N=40, lo=1e-6, hi=0.64):
    xs = np.r_[
        np.geomspace(lo, 0.03, 10),
        np.linspace(0.03, 0.30, N),
        np.geomspace(0.3, hi, 13),
        0.0625,
    ]
    if m / n > 2:
        x0 = (0.25 + ((m / n - 2) / 20) ** (1 / 3)) ** 2
        xs = np.r_[
            xs,
            x0,
            x0
            + np.r_[-1, 1][:, None].ravel().repeat(8)
            * np.tile(np.geomspace(0.00002, 0.02, 8), 2),
        ]
    xs = np.sort(np.r_[xs[(xs > lo) & (xs < hi)], lo, hi])
    return xs[np.r_[np.diff(xs) > 5e-9, True]]


class Shape(hq.Problem):
    def __init__(self, kn, m, n, L=4, N=6, P=32, delta=1.0e-4, k=5):
        self.kn, self.k, self.N, self.L, self.P = kn, k, N, L, P
        self.m, self.n, self.delta = m, n, delta
        self.B = hq.basis(kn, k)
        extra = []
        if m / n > 2:
            x0 = (0.25 + ((m / n - 2) / 20) ** (1 / 3)) ** 2
            width = delta / abs((om(x0 + 0.00001) - om(x0 - 0.00001)) / 0.00002)
            for sign in [-1, 1]:
                extra.extend(x0 + sign * width * 2.0 ** np.arange(8))
        if m / n == 2:
            width = (delta / 2.5) ** (1 / 3)
            extra = (0.25 + width * 2.0 ** np.arange(-2.0, 4.0)) ** 2
        r, w = hq.rule(
            np.unique(np.r_[kn, [x for x in extra if kn[0] < x < kn[-1]]]), N
        )
        self.reset(r, w)

    def reset(self, r, w):
        L, P = self.L, self.P
        self.r, self.w = r[:, None], w[:, None]
        self.F, self.A = self.B(r), self.B(r, nu=1)
        self.om, self.p, self.b = om(self.r), p0(self.r), b2(self.r)
        self.lp = np.arange(L + 1)[:, None]
        u = np.pi * (np.arange(P) + 0.5) / P
        self.C = np.cos(self.lp * u)
        self.U = -self.lp * np.sin(self.lp * u)
        self.l = self.n / (2 * self.m)
        self.h = self.om - self.l
        self.d = self.m * self.h
        self.beta = self.delta**2 / (self.delta**2 + self.h**2)

    def hessian(self, m, n):
        l, h, x, F, A = self.l, self.h, self.r, self.F, self.A
        I = 1 / (1 + l * l * x)
        wt = self.w * self.b
        H = (
            F.T @ ((wt * ((m * h) ** 2 / (4 * x) - l * l * self.om**2 * I)) * F)
            + A.T @ ((wt * h * h * x * I) * A)
            + F.T @ ((wt * (l * l * (1 + l * self.om * x) ** 2 - h * h) * I**2) * A)
        )
        return 0.5 * (H + H.T)

    def cost(self, b, audit=False, penalty=1.0e-9, margin=0.045):
        x, w, p, F, A, l, h, d, beta, bb = (
            self.r,
            self.w,
            self.p,
            self.F,
            self.A,
            self.l,
            self.h,
            self.d,
            self.beta,
            self.b,
        )
        av = lambda z: z.mean(1, keepdims=True)
        X = x + (F @ b) @ self.C
        S = 1 + (A @ b) @ self.C
        U = (F @ b) @ self.U
        if S.min() <= 0 or X.min() <= 0:
            return 0.1, np.zeros_like(b)
        j = av(S)
        D = 1 + l * l * X
        norm = av(S / D)
        C = (1 + l * h * av(X / D)) / norm
        T = (C * S - l * h * X) / D
        M = (1 - beta) * S / j + beta * T
        if M.min() <= 0:
            return 0.1, np.zeros_like(b)
        rho = M / S
        ph = p * rho**g
        tor = h + l * T
        mag = 0.5 * bb * ((d * U) ** 2 / (4 * X) + T * T + X * tor**2) / S
        dM = av(mag) - 0.5 * bb * (1 + x * self.om**2)
        dU = (av(S * ph) - p) / (g - 1)
        W = np.sum(w * (dM + dU))
        if audit:
            return locals()
        A0 = g / (g - 1) * p * rho ** (g - 1)
        corr = beta * (A0 - av(A0 * S / D) / norm) / D
        mX = bb * (tor**2 - (d * U / (2 * X)) ** 2) / (2 * S) - corr * (
            l * h + l * l * T
        )
        mS = -mag / S - ph + corr * C + (1 - beta) / j * (A0 - av(A0 * S / j))
        mU = bb * d * d * U / (4 * X * S)
        gap = np.minimum(S - margin, 0.0)
        W += 0.06 * np.sum(w * av(gap**2)) + penalty * np.sum(
            w * av(S - 1 - np.log(S))
        )
        mS += 0.12 * gap + penalty * (1 - 1 / S)
        grad = (
            F.T @ ((w * mX) @ self.C.T + (w * mU) @ self.U.T)
            + A.T @ ((w * mS) @ self.C.T)
        ) / self.P
        return W, grad

    def fit(self, b0=None, Nit=350, penalty=1.0e-9, margin=0.045, floor=2.0e-6):
        m, n = self.m, self.n
        G = self.A.T @ (self.w * self.A)

        def inv(H):
            v, z = eigh(H, G)
            return z / np.sqrt(abs(v) + floor)

        P = np.stack(
            [inv(self.A.T @ ((self.w * (self.b + g * self.p)) * self.A))]
            + [inv(0.5 * self.hessian(i * m, i * n)) for i in range(1, self.L + 1)]
        )
        if b0 is None:
            v, a = self.trial(m, n)
            print("trial", m, n, v, flush=True)
            b0 = np.zeros_like(self.F[0])[:, None] * self.lp.T
            b0[:, 1] = a * 0.62
        z0 = np.array([np.linalg.solve(J, b) for J, b in zip(P, b0.T)]).ravel()
        expand = lambda z: np.einsum("lij,lj->il", P, z.reshape(len(P), -1))

        def fun(z):
            W, gr = self.cost(expand(z), False, penalty, margin)
            return W * 1.0e4, np.einsum("lij,il->lj", P, gr).ravel() * 1.0e4

        res = minimize(
            fun,
            z0,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=Nit, maxcor=28, gtol=2e-9, ftol=2e-15, maxls=100),
        )
        b = expand(res.x)
        e = self.cost(b, True)
        print(
            m,
            n,
            self.L,
            self.delta,
            res.nit,
            res.message[:12],
            e["W"],
            np.max(abs(res.jac)),
            e["S"].min(),
            e["M"].min(),
            np.max(abs(np.sqrt(e["X"]) - np.sqrt(self.r))),
            flush=True,
        )
        return b

    def save(self, b, name):
        info = hq.lower(self, b, P=2048, sub=20)
        info.update(j_mean_lower=info.pop("J_lower"), j_mean_upper=info.pop("J_upper"))
        f = self.cost(b, True)
        data = dict(
            m=self.m,
            n=self.n,
            L=self.L,
            k=self.k,
            delta=self.delta,
            kn=self.kn.tolist(),
            coefficients=b.tolist(),
            guard=info,
            release=-f["W"],
            magnetic_drop=-np.sum(self.w * f["dM"]),
            thermal_drop=-np.sum(self.w * f["dU"]),
        )
        (root / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
        print(name, info, flush=True)
        return data


def read(name):
    return json.loads((root / (name + ".json")).read_text())


def refit(
    prev, L, P, delta, Nit=500, N=6, margin=0.025, penalty=1.0e-10, floor=1.0e-6, tag=""
):
    a = read(prev)
    q = Shape(np.array(a["kn"]), a["m"], a["n"], L=L, N=N, P=P, delta=delta)
    z = np.pad(a["coefficients"], ((0, 0), (0, L - a["L"])))
    b = q.fit(z, Nit, penalty=penalty, margin=margin, floor=floor)
    return q.save(b, tag or prev + "b")


def first(m, n, delta=1.0e-4):
    kn = knots(m, n)
    q = Shape(kn, m, n, delta=delta)
    b = q.fit(Nit=320)
    return q.save(b, "star_%d_%d" % (m, n))


def star_fit():
    kn = knots(2, 1, N=25, lo=1e-5)
    b = None
    for L, P, N, pen, ma, Nit in [
        (4, 36, 7, 5.0e-7, 0.15, 400),
        (4, 36, 7, 1.0e-7, 0.1, 400),
        (4, 36, 7, 1.0e-8, 0.06, 400),
        (8, 66, 8, 5.0e-9, 0.07, 1200),
        (12, 100, 8, 2.0e-9, 0.06, 1500),
        (18, 144, 9, 2.0e-9, 0.055, 1500),
    ]:
        if b is not None:
            b = np.pad(b, ((0, 0), (0, L + 1 - b.shape[1])))
        q = Shape(kn, 2, 1, L=L, N=N, P=P, delta=1e-4)
        b = q.fit(b, Nit=Nit, floor=3e-5, penalty=pen, margin=ma)
        guard = hq.lower(q, b, P=2048, sub=20)
        if guard["S_lower"] < 0.009:
            b[:, 1:] *= (guard["J_lower"] - 0.010) / (
                guard["J_lower"] - guard["S_lower"]
            )
        saved = q.save(b, "star21_L%d" % L)
        print(
            saved["release"], saved["magnetic_drop"], saved["thermal_drop"], flush=True
        )


def independent(a, N, P):
    """Independent equilibrium, dense quadrature, and direct Cauchy reconstruction."""
    import m3_audit as init
    from scipy.interpolate import BSpline

    kn = np.array(a["kn"])
    k = a["k"]
    B = hq.basis(kn, k)
    b = np.array(a["coefficients"])
    spl = BSpline(B.t, B.c @ b, k)
    m, n, L, delta = a["m"], a["n"], a["L"], a["delta"]
    l = n / (2 * m)
    assert l == 0.25
    dx = (delta / 2.5) ** (1 / 3)
    extra = (0.25 + dx * 2.0 ** np.arange(-4, 4)) ** 2
    x, w = hq.rule(np.unique(np.r_[kn, extra[(extra > kn[0]) & (extra < kn[-1])]]), N)
    X0 = x[:, None]
    rz = np.sqrt(X0)
    hr = init.total_equilibrium(0.003)
    bt, bz = init.fields(rz.ravel(), hr)
    bz = bz[:, None]
    bt = bt[:, None]
    omega = 1 / (2 * init.q(rz))
    h = omega - l
    f = spl(x)
    df = spl(x, 1)
    ddf = spl(x, 2)
    lp = np.arange(L + 1)[None, :]
    av = lambda z: z.mean(axis=1, keepdims=True)
    # Half-shift-free rule with endpoint weights: use twice P nodes in a period.
    u = np.arange(2 * P) * np.pi / P
    ca = np.cos(lp.T * u)
    su = -lp.T * np.sin(lp.T * u)
    mn = dict(S=1.0, M=1.0, J=1.0, X=1.0)
    mx = dict(
        S=1.0,
        M=1.0,
        J=1.0,
        dr=0.0,
        Br=0.0,
        err_mass=0.0,
        err_flux=0.0,
        err_period=0.0,
        err_entropy=0.0,
        err_period_t=0.0,
        force_max=0.0,
    )
    integrals = dict(
        dMag=0.0, dInt=0.0, dW=0.0, force2=0.0, grad_p2=0.0, volume_diff=0.0
    )
    for start in range(0, len(x), 60):
        sl = slice(start, start + 60)
        xv, wt, z0, t0 = X0[sl], w[sl, None], bz[sl], bt[sl]
        X = xv + f[sl] @ ca
        S = 1 + df[sl] @ ca
        U = f[sl] @ su
        pp = init.p(np.sqrt(xv))
        hv = h[sl]

        def profile(x, X, S, U, hv, z0, C=None, j=None):
            p = 0.05 * (1 - x) ** 8
            delta2 = delta * delta
            D = 1 + l * l * X
            if C is None:
                C = (1 + l * hv * av(X / D)) / av(S / D)
            if j is None:
                j = av(S)
            T = (C * S - l * hv * X) / D
            M = (hv * hv * (S / j) + delta2 * T) / (hv * hv + delta2)
            du = m * hv / M
            tu = hv * (T - S / j) / (m * (hv**2 + delta2))
            J = S / M
            dZ = 1 + tu * du
            dtheta = du / m + l * dZ
            R = np.sqrt(X)
            return (
                (
                    z0 * U * du / (2 * R * J),
                    z0 * R * dtheta / J,
                    z0 * dZ / J,
                    p / J**g,
                ),
                C,
                j,
                M,
                tu,
                J,
            )

        fields, C, j, M, tu, J = profile(xv, X, S, U, hv, z0)
        R = np.sqrt(X)
        Br, Bt, Bz, ph = fields
        rho = 1 / J
        bu = m * (Bt / R - l * Bz)
        bx = (2 * R * Br - U * bu) / S
        bzz = Bz - tu * bu
        xder = -init.dq(np.sqrt(xv)) / (4 * np.sqrt(xv) * init.q(np.sqrt(xv)) ** 2)
        zder = (
            -0.5 * (t0**2 / xv)
            + 0.4 * (1 - xv) ** 7
            - 0.5 * z0**2 * (omega[sl] ** 2 + 2 * xv * omega[sl] * xder)
        ) / (z0 * (1 + xv * omega[sl] ** 2))
        eps = 1e-24j
        Sx = ddf[sl] @ ca
        Su = df[sl] @ su
        Uu = -(f[sl] * lp**2) @ ca
        dxv = [
            v.imag / eps.imag
            for v in profile(
                xv + eps,
                X + eps * S,
                S + eps * Sx,
                U + eps * Su,
                hv + eps * xder,
                z0 + eps * zder,
            )[0]
        ]
        duv = [
            v.imag / eps.imag
            for v in profile(xv, X + eps * U, S + eps * Su, U + eps * Uu, hv, z0, C, j)[
                0
            ]
        ]
        radial = lambda i: 2 * R * dxv[i] / S
        angular = lambda i: duv[i] - U * dxv[i] / S
        th = lambda i: m * angular(i) / R
        zz = lambda i: -m * l * angular(i)
        jr, jt, jz = th(2) - zz(1), zz(0) - radial(2), radial(1) + Bt / R - th(0)
        Fr, Ft, Fz = (
            jt * Bz - jz * Bt - radial(3),
            jz * Br - jr * Bz - th(3),
            jr * Bt - jt * Br - zz(3),
        )
        force2 = Fr * Fr + Ft * Ft + Fz * Fz
        gradp2 = radial(3) ** 2 + th(3) ** 2 + zz(3) ** 2
        for key, val in dict(J=J.min(), M=M.min(), S=S.min(), X=X.min()).items():
            mn[key] = min(mn[key], val)
        for key, val in dict(
            J=J.max(),
            M=M.max(),
            S=S.max(),
            dr=abs(R - np.sqrt(xv)).max(),
            Br=abs(Br).max(),
            err_mass=abs(J * rho - 1).max(),
            err_entropy=abs(ph / rho**g - pp).max(),
            err_period=abs(av(M) - 1).max(),
            err_period_t=abs(av(tu)).max(),
            force_max=np.sqrt(force2.max()),
            err_flux=max(
                abs(S * bx).max(),
                abs(S * bu - m * hv * z0).max(),
                abs(S * bzz - M * z0).max(),
            ),
        ).items():
            mx[key] = max(mx[key], val)
        integ = lambda a: np.sum(wt * av(a))
        dm = 0.5 * (S * (Br * Br + Bt * Bt + Bz * Bz) - (t0 * t0 + z0 * z0))
        dh = (S * ph - pp) / (g - 1)
        for key, val in dict(
            dW=dm + dh,
            dInt=dh,
            dMag=dm,
            force2=S * force2,
            grad_p2=S * gradp2,
            volume_diff=S - 1,
        ).items():
            integrals[key] += float(integ(val))
    w0 = init.scalars(hr, 104)["w"]
    for lo, hi in [(0, kn[0]), (kn[-1], 1)]:
        xr, wr = hq.rule(np.array([lo, hi]), 40)
        integrals["grad_p2"] += wr @ (init.dp(np.sqrt(xr)) ** 2)
    return dict(
        N=N,
        P=P,
        minimum=mn,
        maximum=mx,
        integrals=integrals,
        release=-integrals["dW"],
        fraction_pct=-100 * integrals["dW"] / w0,
        release_J=-integrals["dW"] * init.Eunit,
        W0=w0,
        W=w0 + integrals["dW"],
        force_rms=np.sqrt(integrals["force2"]),
        grad_p_rms=np.sqrt(integrals["grad_p2"]),
    )


def verify_star(L):
    name = ("star21_L%d" % L) if isinstance(L, int) else L
    a = read(name)
    gd = a["guard"]
    assert a.get("enthalpy", 0.0) == 0.0
    jmin = gd.pop("j_mean_lower", gd.pop("J_lower", 0))
    jmax = gd.pop("j_mean_upper", gd.pop("J_upper", 0))
    gd.update(j_mean_lower=jmin, j_mean_upper=jmax)
    smin = gd["S_lower"]
    xmax = a["kn"][-1]
    l = a["n"] / (2 * a["m"])
    assert smin > 0 and jmin > 0 and l == 0.25
    Dmax = 1 + xmax * l * l
    rmin = (1 - l * l * xmax) / (Dmax * jmax)
    rmax = Dmax / jmin + l * a["delta"] * xmax / (2 * smin)
    gd.update(J_lower=1 / rmax, J_upper=1 / rmin, M_lower=smin * rmin)
    rows = [independent(a, N, P) for N, P in [(10, 120), (18, 260), (28, 512)]]
    for row in rows:
        print(
            "audit",
            L,
            row["N"],
            row["release"],
            row["release_J"],
            row["force_rms"],
            row["minimum"]["J"],
            row["maximum"]["J"],
            flush=True,
        )
    assert abs(rows[-1]["release"] - rows[-2]["release"]) < 2.0e-11
    assert (
        max(v for k, v in rows[-1]["maximum"].items() if k.startswith("err")) < 1.0e-9
    )
    a.update(
        release=rows[-1]["release"],
        magnetic_drop=-rows[-1]["integrals"]["dMag"],
        thermal_drop=-rows[-1]["integrals"]["dInt"],
        audit=rows,
    )
    (root / (name + "_checked.json")).write_text(
        json.dumps(a, indent=2, allow_nan=False) + "\n"
    )
    return a


def extend(a, L, P, N, margin, penalty, delta, Nit):
    b = np.pad(a["coefficients"], ((0, 0), (0, L - a["L"])))
    q = Shape(np.array(a["kn"]), 2, 1, L=L, N=N, P=P, delta=delta)
    b = q.fit(b, Nit=Nit, floor=3.0e-5, penalty=penalty, margin=margin)
    guard = hq.lower(q, b, P=2048, sub=20)
    if guard["S_lower"] < 0.01:
        b[:, 1:] *= (guard["J_lower"] - 0.010) / (guard["J_lower"] - guard["S_lower"])
    saved = q.save(b, "star21_L%d" % L)
    return verify_star(L)


def high():
    a = read("star21_L18")
    for L in [28, 40]:
        a = extend(a, L, 8 * L, 9, 0.045, 1e-9, 1e-4, 1500)


def fine():
    a = read("star21_L40")
    for L, N, P, margin in [(40, 11, 460, 0.054), (52, 10, 540, 0.055)]:
        b = np.pad(a["coefficients"], ((0, 0), (0, L - a["L"])))
        q = Shape(np.array(a["kn"]), 2, 1, L=L, N=N, P=P, delta=1e-5)
        b = q.fit(b, Nit=1200, floor=4.0e-5, penalty=1.0e-9, margin=margin)
        guard = hq.lower(q, b, P=2048, sub=20)
        if guard["S_lower"] < 0.009:
            b[:, 1:] *= (guard["J_lower"] - 0.010) / (
                guard["J_lower"] - guard["S_lower"]
            )
        a = q.save(b, "star21_fine%d" % L)
        print("release", -q.cost(b, True)["W"] * E0, flush=True)


if __name__ == "__main__":
    star_fit()
    for L in (4, 8, 12, 18):
        verify_star(L)
    high()
    fine()
    for L in (40, 52):
        verify_star("star21_fine%d" % L)
