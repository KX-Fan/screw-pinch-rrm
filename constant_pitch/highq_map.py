"""Finite ideal helical deformations, disjoint pairs and force checks for the high-q pinch."""
from pathlib import Path
import argparse, json
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import roots_legendre
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize

root = Path(__file__).resolve().parent / "results" / "highq"
root.mkdir(exist_ok=True, parents=True)
g = 5 / 3
amp = 0.4
c = brentq(
    lambda c: c * c * 0.36 * (1 + 0.36 * c) - 4 * amp**2, 0.5, 2.0, xtol=1.0e-15
)


def omega(x):
    return amp / (1 + c * x)


def pressure(x):
    return 1 + (omega(x) ** 2 - omega(1) ** 2) / (2 * c)


def rule(kn, N):
    z, w = roots_legendre(N)
    return ((kn[1:] + kn[:-1])[:, None] / 2 + np.diff(kn)[:, None] * z / 2).ravel(), (
        np.diff(kn)[:, None] * w / 2
    ).ravel()


def basis(kn, k):
    breaks = np.r_[np.repeat(kn[0], k), kn, np.repeat(kn[-1], k)]
    I = np.eye(len(breaks) - k - 1)
    return BSpline(
        breaks, I[:, k : (-1 if kn[-1] == 1.0 else -k)], k, extrapolate=False
    )


class Problem:
    def __init__(self, kn, k=5, N=7, L=2, P=40):
        self.kn, self.k, self.N, self.L, self.P = kn, k, N, L, P
        self.B = basis(kn, k)
        r, w = rule(kn, N)
        self.r, self.w = r[:, None], w[:, None]
        self.F = self.B(r)
        self.A = self.B(r, nu=1)
        self.om = omega(self.r)
        self.p = pressure(self.r)
        self.lp = np.arange(L + 1)[:, None]
        arg = np.pi * (np.arange(P) + 0.5) / P
        self.C = np.cos(self.lp * arg)
        self.U = -self.lp * np.sin(self.lp * arg)
        self.G = self.F.T @ (self.w * self.F)

    def hessian(self, m, n):
        l = n / (2 * m)
        h = self.om - l
        x = self.r
        I = 1 / (1 + l**2 * x)
        t = 1 + l * self.om * x
        F, A = self.F, self.A
        H = (
            F.T @ ((self.w * ((m * h) ** 2 / (4 * x) - l * l * self.om**2 * I)) * F)
            + A.T @ ((self.w * h * h * x * I) * A)
            + F.T @ ((self.w * (l * l * t * t - h * h) * I**2) * A)
        )
        return (H + H.T) / 2

    def trial(self, m, n):
        H = self.hessian(m, n)
        v, a = eigh(H, self.A.T @ (self.w * self.A))
        amp = np.max(abs(self.A @ a), axis=0)
        iq = np.argmin(v / amp**2)
        return v[iq] / amp[iq] ** 2, a[:, iq] / amp[iq]


def knots(m, n, K=65, t=12, y=1e-5, lo=1e-6, hi=1.0):
    xr = (2 * amp * m / n - 1) / c
    s = (
        np.linspace(0.0001, 1, K + 1) ** 1.5
        if lo == 1e-6 and hi == 1
        else np.linspace(lo, hi, K + 1)
    )
    extra = xr + np.r_[0, np.geomspace(y, 0.1, t), -np.geomspace(y, 0.1, t)]
    return np.unique(np.r_[s, extra[(extra > s[0]) & (extra < hi)]])


def energy(q, m, n, b, delta=0.001, verify=False):
    l = n / (2 * m)
    h = q.om - l
    d = m * h
    beta = delta**2 / (delta**2 + h * h)
    av = lambda v: v.mean(1, keepdims=True)
    X = q.r + (q.F @ b) @ q.C
    S = 1 + (q.A @ b) @ q.C
    U = (q.F @ b) @ q.U
    if X.min() <= 0 or S.min() <= 0:
        return 1.0e-2, np.zeros_like(b)
    j = av(S)
    D = 1 + l * l * X
    C = (1 + l * h * av(X / D)) / av(S / D)
    Topt = (C * S - l * h * X) / D
    M = S / j
    T = Topt + beta * (M - Topt)
    tor = h + l * T
    mag = 0.5 * (d * d * U**2 / (4 * X) + T**2 + X * tor**2) / S
    deltaMag = av(mag) - 0.5 * (1 + q.r * q.om**2)
    deltaTherm = q.p * np.expm1((1 - g) * np.log(j)) / (g - 1)
    W = np.sum(q.w * (deltaMag + deltaTherm))
    mT = (D * T + l * h * X) / S
    common = (1 - beta) / D * (mT - av(mT * S / D) / av(S / D))
    mX = (tor**2 - (d * U / (2 * X)) ** 2) / (2 * S) - common * (l * h + l * l * Topt)
    mS = -mag / S + common * C + beta / j * (mT - av(mT * M)) - q.p * j**-g
    mU = d**2 * U / (4 * X * S)
    grad = (
        q.F.T @ (q.w * mX @ q.C.T + q.w * mU @ q.U.T) + q.A.T @ (q.w * mS @ q.C.T)
    ) / q.P
    if verify:
        return locals()
    gap = np.minimum(S - 0.065, 0)
    W += 0.01 * np.sum(q.w * gap**2) / q.P
    grad += 0.02 * q.A.T @ (q.w * gap @ q.C.T) / q.P
    W += 1.0e-8 * np.sum(q.w * (S - 1 - np.log(S))) / q.P
    grad += 1.0e-8 * q.A.T @ (q.w * (1 - 1 / S) @ q.C.T) / q.P
    return W, grad


def precondition(q, m, n):
    G = q.A.T @ (q.w * q.A)

    def root_inverse(H):
        v, b = eigh(H, G)
        return b / np.sqrt(abs(v) + 5e-6)

    H = q.A.T @ ((q.w * (g * q.p + 1 + q.r * q.om**2)) * q.A)
    return np.stack(
        [root_inverse(H)]
        + [root_inverse(0.5 * q.hessian(i * m, i * n)) for i in range(1, q.L + 1)]
    )


def opt(q, m, n, delta=0.001, b0=None, Nit=450):
    P = precondition(q, m, n)
    if b0 is None:
        v, a = q.trial(m, n)
        b0 = np.zeros_like(q.F[0])[:, None] * q.lp.T
        b0[:, 1] = a * 0.4
    z0 = np.array([np.linalg.solve(J, b) for J, b in zip(P, b0.T)]).ravel()
    expand = lambda z: np.einsum("lij,lj->il", P, z.reshape(len(P), -1))

    def fun(z):
        W, dW = energy(q, m, n, expand(z), delta)
        dz = np.einsum("lij,il->lj", P, dW).ravel()
        return W * 1e6, dz * 1e6

    res = minimize(
        fun,
        z0,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=Nit, maxcor=30, gtol=1e-10, ftol=2e-16, maxls=30),
    )
    b = expand(res.x)
    a = energy(q, m, n, b, delta, True)
    print(
        m,
        n,
        delta,
        res.nit,
        res.message[:12],
        a["W"],
        res.jac.max(),
        a["S"].min(),
        a["j"].min(),
        np.max(np.abs(np.sqrt(a["X"]) - np.sqrt(q.r))),
        flush=True,
    )
    return b


def resolved(kn, k, N, L, P, m, n, delta):
    # The layer width is delta/|omega'(x_r)|. Resolve it on both sides.
    xr = (2 * amp * m / n - 1) / c
    h = delta * (1 + c * xr) ** 2 / (amp * c)
    blocks = xr + np.r_[0.0, (2.0 ** np.arange(12)), -(2.0 ** np.arange(12))] * h
    extra = blocks[(blocks > kn[0]) & (blocks < kn[-1])]
    z = Problem(kn, k, N, L, P)
    r, w = rule(np.unique(np.r_[kn, extra]), N)
    z.r, z.w = r[:, None], w[:, None]
    z.F, z.A = z.B(r), z.B(r, nu=1)
    z.om, z.p = omega(z.r), pressure(z.r)
    z.G = z.F.T @ (z.w * z.F)
    return z


def refined(m, n, Nit=360, L=8, P=60, N=7, K=70, k=5, delta=5e-6, lo=1e-6, hi=1.0):
    kn = knots(m, n, K=K, t=8, y=1e-4, lo=lo, hi=hi)
    q = resolved(kn, k, N, L, P, m, n, delta)
    q0 = resolved(kn, k, N, 3, P, m, n, delta)
    b = opt(q0, m, n, delta, Nit=Nit)
    b = opt(q, m, n, delta, b0=np.pad(b, ((0, 0), (0, L - 3))), Nit=Nit)
    val = lower(q, b, P=512, sub=4)["S_lower"]
    if val < 0.03:
        b[:, 1:] *= 0.95 / (1 - val)
    return q, b


def lower(q, b, P=2048, sub=8):
    # Bernstein hull in each radial subinterval and Taylor angle enclosure.
    from scipy.special import comb

    deg = q.k - 1
    spec = np.arange(deg + 1)
    t = spec[:, None] / deg
    B = comb(deg, spec) * t**spec * (1 - t) ** (deg - spec)
    elem = np.diff(q.kn)[:, None] / sub
    x = (q.kn[:-1, None] + elem * np.arange(sub)).ravel()
    y = np.repeat(elem.ravel(), sub)
    pts = x[:, None] + y[:, None] * t.ravel()
    pts = np.clip(pts, q.kn[0], q.kn[-1])
    a = np.einsum("ij,njl->nil", np.linalg.inv(B), q.B(pts, nu=1) @ b).reshape(
        -1, q.L + 1
    )
    a[:, 0] += 1
    est = a @ np.cos(q.lp * np.linspace(0, np.pi, P + 1))
    val = est.min(1) - np.pi**2 / (8 * P**2) * (abs(a) @ (q.lp.ravel() ** 2))
    return dict(
        S_lower=min(1.0, val.min()),
        J_lower=min(1.0, a[:, 0].min()),
        J_upper=max(1.0, a[:, 0].max()),
        angles=P,
        sub=sub,
    )


def export(q, b, m, n, delta, tag):
    out = dict(
        m=m,
        n=n,
        c=c,
        amp=amp,
        k=q.k,
        L=q.L,
        kn=q.kn.tolist(),
        coefficients=b.tolist(),
        delta=delta,
        guard=lower(q, b),
    )
    print(out["guard"], flush=True)
    if out["guard"]["S_lower"] <= 0:
        raise ArithmeticError("Uncertified candidate, leaving saved map untouched")
    (root / (tag + ".json")).write_text(json.dumps(out, indent=2) + "\n")


def surface(x, u, tag="map"):
    a = json.loads((root / (tag + ".json")).read_text())
    X, U = np.broadcast_arrays(x, u)
    B = basis(np.array(a["kn"]), a["k"])
    y = np.clip(X, a["kn"][0], a["kn"][-1])
    # Assemble the Fourier splines without a large intermediate dense basis.
    f = BSpline(B.t, B.c @ np.array(a["coefficients"]), B.k, extrapolate=False)
    return X + np.sum(f(y) * np.cos(U[..., None] * np.arange(a["L"] + 1)), axis=-1)


def initial_energy():
    return (1 + 0.5 * amp**2 / (1 + c) ** 2) / (g - 1) + 0.5 * (
        1 + amp**2 * (np.log1p(c) + 1 / (1 + c) - 1) / c**2
    )


def audit(a, N, P):
    k, L, m, n, delta = [a[k] for k in ["k", "L", "m", "n", "delta"]]
    kn = np.array(a["kn"])
    q = resolved(kn, k, N, L, P, m, n, delta)
    b = np.array(a["coefficients"])
    # Use chunks for the final high-resolution checks.
    import copy

    row = dict(
        N=N,
        P=P,
        nr=len(q.r),
        W0=initial_energy(),
        deltaW=0.0,
        thermal=0.0,
        magnetic=0.0,
        err_direct=0.0,
        deltaW_reduced=0.0,
        min_J=1.0,
        max_J=1.0,
        min_S=1.0,
        max_S=1.0,
        max_dr=0.0,
        max_tu=0.0,
        mass=kn[0] + 1 - kn[-1],
        relative_volume=kn[0] + 1 - kn[-1],
        axial_flux=kn[0] + 1 - kn[-1],
        azimuthal_flux=amp
        * (np.log1p(c * kn[0]) + np.log1p(c) - np.log1p(c * kn[-1]))
        / c,
        err_entropy=0.0,
        err_mass=0.0,
        err_flux=0.0,
        err_period=0.0,
        err_tu_mean=0.0,
        excess=0.0,
        max_tangential_defect=0.0,
    )
    for i in range(0, len(q.r), 100):
        z = copy.copy(q)
        for key in ["r", "w", "F", "A", "om", "p"]:
            setattr(z, key, getattr(q, key)[i : i + 100])
        V = energy(z, m, n, b, delta, True)
        X, S, U, M, j, h, l, d, T, opt, D = [
            V[key] for key in ["X", "S", "U", "M", "j", "h", "l", "d", "T", "Topt", "D"]
        ]
        # Rebuild the Cauchy push-forward from (w_u, t_u).  d/ds below
        # is the background field-line derivative, with dz/ds=1.
        tu = (opt - M) * h / (m * (h * h + delta * delta))
        J = S / M
        du = d / M
        dZ = 1 + tu * du
        dtheta = du / m + l * dZ
        R = np.sqrt(X)
        br, bt, bz = U * du / (2 * R * J), R * dtheta / J, dZ / J
        p = z.p / J**g
        rho = 1 / J
        # All components of the two-form in the common (x,u,z) chart.
        bu = m * (bt / R - l * bz)
        bx = (2 * R * br - U * bu) / S
        bzz = bz - tu * bu
        err_flux = max(abs(S * bx).max(), abs(S * bu - d).max(), abs(S * bzz - M).max())
        integ = lambda f: float(np.sum(z.w * f.mean(1, keepdims=True)))
        direct = integ(
            S * (p / (g - 1) + 0.5 * (br * br + bt * bt + bz * bz))
            - z.p / (g - 1)
            - 0.5 * (1 + z.r * z.om**2)
        )
        row["deltaW"] += V["W"]
        row["deltaW_reduced"] += reduced(V)
        row["thermal"] += integ(V["deltaTherm"])
        row["magnetic"] += integ(V["deltaMag"])
        row["err_direct"] += abs(direct - V["W"])
        row["mass"] += integ(S * rho)
        row["relative_volume"] += integ(S)
        row["axial_flux"] += integ(bz * S)
        row["azimuthal_flux"] += integ(bt * S / R)
        row["excess"] += integ(0.5 * D * (T - opt) ** 2 / S)
        row["min_J"] = min(row["min_J"], J.min())
        row["min_S"] = min(row["min_S"], S.min())
        # Residual of the tangential EL equation (D T + lam h X)/S = const(u).
        a0 = (D * T + l * h * X) / S
        for key, err in dict(
            max_J=J.max(),
            max_S=S.max(),
            max_dr=abs(R - np.sqrt(z.r)).max(),
            max_tu=abs(tu).max(),
            err_entropy=abs(p / rho**g - z.p).max(),
            err_mass=abs(rho * J - 1).max(),
            err_flux=err_flux,
            err_period=abs(M.mean(1) - 1).max(),
            err_tu_mean=abs(tu.mean(1)).max(),
            max_tangential_defect=np.ptp(a0, axis=1).max(),
        ).items():
            row[key] = max(row[key], err)
    row["err_reduced"] = abs(row["deltaW_reduced"] - row["deltaW"])
    row["W"] = row["W0"] + row["deltaW"]
    row["fraction"] = -row["deltaW"] / row["W0"]
    row["release_total"] = -row["deltaW"] * (4 * np.pi**2)
    row["err_azimuthal_flux"] = abs(row["azimuthal_flux"] - amp * np.log1p(c) / c)
    assert (
        max(
            row["err_direct"],
            abs(row["mass"] - 1),
            abs(row["relative_volume"] - 1),
            abs(row["axial_flux"] - 1),
            row["err_azimuthal_flux"],
            row["err_entropy"],
            row["err_mass"],
            row["err_flux"],
            row["err_period"],
            row["err_tu_mean"],
        )
        < 1e-9
    )
    return row


def check(tag):
    a = json.loads((root / (tag + ".json")).read_text())
    m, n = a["m"], a["n"]
    rs = np.sqrt((2 * amp * m / n - 1) / c)
    q = Problem(np.array(a["kn"]), a["k"], L=a["L"])
    b = np.array(a["coefficients"])
    guard = lower(q, b)
    assert guard["S_lower"] > 0 and guard["J_lower"] > 0
    result = dict(m=m, n=n, rs=rs, c=c, delta=a["delta"], guard=guard, rows=[])
    for N, P in [(8, 80), (12, 160), (16, 320), (24, 640), (32, 960)]:
        row = audit(a, N, P)
        result["rows"].append(row)
        print(tag, N, P, row["deltaW"], row["excess"], row["err_direct"], flush=True)
    print(row, flush=True)
    assert abs(result["rows"][-2]["deltaW"] - row["deltaW"]) < 1e-15
    assert row["err_reduced"] < 1.0e-15
    if a["delta"] == 0:
        assert rs**2 < a["kn"][0] and row["excess"] == 0
        result["resonance"] = dict(rs=rs, in_active_interval=False)
    else:
        result["resonance"] = resonance(a)
    result["force"] = [full_force(a, N, P) for N, P in [(8, 96), (16, 192), (24, 384)]]
    assert (
        abs(result["force"][-1]["force_rms"] - result["force"][-2]["force_rms"]) < 1e-7
    )
    assert (
        max(
            result["force"][-1][key]
            for key in ["err_div", "err_force", "err_parallel", "err_bdotp"]
        )
        < 1e-9
    )

    # Poisson damping of non-zero harmonics starts along the m,n mode.
    # The mean component is O(t^2) because its first variation is zero.
    q = resolved(np.array(a["kn"]), a["k"], 10, a["L"], 96, m, n, a["delta"])
    result["linear"] = linear(q, m, n, b, a["delta"])
    powers = np.r_[2, np.arange(1, q.L + 1)]
    result["path"] = []
    for t in np.linspace(0, 1, 101):
        v = energy(q, m, n, b * t**powers, a["delta"], True)
        deriv = np.sum(v["grad"] * b * powers * t ** (powers - 1))
        sample = dict(t=t, deltaW=reduced(v), slope=deriv)
        if min(abs(t - u) for u in (0.1, 0.9, 1.0)) < 1e-10:
            dh = 1e-5
            value = lambda u: reduced(
                energy(q, m, n, b * u**powers, a["delta"], True)
            )
            sample["slope_fd"] = (value(t + dh) - value(t - dh)) / (2 * dh)
            assert abs(deriv - sample["slope_fd"]) < 1e-13
        result["path"].append(sample)
        if t > 0:
            assert deriv < 0 and sample["deltaW"] < 0
    result["path_S_lower"] = guard["S_lower"] - max(0.0, guard["J_upper"] - 1.0)
    assert result["path_S_lower"] > 0
    result["limit_release_per_volume"] = -row["deltaW"] + row["excess"]
    result["limit_fraction"] = result["limit_release_per_volume"] / row["W0"]
    result["limit_release_total"] = result["limit_release_per_volume"] * 4 * np.pi**2
    result["cutoff_scan"] = []
    if a["delta"] > 0:
        for width in [5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5, 5e-6, 1e-6, 1e-7]:
            trial = a.copy()
            trial["delta"] = width
            z = audit(trial, 14, 160)
            f = full_force(trial, 14, 160)
            result["cutoff_scan"].append(
                dict(
                    delta=width,
                    deltaW=z["deltaW"],
                    excess=z["excess"],
                    max_tu=z["max_tu"],
                    force_rms=f["force_rms"],
                    force_max=f["force_max"],
                    scaled_force=f["force_rms"] * np.sqrt(width),
                    scaled_excess=z["excess"] / width,
                    max_tangential_defect=z["max_tangential_defect"],
                )
            )
        assert (
            abs(
                result["cutoff_scan"][-1]["scaled_force"]
                / result["resonance"]["force_coef"]
                - 1
            )
            < 1e-3
        )
        assert (
            abs(
                result["cutoff_scan"][-1]["scaled_excess"]
                / result["resonance"]["excess_coef"]
                - 1
            )
            < 1e-3
        )
    print(
        "limit",
        result["limit_release_per_volume"],
        result["limit_fraction"],
        result["limit_release_total"],
    )
    (root / (tag + "_audit.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def pair_surface(x, theta, z):
    return (
        surface(x, 4 * theta - 1.5 * z, "map_pair43")
        + surface(x, 3 * theta - z, "map_pair32")
        - x
    )


def full_force(a, N, P):
    """Two independent forms of the three-dimensional MHD force, in physical units."""
    k, L, m, n, delta = [a[k] for k in ["k", "L", "m", "n", "delta"]]
    q = resolved(np.array(a["kn"]), k, N, L, P, m, n, delta)
    b = np.array(a["coefficients"])
    l = n / (2 * m)
    av = lambda ar: ar.mean(1, keepdims=True)
    row = dict(
        N=N,
        P=P,
        force2=0.0,
        gradp2=0.0,
        normal2=0.0,
        force_max=0.0,
        err_div=0.0,
        err_force=0.0,
        err_parallel=0.0,
        err_bdotp=0.0,
    )
    for i in range(0, len(q.r), 50):
        sl = slice(i, i + 50)
        x, w, F, A = q.r[sl], q.w[sl], q.F[sl] @ b, q.A[sl] @ b
        AA = q.B(x.ravel(), nu=2) @ b
        X, S, U = x + F @ q.C, 1 + A @ q.C, F @ q.U
        Sx, Su, Ux, Uu = AA @ q.C, A @ q.U, A @ q.U, -(F * q.lp.T**2) @ q.C
        j, jx = 1 + A[:, :1], AA[:, :1]

        # Only the ring-integrated C and j depend solely on x.
        def fields(x, X, S, U, j, C=None):
            h = omega(x) - l
            D = 1 + l * l * X
            if C is None:
                C = (1 + l * h * av(X / D)) / av(S / D)
            Topt = (C * S - l * h * X) / D
            T = Topt + delta**2 / (h * h + delta**2) * (S / j - Topt)
            R = np.sqrt(X)
            return (
                m * h * U / (2 * R * S),
                R * (h + l * T) / S,
                T / S,
                pressure(x) / j**g,
            ), C

        vals, C = fields(x, X, S, U, j)
        Br, Bt, Bz, p = vals
        e = 1e-24j
        dx = [
            y.imag / e.imag
            for y in fields(x + e, X + e * S, S + e * Sx, U + e * Ux, j + e * jx)[0]
        ]
        du = [
            y.imag / e.imag
            for y in fields(x, X + e * U, S + e * Su, U + e * Uu, j, C)[0]
        ]
        R = np.sqrt(X)
        radial = lambda k: (2 * R / S) * dx[k]
        angular = lambda k: (du[k] - U * dx[k] / S)
        dR, dT, dZ = (
            lambda k: radial(k),
            lambda k: m / R * angular(k),
            lambda k: -m * l * angular(k),
        )
        jr, jt, jz = dT(2) - dZ(1), dZ(0) - dR(2), dR(1) + Bt / R - dT(0)
        pR, pT, pZ = dR(3), dT(3), dZ(3)
        Fr, Ft, Fz = (
            jt * Bz - jz * Bt - pR,
            jz * Br - jr * Bz - pT,
            jr * Bt - jt * Br - pZ,
        )
        # Check against (B·grad)B-grad(p+B^2/2). In (x,u), B·grad=d/S*d_u.
        d = m * (omega(x) - l) / S
        dP = lambda op: op(3) + sum(vals[k] * op(k) for k in range(3))
        err = (
            d * du[0] - Bt**2 / R - dP(dR) - Fr,
            d * du[1] + Br * Bt / R - dP(dT) - Ft,
            d * du[2] - dP(dZ) - Fz,
        )
        div = dR(0) + Br / R + dT(1) + dZ(2)
        F2 = Fr * Fr + Ft * Ft + Fz * Fz
        Fn = (2 * R * Fr - U * (m / R * Ft - m * l * Fz)) / np.sqrt(
            4 * X + U * U * ((m / R) ** 2 + (m * l) ** 2)
        )

        def integrate(u):
            return float(np.sum(w * av(S * u)))

        row["force2"] += integrate(F2)
        row["normal2"] += integrate(Fn**2)
        row["gradp2"] += integrate(pR * pR + pT * pT + pZ * pZ)
        if np.max(F2) > row["force_max"] ** 2:
            ix, iu = np.unravel_index(np.argmax(F2), F2.shape)
            row.update(
                force_max=np.max(F2) ** 0.5,
                x_at_max=x[ix, 0],
                r_at_max=R[ix, iu],
                u_at_max=(iu + 0.5) * np.pi / P,
            )
        row["err_force"] = max(row["err_force"], max(abs(y).max() for y in err))
        row["err_div"] = max(row["err_div"], abs(div).max())
        row["err_parallel"] = max(
            row["err_parallel"], abs(Br * Fr + Bt * Ft + Bz * Fz).max()
        )
        row["err_bdotp"] = max(row["err_bdotp"], abs(Br * pR + Bt * pT + Bz * pZ).max())
    # The remaining x regions are undeformed initial equilibrium.
    for lo, hi in [(0.0, q.kn[0]), (q.kn[-1], 1.0)]:
        if hi > lo:
            r, w = rule(np.array([lo, hi]), 64)
            row["gradp2"] += np.sum(w * (2 * np.sqrt(r) * omega(r) ** 3 / amp) ** 2)
    row.update(
        force_rms=row["force2"] ** 0.5,
        normal_rms=row["normal2"] ** 0.5,
        gradp_rms=row["gradp2"] ** 0.5,
        tangential_rms=max(0.0, row["force2"] - row["normal2"]) ** 0.5,
    )
    return row


def reduced(v):
    # Subtract the first variation analytically before adding volumes.
    q, X, S, T, U, j, d, l = [v[k] for k in ("q", "X", "S", "T", "U", "j", "d", "l")]
    f, s, t = X - q.r, S - 1, T - 1
    rem = (
        (d * U) ** 2 / (4 * X)
        + (t - s) ** 2
        + q.r * (l * t - q.om * s) ** 2
        + f * (2 * l * q.om * t + (l * t) ** 2 - q.om**2 * s)
    )
    heat = q.p / (g - 1) * (np.expm1((1 - g) * np.log1p(j - 1)) - (1 - g) * (j - 1))
    return np.sum(q.w * (heat + 0.5 * (rem / S).mean(1, keepdims=True)))


def linear(q, m, n, b, delta):
    # Newcomb's radial energy, written in x=r^2, and the finite-cutoff correction.
    f = q.F @ b[:, 1:2]
    df = q.A @ b[:, 1:2]
    x = q.r
    u = f / (2 * np.sqrt(x))
    ux = (df - f / (2 * x)) / (2 * np.sqrt(x))
    l = n / (2 * m)
    h = q.om - l
    D = 1 + x * l * l
    Q = np.sum(
        0.5
        * q.w
        * (
            ((m * h) ** 2 - 4 * q.om**3 / amp) * u**2
            + (2 * x * h * ux - (q.om + l) * u) ** 2 / D
        )
    )
    dQ = np.sum(
        0.5
        * q.w
        * l
        * l
        * (x * h * df - q.om * f) ** 2
        / D
        * (delta**2 / (h * h + delta**2)) ** 2
    )
    H = 0.5 * b[:, 1] @ q.hessian(m, n) @ b[:, 1]

    # The even function W(epsilon) has leading term .5 epsilon^2 W''.
    def fd(t):
        bb = np.zeros_like(b)
        bb[:, 1] = t * b[:, 1]
        return 2 * reduced(energy(q, m, n, bb, delta, True)) / t**2

    finite = (4 * fd(0.001) - fd(0.002)) / 3
    assert Q + dQ < 0 and abs(H - Q) < 1e-16 and abs(finite / (Q + dQ) - 1) < 1e-5
    return dict(Q=Q, Q_Hessian=H, Q_correction=dQ, Q_regular=Q + dQ, Q_fd=finite)


def resonance(a):
    from scipy.special import beta

    m, n = a["m"], a["n"]
    l = n / (2 * m)
    xs = (amp / l - 1) / c
    q = Problem(np.array(a["kn"]), a["k"], N=1, L=a["L"], P=4096)
    b = np.array(a["coefficients"])
    X = xs + q.B(xs) @ b @ q.C
    S = 1 + q.B(xs, nu=1) @ b @ q.C
    U = q.B(xs) @ b @ q.U
    j = np.mean(S)
    D = 1 + l * l * X
    C = 1 / np.mean(S / D)
    a0 = C / D
    e = 1 / j - a0
    G = 4 * X + m * m * U**2 * D / X
    I0, I1, I2 = [4 * beta(1.5, 2.5 + t) for t in range(3)]
    h = c * l * l / amp
    F = np.sqrt(
        h
        * np.mean(
            G / S * D**2 * e**2 * (I0 * a0 * a0 + 2 * I1 * a0 * e + I2 * e**2)
        )
    )
    W = np.pi / (4 * h) * np.mean(D * S * e**2)
    return dict(
        xs=xs,
        rs=np.sqrt(xs),
        width_x=a["delta"] / h,
        force_coef=F,
        excess_coef=W,
        min_R=np.sqrt(X.min()),
        max_R=np.sqrt(X.max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="Refit the stored shapes before verification",
    )
    args = parser.parse_args()
    cases = [
        (4, 3, "map"),
        (3, 2, "map32"),
        (7, 5, "map75"),
        (9, 7, "map97"),
        (6, 4, "map64"),
        (5, 4, "map54"),
        (4, 3, "map_pair43"),
        (3, 2, "map_pair32"),
    ]
    for m, n, tag in cases:
        d = 0.0 if tag == "map54" else 5e-6
        if args.optimize:
            if tag == "map":
                kn = np.r_[
                    knots(m, n, K=50, t=8, y=1e-4, lo=1e-6, hi=0.16),
                    np.geomspace(0.16, 1, 26)[1:],
                ]
                q = resolved(kn, 5, 7, 10, 80, m, n, d)
                q0 = resolved(kn, 5, 7, 3, 80, m, n, d)
                b = opt(q0, m, n, d, Nit=350)
                b = opt(q, m, n, d, b0=np.pad(b, ((0, 0), (0, 7))), Nit=600)
            elif tag == "map54":
                kn = np.unique(
                    np.r_[np.geomspace(1e-6, 0.05, 42), np.linspace(0.001, 0.03, 25)]
                )
                q0 = resolved(kn, 5, 8, 3, 56, m, n, d)
                q = resolved(kn, 5, 8, 8, 72, m, n, d)
                b = opt(q0, m, n, d, Nit=300)
                b = opt(q, m, n, d, b0=np.pad(b, ((0, 0), (0, 5))), Nit=450)
            elif "pair" in tag:
                lo, hi = (1e-6, 0.15) if m == 4 else (0.15, 0.485)
                q, b = refined(m, n, Nit=260, L=7, P=52, N=7, K=45, lo=lo, hi=hi)
            else:
                q, b = refined(m, n)
            export(q, b, m, n, d, tag)
        check(tag)
        if tag == "map":
            for ext in [".json", "_audit.json"]:
                (root / ("map43" + ext)).write_bytes(
                    (root / ("map" + ext)).read_bytes()
                )
    pair = [
        json.loads((root / (tag + "_audit.json")).read_text())
        for tag in ("map_pair43", "map_pair32")
    ]
    row = {
        k: sum(a["rows"][-1][k] for a in pair)
        for k in (
            "thermal",
            "magnetic",
            "deltaW",
            "deltaW_reduced",
            "release_total",
            "fraction",
            "excess",
        )
    }
    row["force_rms"] = np.sqrt(sum(a["force"][-1]["force2"] for a in pair))
    row["path_S_lower"] = min(a["path_S_lower"] for a in pair)
    row["J_lower"] = min(a["guard"]["J_lower"] for a in pair)
    row["J_upper"] = max(a["guard"]["J_upper"] for a in pair)
    row["limit_release_per_volume"] = sum(a["limit_release_per_volume"] for a in pair)
    row["parts"] = ["map_pair43", "map_pair32"]
    (root / "map_pair_audit.json").write_text(
        json.dumps(row, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
