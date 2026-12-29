"""Independent checks on the ideal Cauchy map for the notebook profile.
All spatial derivatives are in the physical cylinder. Compute energy in two ways.
"""
from m3_ideal import Shape, E0, W0, root, p0, om, b2, hq, g, read
from scipy.interpolate import BSpline, CubicSpline
import numpy as np
import json, sys, copy


def make(data, N, P):
    return Shape(
        np.array(data["kn"]),
        data["m"],
        data["n"],
        L=data["L"],
        N=N,
        P=P,
        delta=data["delta"],
        k=data["k"],
    )


def check(data, N=12, P=256, full=True, amp=1.0):
    q = make(data, N, P)
    b = np.array(data["coefficients"]) * amp
    m, l = q.m, q.l
    av = lambda t: t.mean(1, keepdims=True)
    res = dict(
        N=N,
        P=P,
        minS=1.0,
        minM=1.0,
        minJ=1.0,
        maxJ=1.0,
        minT=1.0,
        maxdr=0.0,
        maxBr=0.0,
        max_tu=0.0,
        mass_err=0.0,
        flux_err=0.0,
        period_err=0.0,
        entropy_err=0.0,
        div_err=0.0,
        force_err=0.0,
        peak=0.0,
        pressure2=0.0,
        force2=0.0,
        parallel2=0.0,
        norm2=0.0,
        dW=0.0,
        dU=0.0,
        dB=0.0,
        dBz=0.0,
        dBt=0.0,
        dBr=0.0,
        dW_check=0.0,
        dvol=0.0,
    )
    for i in range(0, len(q.r), 48):
        sl = slice(i, i + 48)
        x, w, omg, bb, h = q.r[sl], q.w[sl], q.om[sl], q.b[sl], q.h[sl]
        F, A = q.F[sl] @ b, q.A[sl] @ b
        X, S, U = x + F @ q.C, 1 + A @ q.C, F @ q.U
        R = np.sqrt(X)

        def fields(x, X, S, U, bb, h, C=None, j=None):
            D = 1 + l * l * X
            if C is None:
                C = (1 + l * h * av(X / D)) / av(S / D)
                j = av(S)
            T = (C * S - l * h * X) / D
            beta = q.delta**2 / (q.delta**2 + h * h)
            # The same zero-mean readjustment of T and M leaves the axial shift unchanged.
            # At h=0 this accounts for internal as well as magnetic energy.
            kappa = (
                data.get("enthalpy", 0.0)
                * g
                * p0(x)
                * j ** (2 - g)
                / (bb + g * p0(x) * j ** (2 - g))
            )
            correction = beta**2 * kappa * (T - S / j)
            M = S / j + beta * (T - S / j) - correction
            T = T - correction
            z = np.sqrt(bb) / S
            return (
                (
                    z * m * h * U / (2 * np.sqrt(X)),
                    z * np.sqrt(X) * (h + l * T),
                    z * T,
                    p0(x) * (M / S) ** g,
                ),
                C,
                j,
                T,
                M,
            )

        vals, C, j, T, M = fields(x, X, S, U, bb, h)
        Br, Bt, Bz, p = vals
        assert S.min() > 0 and M.min() > 0
        J = S / M
        tu = (
            h
            * ((C * S - l * h * X) / (1 + l * l * X) - S / j)
            / (m * (h * h + q.delta**2))
        )
        du = m * h / M
        dZ = 1 + tu * du
        dTh = du / m + l * dZ
        bz = np.sqrt(bb)
        br, bt, bzz = U * du * bz / (2 * R * J), R * dTh * bz / J, dZ * bz / J
        bu = m * (bt / R - l * bzz)
        flux = max(
            abs(2 * R * br - U * bu).max(),
            abs(S * bu - bz * m * h).max(),
            abs(S * (bzz - tu * bu) - M * bz).max(),
            abs(av(S * Bz) - bz).max(),
            abs(av(S * Bt / R) - bz * omg).max(),
            abs(br - Br).max(),
            abs(bt - Bt).max(),
            abs(bzz - Bz).max(),
        )
        for key, value in dict(
            minS=S.min(), minM=M.min(), minJ=J.min(), minT=T.min()
        ).items():
            res[key] = min(res[key], value)
        for key, value in dict(
            maxJ=J.max(),
            maxdr=abs(R - np.sqrt(x)).max(),
            maxBr=abs(Br).max(),
            max_tu=abs(tu).max(),
            mass_err=abs(av(M) - 1).max(),
            flux_err=flux,
            period_err=abs(av(tu)).max(),
            entropy_err=abs(p * J**g - p0(x)).max(),
        ).items():
            res[key] = max(res[key], value)

        def I(v):
            return np.sum(w * av(v))

        res["dvol"] += I(S - 1)
        res["dBr"] += 0.5 * I(S * br**2)
        res["dBz"] += 0.5 * I(S * bzz**2 - bb)
        res["dBt"] += 0.5 * I(S * bt**2 - x * bb * omg**2)
        res["dU"] += I((S * p - p0(x)) / (g - 1))
        # Remove the zero first variation by integrating Pi' f by parts.
        f, s, t = X - x, S - 1, T - 1
        rem = (
            (m * h * U) ** 2 / (4 * X)
            + (t - s) ** 2
            + x * (l * t - omg * s) ** 2
            + f * (2 * l * omg * t + (l * t) ** 2 - omg**2 * s)
        )
        heat = M * p0(x) / (g - 1) * (np.expm1((1 - g) * np.log(J)) - (1 - g) * (J - 1))
        res["dW_check"] += I(heat + 0.5 * bb * rem / S)
        if not full:
            continue
        AA = q.B(x.ravel(), nu=2) @ b
        Sx, Su, Uu = AA @ q.C, A @ q.U, -(F * q.lp.T**2) @ q.C
        ox = (
            -15
            * np.maximum(np.sqrt(x) - 0.25, 0.0) ** 2
            / (np.sqrt(x) * (2 + 20 * np.maximum(np.sqrt(x) - 0.25, 0.0) ** 3) ** 2)
        )
        bx = (
            -bb * omg**2 + 0.8 * (1 - x) ** 7 - bb * (omg**2 + 2 * x * omg * ox)
        ) / (1 + x * omg**2)
        e = 1e-24j
        dx = [
            v.imag / e.imag
            for v in fields(
                x + e, X + e * S, S + e * Sx, U + e * Su, bb + e * bx, h + e * ox
            )[0]
        ]
        da = [
            v.imag / e.imag
            for v in fields(x, X + e * U, S + e * Su, U + e * Uu, bb, h, C, j)[0]
        ]
        r = lambda k: (2 * R / S) * dx[k]
        theta = lambda k: m / R * (da[k] - U / S * dx[k])
        z = lambda k: -m * l * (da[k] - U / S * dx[k])
        cr, ct, cz = theta(2) - z(1), z(0) - r(2), r(1) + Bt / R - theta(0)
        fr, ft, fz = (
            ct * Bz - cz * Bt - r(3),
            cz * Br - cr * Bz - theta(3),
            cr * Bt - ct * Br - z(3),
        )
        D = m * h * bz / S
        dPt = lambda op: op(3) + sum(vals[k] * op(k) for k in range(3))
        err = (
            D * da[0] - Bt**2 / R - dPt(r) - fr,
            D * da[1] + Br * Bt / R - dPt(theta) - ft,
            D * da[2] - dPt(z) - fz,
        )
        res["force_err"] = max(res["force_err"], max(abs(v).max() for v in err))
        res["div_err"] = max(res["div_err"], abs(r(0) + Br / R + theta(1) + z(2)).max())
        nv = (2 * R * fr - U * (m / R * ft - m * l * fz)) / np.sqrt(
            4 * X + U**2 * ((m / R) ** 2 + (m * l) ** 2)
        )
        force = fr**2 + ft**2 + fz**2
        if force.max() > res["peak"] ** 2:
            ii, kk = np.unravel_index(force.argmax(), force.shape)
            res.update(
                peak=np.sqrt(force.max()),
                peak_label=np.sqrt(x[ii, 0]),
                peak_R=R[ii, kk],
                peak_u=np.pi * (kk + 0.5) / P,
            )
        res["norm2"] += I(S * nv**2)
        res["force2"] += I(S * force)
        res["pressure2"] += I(S * (r(3) ** 2 + theta(3) ** 2 + z(3) ** 2))
        res["parallel2"] += I(S * (D * da[3]) ** 2)
    res["dB"] = sum(res[k] for k in ("dBr", "dBt", "dBz"))
    res["dW"] = res["dB"] + res["dU"]
    res["release_J"] = -res["dW"] * E0
    res["release_pct"] = -res["dW"] * 100 / W0
    if full:
        for a, c in [(0, q.kn[0]), (q.kn[-1], 1)]:
            x, w = hq.rule(np.array([a, c]), 50)
            res["pressure2"] += np.sum(w * 0.64 * x * (1 - x) ** 14)
        res.update(
            rms=np.sqrt(res["force2"]),
            relative=np.sqrt(res["force2"] / res["pressure2"]),
            gradP=np.sqrt(res["pressure2"]),
            bdotp=np.sqrt(res["parallel2"]),
        )
    return res


def audit(name):
    data = read(name)
    res = [check(data, n, p) for n, p in [(10, 160), (20, 384), (30, 768)]]
    print(name, res[-1], flush=True)
    q = make(data, 10, 240)
    b = np.array(data["coefficients"])
    path = []
    for t in np.linspace(0.0, 1.0, 51):
        val = q.cost(b * t, True)
        if data.get("enthalpy", 0.0):
            rr = check(data, 11, max(180, 6 * data["L"]), False, t)
            path.append([t, rr["release_J"], -E0 * rr["dB"], -E0 * rr["dU"]])
        else:
            path.append(
                [
                    t,
                    -E0 * val["W"],
                    -E0 * np.sum(q.w * val["dM"]),
                    -E0 * np.sum(q.w * val["dU"]),
                ]
            )
    d = dict(name=name, guard=data["guard"], checks=res, path=path)
    print("path", np.min(np.diff(np.array(path)[:, 1])), flush=True)
    (root / (name + "_verification.json")).write_text(json.dumps(d, indent=2) + "\n")
    return d


if __name__ == "__main__":
    for name in sys.argv[1:] or ["star21_L18"]:
        audit(name)
