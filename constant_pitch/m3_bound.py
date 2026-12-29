"""3D bound with frozen mass, entropy, axial flux and two nested helicities.
All integrals use x=(r/a)^2, energies use the entire initial plasma volume.
Run in constant_pitch with Python/NumPy/SciPy.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
from numpy.polynomial.legendre import leggauss


def omega(x):
    return 0.5 / (2 + 20 * np.maximum(0, np.sqrt(x) - 0.25) ** 3)


def pressure(x):
    return 0.05 * (1 - x) ** 8


def ode(x, Y):
    V, A, H, W = Y
    u = omega(x)
    p = pressure(x)
    b2 = (V - 2 * p) / (1 + x * u * u)
    b = np.sqrt(b2)
    return [-b2 * u * u, b, A * b * u, (V + p) / 2]


def run(nq=80, step=0.002, rtol=1.0e-13):
    # Integrate through the transition at x=1/16 exactly.
    joins = [0, 1 / 16, 1.0]
    Y = [1.1, 0.0, 0.0, 0.0]
    xg, wg = leggauss(nq)
    cells = []
    for x0, x1 in zip(joins[:-1], joins[1:]):
        sol = solve_ivp(
            ode,
            [x0, x1],
            Y,
            dense_output=True,
            method="DOP853",
            max_step=step,
            rtol=rtol,
            atol=rtol * 0.01,
        )
        assert sol.success
        Y = sol.y[:, -1]
        x = x0 + (x1 - x0) * (1 + xg) / 2
        cells.append([x, wg * (x1 - x0) / 2, sol.sol(x)[0]])
    _, F, H, w0 = Y
    x, g, V = np.hstack(cells)
    p = pressure(x)
    b2 = (V - 2 * p) / (1 + x * omega(x) ** 2)
    assert abs(g @ ((V + p) * 0.5) - w0) < 1.0e-10

    def compress(l):
        k = (1 - l) * b2

        def volume(lam):
            j = np.sqrt(0.5 * k / lam)
            for _ in range(9):
                mag = k / j**2
                th = p * j ** (-5 / 3)
                j *= 1 + (th + 0.5 * mag - lam) / (mag + 5 / 3 * th)
            return j

        lam = brentq(lambda v: g @ volume(v) - 1, 0.025, 1.0, xtol=1.0e-15)
        j = volume(lam)
        assert abs(g @ j - 1) < 2.0e-13
        return g @ (1.5 * p * j ** (-2 / 3) + 0.5 * k / j) + l * F * F / 2

    def bound(vals):
        a, d, s, l = vals
        _, f, h, _ = sol.sol(s)
        # Upper bounds for ||K Bz||^2, ||1_E K(1_E Bz)||^2 and their cross term.
        # 2/pi^2 is an upper bound on the square of the disk K operator norm.
        c = np.sqrt(2) / np.pi
        A0 = (a * a * F**2 + (2 * a * d + d * d) * f * f) / 8
        A1 = a * a * F / np.sqrt(48) + d * d * 1.426 * f / 8
        # Full constant field against an inner bundle: first correct t to f/F
        # via F t=f+err. The remaining weighted fluctuation has zero section mean.
        A1 += 2 * a * d * (f / 8 + F * c / np.sqrt(8) + c * f / np.sqrt(8))
        A2 = a * a * c * c + d * d * 1.622 / 8 + 2 * a * d * (c * np.sqrt(1.622 / 8))
        coef = l / 2 - 2 * A2
        if coef <= 0:
            return (1.0e3, 0)
        T = compress(l)
        gap = a * H + d * h - 2 * A0 - A1 * A1 / coef
        return w0 - T - gap, dict(
            a=a,
            d=d,
            s=s,
            l=l,
            F_inner=f,
            H_inner=h,
            lower_axial_thermal=T,
            Q0=A0,
            Q1=A1,
            Q2=A2,
            coef=coef,
            lower_perp_corrected=gap,
            lower_w=T + gap,
            upper_release=w0 - T - gap,
            upper_pct=100 * (w0 - T - gap) / w0,
        )

    opt = minimize(
        lambda z: bound(z)[0],
        [0.14, 0.2, 0.48, 0.52],
        method="Nelder-Mead",
        bounds=[(0.001, 0.35), (0, 0.5), (0.1, 0.99), (0.15, 0.8)],
        options={"maxiter": 900, "xatol": 1.0e-8, "fatol": 1.0e-15},
    )
    assert opt.success
    trial = bound(opt.x)[1]
    return dict(
        w0=w0,
        F=F,
        H=H,
        U0=1.0 / 120,
        M0=w0 - 1.0 / 120,
        unconstrained_perp_lower=compress(0.0),
        **trial
    )


if __name__ == "__main__":
    result = run()
    compare = run(48, 0.01, 1.0e-11)
    result["check_abs_difference"] = {
        k: abs(result[k] - compare[k]) for k in ["w0", "F", "H", "lower_w", "upper_pct"]
    }
    assert max(result["check_abs_difference"].values()) < 1.0e-8
    out = Path(__file__).resolve().parent / "results" / "m3" / "bound.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    txt = json.dumps(result, indent=2, allow_nan=False) + "\n"
    out.write_text(txt)
    print(txt)
