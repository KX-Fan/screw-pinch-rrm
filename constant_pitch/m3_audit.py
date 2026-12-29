"""Compare two radial equilibrium ODEs for the Case B profiles.
Run python -B constant_pitch/m3_audit.py. No notebook or simulation files required.
"""
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import roots_legendre

DEST = Path(__file__).resolve().parent / "results/m3"
R = 2.0
radius = 1.0
Bstar = 1.0
gam = 5 / 3
mu = 4.0e-7 * np.pi
Eunit = np.pi * radius**2 * (2 * np.pi * R * radius) * Bstar**2 / mu


def q(r):
    return 2 + 20 * np.maximum(r - 0.25, 0.0) ** 3


def dq(r):
    return 60 * np.maximum(r - 0.25, 0.0) ** 2


def p(r):
    return 0.05 * (1 - r**2) ** 8


def dp(r):
    return -0.8 * r * (1 - r**2) ** 7


def den(r):
    return R**2 * q(r) ** 2 + r * r


def wprime(r, w):
    return -2 * ((R**2 * q(r) * dq(r) + 2 * r) * w + dp(r)) / den(r)


def radius_sol(rate, y0, h):
    lo = solve_ivp(
        rate,
        [0, 0.25],
        [y0],
        method="DOP853",
        rtol=3.0e-14,
        atol=1.0e-16,
        dense_output=True,
        max_step=h,
    )
    hi = solve_ivp(
        rate,
        [0.25, 1],
        lo.y[:, -1],
        method="DOP853",
        rtol=3.0e-14,
        atol=1.0e-16,
        dense_output=True,
        max_step=h,
    )
    assert lo.success and hi.success

    def eval_at(r):
        return np.where(
            r <= 0.25, lo.sol(np.minimum(r, 0.25))[0], hi.sol(np.maximum(r, 0.25))[0]
        )

    return eval_at


def total_equilibrium(h=0.005):
    # Pi is p+(Btheta^2+Bz^2)/2, dPi/dr = -r*w.
    Pi = radius_sol(lambda r, y: -2 * r * (y - p(r)) / den(r), 0.55, h)
    return lambda r: 2 * (Pi(r) - p(r)) / den(r)


def fields(r, w):
    v = np.sqrt(w(r))
    return r * v, R * q(r) * v


def S(r, w):
    return 8 * dp(r) + r * fields(r, w)[1] ** 2 * (dq(r) / q(r)) ** 2


def scalars(w, N):
    u, b = roots_legendre(N)
    r = np.r_[(u + 1) / 8, 0.25 + 3 * (u + 1) / 8]
    weights = 2 * r * np.r_[b / 8, 3 * b / 8]
    T, Z = fields(r, w)
    rs = brentq(lambda t: S(t, w), 0.25, 1.0, xtol=5e-16)
    Ut = weights @ p(r) / (gam - 1)
    Mt = weights @ (T * T) / 2
    Mz = weights @ (Z * Z) / 2
    W = Ut + Mt + Mz
    return dict(
        Mtheta=Mt,
        Mz=Mz,
        M=Mt + Mz,
        U=Ut,
        w=W,
        w_J=W * Eunit,
        E_star_J=Eunit,
        flux_z_over_pi=weights @ Z,
        flux_z_Wb=np.pi * weights @ Z,
        r_suydam=rs,
        q_suydam=q(rs),
        r_q2_plateau=0.25,
        vol_suydam=rs**2,
        Bz_edge=fields(1.0, w)[1],
        Bt_edge=fields(1.0, w)[0],
        q_edge=q(1.0),
    )


def absmax(v):
    return float(np.max(np.abs(v)))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    ref = total_equilibrium()
    alt = radius_sol(wprime, 0.0625, 0.003)
    a = scalars(ref, 128)
    b = scalars(alt, 96)
    r = np.linspace(0, 1.0, 4001)
    T, Z = fields(r, ref)
    t, z = fields(r, alt)
    j = 2 * np.sqrt(ref(r)) + r * wprime(r, ref(r)) / (2 * np.sqrt(ref(r)))
    comp = dict(
        max_Bz=absmax(Z - z),
        max_Btheta=absmax(T - t),
        delta_w=abs(a["w"] - b["w"]),
        delta_rs=abs(a["r_suydam"] - b["r_suydam"]),
        abs_dU=abs(a["U"] - 1 / 120),
    )
    assert max(comp.values()) < 1.0e-12, comp
    c, bw = roots_legendre(128)
    x = (c + 1) / 8
    U = 4 * x * (1 - (4 * x) ** 2) ** 3
    q21 = -bw @ (x**2 * wprime(x, ref(x)) * U**2) / 8
    assert q21 < 0
    report = dict(reference=a, independent_ODE_comparison=comp, trial_Q21=q21)
    text = json.dumps(report, indent=2, allow_nan=False)
    (DEST / "audit.json").write_text(text + "\n")
    np.savetxt(
        DEST / "audit_profiles.csv",
        np.c_[r, p(r), q(r), T, Z, j, S(r, ref), p(r) + 0.5 * (T * T + Z * Z)],
        header="r,p,q,Btheta,Bz,jz,Suydam8,Pi",
        delimiter=",",
        fmt="%.16g",
        comments="",
    )
    print(text)


if __name__ == "__main__":
    main()
