"""Check the one-sided equilibrium expansion and recompute quoted energies.

Run with Python and SymPy in the project. This checks identities, not the
geometric argument or the optimality of the computed trial.
"""
import json
from math import pi
from pathlib import Path

import sympy as sp


def series_test():
    t, nu_s = sp.symbols("delta nu_s", positive=True)
    s, ell = sp.Rational(1, 16), sp.Rational(1, 4)
    x = s + t
    k = s * ell / (1 + s * ell**2)
    k1 = ell / (1 + s * ell**2) ** 2
    pressure = (1 - x) ** 8 / 20

    def truncate(expr, degree=4):
        return sp.expand(sp.series(expr, t, 0, degree + 1).removeO())

    om = truncate(1 / (4 + 40 * (sp.sqrt(x) - sp.Rational(1, 4)) ** 3))
    h = om - ell
    alpha = h.coeff(t, 3)
    assert alpha == -20

    def solve_initial(o):
        # Pi' = -(Pi-p) Omega^2/(1+x Omega^2)
        inv = truncate(1 / (1 + x * o**2))
        coeff = truncate(-o**2 * inv)
        total = pressure.subs(t, 0) + (1 + s * ell**2) * nu_s / 2
        for n in range(4):
            rhs = sp.expand(coeff * (total - pressure)).coeff(t, n)
            total += rhs * t ** (n + 1) / (n + 1)
        return total, truncate(2 * (total - pressure) * inv)

    pi_in, nu_in = solve_initial(ell)
    pi_out, nu_out = solve_initial(om)
    d_pi = sp.expand(pi_out - pi_in)
    d_uu = truncate(nu_out * (1 + k * h) ** 2 - nu_in)
    d_uw = truncate(nu_out * (1 + k * h) * h)
    d_ww = truncate(nu_out * h**2, 5)
    assert d_pi == -ell * nu_s * alpha * t**4 / (4 * (1 + s * ell**2))
    assert d_uu == -sp.Rational(5, 2) * k1 * nu_s * alpha * t**4
    assert truncate(d_uw, 3) == nu_s * alpha * t**3 and d_ww == 0
    E, g0, gx, H, P = sp.symbols("E g0 gx H P")
    # H = X_uw dot X_x, P = J_x / J at the material surface
    residual = sp.expand(2 * d_uw * H
        - sp.diff(d_uu * E + 2 * d_uw * (g0 + t * gx), t) / 2
        + 2 * P * d_uw * g0)
    assert residual.coeff(t, 2) == -3 * nu_s * alpha * g0
    order3 = sp.cancel(residual.subs(g0, 0).coeff(t, 3) / (nu_s * alpha))
    assert sp.expand(order3 - 2 * H - 5 * k1 * E + 4 * gx) == 0
    E0 = 1 + s * ell**2
    assert order3.subs({E: E0, H: -ell / (2 * E0), gx: ell / E0}) == 0
    # Check C_s for the identity map using the radial equilibrium ODE.
    b, px = sp.symbols("b px", positive=True)
    bx = -(px / b + b * ell**2) / E0
    C = -bx / b**2 - px / (b**3 * E0)
    assert sp.simplify(C - ell**2 / (b * E0)) == 0
    print("Exact coefficients verified. h =", h, ", k =", k, ", k1 =", k1)
    print("Residual after g(s)=0, divided by alpha*nu_s at order 3:", order3)


def energies():
    root = Path(__file__).resolve().parent / "results" / "m3"

    def read(name):
        return json.loads((root / (name + ".json")).read_text())

    bound = read("bound")
    candidate = read("peak_candidate_verification")
    base = candidate["checks"][-1]
    core = read("core")["checks"][-1]
    unit = pi * 1e7
    w0 = unit * bound["w0"]
    trial = -(base["dU"] + base["dBz"] + base["dBt"] + base["dBr"]) * unit
    net = -(core["dU_J"] + core["dBz_J"] + core["dBt_J"] + core["dBr_J"])
    upper = unit * (bound["w0"] - bound["lower_w"])
    assert abs(w0 - candidate["W0_J"]) < 1e-6
    assert abs(trial - base["release_J"]) < 1e-6
    assert abs(net - core["net_J"]) < 1e-6
    assert abs(net - trial - core["gain_J"]) < 1e-6
    assert abs(upper - candidate["upper_J"]) < 1e-6
    print("One period in J. W0, trial release, fixed-exterior limit, upper estimate")
    print([round(z, 7) for z in (w0, trial, net, upper)])
    print("Percent of W0", [100 * z / w0 for z in (trial, net, upper)])
    print("Relative force RMS", (base["force2"] / base["pressure2"])**0.5)
    print("Interface pressure samples in Pa", [core["jump_" + k] / (4e-7*pi)
                                             for k in ("min", "max")])
    print("Constant-pitch equilibrium lower bound if stable",
          1 + 1.5 * (5 / 8 * (2**1.6 - 1)) ** (5/3))


if __name__ == "__main__":
    series_test()
    energies()
