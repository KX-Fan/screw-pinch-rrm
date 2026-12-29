"""Field lines in the sheared exterior of the m=2 continuous RRM solutions."""
import numpy as np
from scipy.fft import dct
from numpy.polynomial.legendre import legvander

from iterate import ell, om


def rows(c, values, radii):
    """Sample values(x,u) at x=r0**2 in the grid's Legendre spectral elements."""
    r = np.asarray(radii, float)
    if r.ndim != 1 or not np.all((0.25 <= r) & (r <= 1.0)):
        raise ValueError("Expected exterior material radii between 0.25 and 1")
    x = r**2
    cell = np.searchsorted(c.kn, x, side="right").clip(1, len(c.kn) - 1) - 1
    z = 2 * (x - c.kn[cell]) / np.diff(c.kn)[cell] - 1
    V = legvander(c.z, c.N - 1)
    weights = np.linalg.solve(V.T, legvander(z, c.N - 1).T).T
    local = values[cell[:, None] * c.N + np.arange(c.N)]
    ans = np.einsum("ij,ijk->ik", weights, local)
    # Use the actual nodal values at the fixed wall.
    ans[r == 1] = values[-1]
    return ans


def _series(samples):
    co = dct(samples) / len(samples)
    co[0] *= 0.5
    # Trim only the high-frequency roundoff tail, including none for a constant.
    nz = np.flatnonzero(abs(co) > 2e-15)
    return co[: (nz[-1] + 1 if nz.size else 1)]


def _invert(T, target):
    """Invert the monotone integral of the even periodic T using its cosine series."""
    co = _series(T)
    k = np.arange(1, len(co))
    sine = co[1:] / k
    if np.min(T) <= 0 or abs(co[0] - 1) > 1e-10:
        raise ValueError("Nonpositive T or axial flux mismatch")
    # Midpoint quadrature supplies only the initial guess for safeguarded Newton.
    cumulative = np.r_[0.0, np.cumsum(np.r_[T, T[::-1]])] * np.pi / len(T)
    v = np.interp(target, cumulative, np.linspace(0, 2 * np.pi, len(cumulative)))
    lo, hi = np.zeros_like(v), np.full_like(v, 2 * np.pi)
    for _ in range(55):
        a = np.outer(v, k)
        error = co[0] * v + np.sin(a) @ sine - target
        if np.max(np.abs(error)) < 3e-14:
            return v
        lo = np.where(error < 0, v, lo)
        hi = np.where(error > 0, v, hi)
        step = v - error / (co[0] + np.cos(a) @ co[1:])
        v = np.where((step < lo) | (step > hi), (lo + hi) / 2, step)
    raise ArithmeticError("Field-line angle inversion did not converge")


def field_lines(c, S, M, radii, n=401):
    """Return physical (x/a,y/a) with shape (len(radii), n, 2) over 0<=Z/Lz<=1.

    At fixed exterior x=r0**2, set v=-u=Z/2-2*Theta. The exact field gives
    T dv/dZ = -2h, where h=Omega(x)-1/4. Since T is even in u and has
    unit mean, the flux angle integral from 0 to v of T is -2h Z.
    Its inverse gives the orbit of the line starting at Theta=0, Z=0.
    """
    r = np.asarray(radii, float)
    z = np.linspace(0, 4 * np.pi, n)
    Y = rows(c, c.last["Y"] if hasattr(c, "last") else c.geometry(S)[0], r)
    T = rows(c, c.T + (M - c.M), r)
    paths = np.empty((len(r), n, 2))
    for j, h in enumerate(om(r**2) - ell):
        v = _invert(T[j], -2 * h * z)
        theta = ell * z - v / 2
        co = _series(Y[j])
        radius = np.sqrt(np.cos(np.outer(v, np.arange(len(co)))) @ co)
        paths[j] = radius[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))
    return paths


def check_lines(c, S, M, radii):
    """Check the radius and straight angle, then integrate the sampled B independently."""
    from scipy.fft import dst
    from scipy.integrate import solve_ivp

    r = np.asarray(radii, float)
    xy = field_lines(c, S, M, r)
    z = np.linspace(0, 4 * np.pi, xy.shape[1])
    th = np.unwrap(np.arctan2(xy[:, :, 1], xy[:, :, 0]), axis=1)
    R = np.linalg.norm(xy, axis=2)
    k = np.arange(c.P)

    def cosine(values):
        a = dct(rows(c, values, r), axis=1) / c.P
        a[:, 0] *= 0.5
        return a

    T = cosine(c.T + (M - c.M))
    Y = cosine(c.last["Y"])
    br = dst(rows(c, c.last["br"], r), axis=1) / c.P
    br[:, -1] *= 0.5
    bt, bz = cosine(c.last["bt"]), cosine(c.last["bz"])
    errors = []
    for i, ri in enumerate(r):
        v = 2 * (ell * z - th[i])
        V = np.outer(v, k)
        correction = v * (T[i, 0] - 1) + np.sin(V[:, 1:]) @ (T[i, 1:] / k[1:])
        q = 2 + 20 * (ri - 0.25) ** 3
        turns = (th[i] - 0.5 * correction) / (2 * np.pi)
        turn_err = np.max(np.abs(turns - z / (4 * np.pi * q)))
        radial_err = np.max(abs(R[i] - np.sqrt(np.cos(V) @ Y[i])))

        def rhs(zi, state):
            radius, theta = state
            u = 2 * (theta - ell * zi)
            cc = np.cos(k * u)
            return np.array([np.sin((k + 1) * u) @ br[i], cc @ bt[i] / radius]) / (
                cc @ bz[i]
            )

        sol = solve_ivp(
            rhs, (0, z[-1]), [R[i, 0], 0], method="DOP853",
            rtol=2e-12, atol=2e-14, t_eval=z,
        )
        assert sol.success
        ode_err = np.max(abs(sol.y - np.array([R[i], th[i]])))
        errors.append([radial_err, turn_err, ode_err])
    maxima = np.max(errors, axis=0)
    assert np.all(maxima < [1e-10, 1e-10, 1e-8]), maxima
    return maxima


if __name__ == "__main__":
    from run import build, force, plans

    for name, plan in {"start": [], **plans}.items():
        c, S, M = build(plan, (16, 768, 2))
        force(c, S, M)
        errs = check_lines(c, S, M, [0.32, 0.43, 0.52, 0.65, 0.8, 0.95, 1.0])
        print(name, "max |dr|, |dturns|, |dODE|", errs, flush=True)
        del c, S, M
