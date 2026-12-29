"""Pressure correction constrained by periodicity and a stationary wall."""
from closures import smooth, force
from iterate import ell, g, hq, np


def balance(c, it=4, cor=0, sup=(0.18, 0.09, 0.33, 0.10)):
    S, M = c.S, c.M
    y, u, r, br, bt, bz, p, rho, Pi = c.vals(S, M)
    # First radial virtual work with the current angular map
    Pi, ta, K = c.radial(S, M)
    ta += Pi[:1] - ta[:1]
    ta = ta + cor
    e = Pi - ta
    w = S / K
    H = smooth((c.x - sup[0]) / sup[1]) * smooth((sup[2] - c.x) / sup[3])
    H /= c.intx(H)
    a = (c.b * (bz + ell * r * bt) + g * p * S / M) / K
    ratio = smooth((c.x - c.ax) / 0.32)
    C = c.intx(w * ratio)
    for k in range(it):
        d = c.intx(e * w)
        d0 = c.intx(H * a)
        shift = (d / d0).sum() / (C / d0).sum()
        b = -(d - shift * C) / d0
        R = H * b
        S1 = S + w * (e - shift * ratio) + a * R
        M1 = M + R
        if min(S1.min(), M1.min(), (c.T + R).min()) <= 0:
            raise ValueError("loss of positivity")
        Pi1, _, _ = c.radial(S1, M1)
        e += Pi1 - ta - shift * ratio
    return S1, M1


from scipy.sparse import diags
from scipy.interpolate import BSpline


def proj(c, S, M, K=16, N=26):
    force(c, S, M)
    R, U, Y, f = [c.last[k] for k in ("R", "U", "Y", "f")]
    # Weighted gradient projection in physical radius. Fix the central patch.
    r = np.r_[np.geomspace(0.0032, 0.11, 12), np.linspace(0.125, 1, N)]
    m = 4
    t = np.r_[[r[0]] * m, r, [1.0] * m]

    def basis(a):
        v = BSpline.design_matrix(a.clip(r[0], r[-1]), t, m).tocsr()
        d = BSpline.design_matrix(a.clip(r[0], r[-1]), t[1:-1], m - 1).tocsr()
        w = len(t) - m - 1
        dp = m / (t[m + 1 : -1] - t[1 : -m - 1])
        diff = diags([-dp, dp], [0, 1], shape=(w - 1, w))
        return v[:, m:], (d @ diff).tocsr()[:, m:]

    a, w = hq.rule(r, 9)
    B, D = basis(a)
    B = B.toarray()
    D = D.toarray()
    H = D.T @ ((2 * w * a)[:, None] * D)
    A = B.T @ ((2 * w * a * (4 / a**2 + 0.25))[:, None] * B)
    Q, Z = basis(R.ravel())
    V = c.w * S
    F = V * f[0]
    G = V * (2 * f[1] / R - 0.5 * f[2])
    amp = []
    for k in range(0, K + 1):
        co = np.cos(c.u * k)
        si = np.sin(c.u * k)
        v = Z.T @ (F * co).ravel() - k * (Q.T @ (G * si).ravel())
        z = np.linalg.solve(H + k * k * A, v * (1 if k == 0 else 2))
        amp.append(z)
    corr = np.zeros_like(Y)
    c.projcoef = np.array(amp)
    for lo in range(0, len(Y), 96):
        hi = min(len(Y), lo + 96)
        aux = Q[lo * c.P : hi * c.P] @ c.projcoef.T
        corr[lo:hi] = np.einsum(
            "ijk,kj->ij",
            aux.reshape(hi - lo, c.P, K + 1),
            np.cos(np.arange(K + 1)[:, None] * c.u),
        )
    return corr
