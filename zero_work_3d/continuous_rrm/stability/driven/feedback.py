"""Local energy-curvature feedback and joint force/energy correction."""
import numpy as np
from scipy.linalg import eigh, null_space
from core import K, DEG, L, U, E0, g, Generator, chart, basis


def residual(st, deg=DEG, k=K):
    """Gauss-Newton matrix for the force norm, half-squared norm gradient, W gradient."""
    st.diagnostics()
    P1, P2, b1, b2, p1, p2 = st.grads
    y, vol, bz, p = st.y, st.dv, st.b, st.p
    kap = (1 + L * y) * bz**2 + g * p
    Ky = L * bz**2 + 2 * (1 + L * y) * bz * b1 + g * p1
    Kv = 2 * (1 + L * y) * bz * b2 + g * p2
    A = P1 + L * bz**2 / 2
    D = P2
    E = L * bz**2 / 2
    w = 4 / y + 0.25
    M = (deg[0] + 1) * (deg[1] + 1)
    H = np.zeros((M, M))
    f = np.zeros(M)
    grad = np.zeros(M)
    t, P, m, l = chart(y, k)
    h = st.v / U
    for ix in range(0, len(y), 4096):
        q = slice(ix, ix + 4096)

        def outer(A, B):
            return (A[:, :, None] * B[:, None, :]).reshape(len(A), -1)

        a, b, d = basis(t[q], deg[0])
        x, z, v = basis(h[q], deg[1])

        def r(x):
            return x[q, None]

        dy = -r(P) * outer(a, z)
        yy = k * dy - outer(b, z)
        yv = -r(P) * outer(a, v) / U
        vy = U * outer(d, x) / r(P)
        vv = outer(b, z)
        div = k * dy
        dA = (
            r(L * bz * b1 - k * (Ky + L * bz**2)) * dy
            + r(E - P1 - k * kap) * yy
            - r(P2) * vy
        )
        dD = r(L * bz * b2 - k * Kv) * dy + r(E - P1 - k * kap) * yv - r(P2) * vv
        dA += r(A) * (0.5 * div + 0.5 * dy / r(y))
        dD += r(D) * (0.5 * div - 2 * dy / r(w * y**2))
        u = r(vol * 4 * y)
        v = r(vol * w)
        H += dA.T @ (u * dA) + dD.T @ (v * dD)
        f += dA.T @ (u[:, 0] * A[q]) + dD.T @ (v[:, 0] * D[q])
        grad += E0 * dy.T @ (vol * (E - L / 2 - k * (st.Pi - 0.55 + L * y / 2)))[q]
    return H, f, grad


def first_order(st):
    """Use the same 24 coefficients and regularized force metric, with W' only."""
    R, f, grad = residual(st)
    z = -np.linalg.solve(R + 1.0e-14 * np.eye(len(f)), grad)
    shape = tuple(i + 1 for i in DEG)
    z = z / Generator(z.reshape(shape)).bound()
    return dict(c=z.reshape(shape).tolist(), k=K, wp=z @ grad, f1=f @ z, f2=z @ R @ z)


def exchange(st, strict):
    grad, H, I, values, Z = st.modes(full=True)
    R, f, slope = residual(st)
    assert np.max(abs(slope - grad)) < 1.0e-9
    N = null_space(grad[None, :])
    ev, V = eigh(N.T @ H @ N, N.T @ (R + np.eye(len(f)) * 1.0e-14) @ N)
    if ev[0] >= 0:
        return None
    if strict:
        A = Z[:, values < 0]
        z = -A @ np.linalg.solve(A.T @ R @ A, A.T @ f)
    else:
        z = N @ V[:, 0]
        if f @ z > 0:
            z = -z
    z = z / Generator(z.reshape((4, 6))).bound()
    return dict(
        c=z.reshape((4, 6)).tolist(),
        k=K,
        wp=z @ grad,
        wpp=z @ H @ z,
        lam=(z @ H @ z) / (z @ I @ z) / E0,
        negative=int(np.sum(values < 0)),
        f1=f @ z,
        f2=z @ R @ z,
        minlam=values[0] / E0,
    )


def relaxation(st, strict):
    R, f, grad = residual(st, (5, 8))
    R += np.eye(len(f)) * np.diag(R).max() * 1.0e-7
    A = np.linalg.solve(R, grad)
    B = np.linalg.solve(R, f)
    v = np.sqrt((f @ B) / (grad @ A)) * A
    for penalty in [1.0] if strict else [1.2, 1.0, 0.95, 0.85]:
        z = -B - penalty * v
        z = z / Generator(z.reshape((6, 9))).bound()
        if f @ z < 0 and grad @ z < 0:
            yield dict(
                c=z.reshape((6, 9)).tolist(),
                k=K,
                wp=z @ grad,
                f1=f @ z,
                f2=z @ R @ z,
                penalty=penalty,
            )
