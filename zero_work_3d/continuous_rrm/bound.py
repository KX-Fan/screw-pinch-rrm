"""Project the core hoop force against divergence-free virtual displacements.
Uses only Bz and geometry in the prediction. Checks work against all force components.
"""
from run import build, smooth, energy, force, np, ell, s, here, json
from scipy.interpolate import BSpline
from scipy.linalg import solve


def dual(plan, n, P, split, nr=11, m=8):
    c, S, M = build(plan, (n, P, split))
    d = force(c, S, M)
    q = c.core
    Y, U, R, t, f = [c.last[k] for k in ("Y", "U", "R", "bz", "f")]
    x = c.x[q, 0]
    f = f[:, q]
    Y, U, R, t, S = [v[q] for v in (Y, U, R, t, S)]
    r = np.unique(
        np.r_[c.ax, np.geomspace(c.ax * 3, 0.009, 5), np.linspace(0.012, s, nr)]
    )
    knots = np.r_[[r[0]] * 3, r, [s] * 3]
    B = BSpline(knots, np.eye(len(knots) - 4), 3)
    V = B(x)[:, 2:-2]
    D = B(x, 1)[:, 2:-2]
    # Test transverse divergence-free displacements with sine harmonics in u.
    k = np.arange(1, m + 1)[:, None]
    co = k * np.cos(k * c.u)
    si = np.sin(k * c.u)
    W = c.w[q] * S

    def pair(a, b, v):
        return np.einsum("il,ij,ih->ljh", a, v, b, optimize=True)

    def vector(v, a, angle):
        return ((v @ angle.T).T @ a).ravel()

    def block(a, b, ang1, ang2, weight):
        vv = weight @ (ang1[:, None, :] * ang2[None, :, :]).reshape(m * m, -1).T
        terms = pair(a, b, vv)
        return (
            terms.reshape(V.shape[1], m, m, V.shape[1])
            .transpose(1, 0, 2, 3)
            .reshape(m * V.shape[1], -1)
        )

    # xi_R=2/R (G_u-U G_x/S), xi_theta=-2R G_x/S, xi_z=0
    a = 2 / R
    b = -a * U / S
    h = -2 * R / S
    mixed = block(V, D, co, si, W * a * b)
    matrix = (
        block(V, V, co, co, W * a**2)
        + mixed
        + mixed.T
        + block(D, D, si, si, W * (b**2 + h**2))
    )

    def dot(fr, ft):
        return vector(W * fr * a, V, co) + vector(W * (fr * b + ft * h), D, si)

    rhs = dot(-(ell**2) * R * t**2, 0)
    xi = solve(matrix, rhs, assume_a="pos")
    norm = np.sqrt(xi @ matrix @ xi)
    direct = dot(f[0], f[1]) @ xi / norm
    return dict(
        mesh=[n, P, split],
        basis=[nr, m],
        projection=norm,
        by_force=direct,
        core=d["core_force"],
        total=d["force"],
    )


if __name__ == "__main__":
    result = {}
    for key, p in [("smooth", smooth), ("energy", energy)]:
        result[key] = []
        for n, P, split in [(12, 432, 1), (16, 672, 1), (18, 880, 2)]:
            r = dual(p, n, P, split)
            print(key, r, flush=True)
            result[key].append(r)
    (here / "bound.json").write_text(json.dumps(result, indent=2) + "\n")
