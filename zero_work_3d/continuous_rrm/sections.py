"""Extract material contours, radial profiles and pressure cuts in physical coordinates."""
import contourpy
import numpy as np
from scipy.fft import dct
from run import build, smooth, energy, force, here, s
from exterior import rows, field_lines

radii = [0.045, 0.095, 0.145, 0.19, 0.22, 0.25, 0.32, 0.43, 0.52, 0.65, 0.8, 0.95, 1.0]


def edges(A):
    coeff = dct(A, axis=1) / (A.shape[1])
    coeff[:, 0] /= 2
    return np.column_stack((coeff.sum(1), A, coeff @ ((-1.0) ** np.arange(A.shape[1]))))


def contours(c, S, levels=radii):
    idx = np.unique(c.x[:, 0], return_index=True)[1]
    # In the core x_source(x,u) can turn back. Outside, x_source=x and a
    # direct evaluation at fixed x includes the endpoint at the circular wall.
    Y = c.last["Y"]
    assert np.max(abs(Y[-1]-1)) < 1.e-11 and np.max(abs(c.last["br"][-1])) < 1.e-11
    assert np.max(abs(c.labels[~c.core]-c.x[~c.core])) < 1.e-13
    idx = idx[c.x[idx, 0] <= s]
    y = edges(Y[idx])
    label = edges(c.labels[idx])
    assert np.all(np.diff(y, axis=0) > 0)
    u = np.r_[0.0, c.u, np.pi]
    cs = contourpy.contour_generator(x=np.broadcast_to(u, y.shape), y=y, z=label)
    ext = [v for v in levels if v >= 0.25]
    outer = dict(zip(ext, edges(rows(c, Y, ext)))) if ext else {}
    items = []
    for v in levels:
        if v in outer:
            a = np.column_stack((u, outer[v]))
        else:
            chunks = cs.lines(v * v)
            assert len(chunks) == 1, (v, len(chunks))
            a = chunks[0]
        if a[0, 0] > a[-1, 0]:
            a = a[::-1]
        assert a[0, 0] == 0 and abs(a[-1, 0] - np.pi) < 1.0e-9
        # One quadrant, mirror first about the vertical axis and then through the origin.
        t = a[:, 0] * 0.5
        p = np.column_stack([np.cos(t), np.sin(t)]) * np.sqrt(a[:, 1:])
        p = np.vstack([p, p[-2::-1] * [-1, 1]])
        p = np.vstack([p, -p[1:]])
        items.append(p)
        print(
            v,
            "radii",
            a[:, 1].min() ** 0.5,
            a[:, 1].max() ** 0.5,
            "turnbacks",
            np.sum(np.diff(t) < 0),
            "n",
            len(a),
        )
    return items


def compact(path, n=420):
    t = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1).cumsum()]
    return np.array(
        [np.interp(np.arange(n) * t[-1] / n, t, z) for z in path.T]
    ).T.round(7)


def profile(c, i):
    r = c.last["R"][:, i]
    idx = np.unique(c.x[:, 0], return_index=True)[1]
    env = dict(
        r=r[idx],
        p=c.last["p"][idx, i],
        rho=c.last["rho"][idx, i],
        bz=c.last["bz"][idx, i],
        br=c.last["br"][idx, i],
        bt=c.last["bt"][idx, i],
        force=c.last["force"][idx, i],
        grad=c.last["grad"][idx, i],
        r0=np.sqrt(c.labels[idx, i]),
        x=c.x[idx, 0],
    )
    return env


def sample(name, plan, grid=(16, 768, 2), save_state=False):
    c, S, M = build(plan, grid)
    d = force(c, S, M)
    curves = contours(c, S)
    out = {f"curve{i}": v for i, v in enumerate(curves)}
    out["radii"] = np.array(radii)
    outside = [i for i, r in enumerate(radii) if r > 0.25]
    paths = field_lines(c, S, M, [radii[i] for i in outside], n=1001)
    for i, path in zip(outside, paths):
        assert np.linalg.norm(path[0] - curves[i][0]) < 1.e-10
        out[f"line{i}"] = path
    jmax = int(np.unravel_index(c.last["grad"].argmax(), c.last["grad"].shape)[1])
    for m, j in enumerate([jmax, 0, round(c.P * 0.2), round(c.P * 0.48), c.P - 1]):
        P = profile(c, j)
        edge = np.nonzero(P["x"] == s)[0][0]
        if m == 0:
            print(
                "peak and core edge",
                P["r"][P["grad"].argmax()],
                P["r"][edge],
                P["p"][edge],
                c.u[j],
            )
        for k, z in P.items():
            out[f"{k}{m}"] = z
        out[f"u{m}"] = c.u[j]
        out[f"edge{m}"] = edge
    if name == "smooth" and save_state:
        # Export the full sampled state with a symmetry half-period in u.
        idx = np.unique(c.x[:, 0], return_index=True)[1]
        np.savez_compressed(
            here / "state_smooth.npz",
            x=c.x[idx, 0],
            u=c.u,
            **{
                k: val[idx]
                for k, val in dict(
                    Y=c.last["Y"],
                    S=S,
                    M=M,
                    T=c.T + M - c.M,
                    x_source=c.labels,
                    p=c.last["p"],
                    rho=c.last["rho"],
                    B_R=c.last["br"],
                    B_theta=c.last["bt"],
                    B_z=c.last["bz"],
                ).items()
            },
        )
    np.savez_compressed(here / f"{name}_cuts.npz", **out)


if __name__ == "__main__":
    for key, plan in [("smooth", smooth), ("energy", energy), ("start", [])]:
        sample(key, plan)
