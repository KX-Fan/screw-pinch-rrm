"""Refine the test space at fixed endpoints, and integrate curvature by parts independently."""
import numpy as np
from core import make_state, L, K, E0, U, g, chart, evaluation, Generator
from verify import load_steps, write


def parts(st, c):
    st.diagnostics()
    P1, P2, b1, b2, *_ = st.grads
    y, b, p = st.y, st.b, st.p
    t, P, _, _ = chart(y, K)
    h = st.v / U
    u = -P * evaluation(c, 0, 1, t, h)
    w = U * evaluation(c, 1, 0, t, h)
    # C_v = -B. The stream function in (y,v) is U times the half-width in w times G.
    from numpy.polynomial.chebyshev import chebval2d
    from core import weight

    F = U * chart(y, K)[3] * weight(t)[0] * weight(h)[0] * chebval2d(t, h, c)
    A = (
        K * K * ((1 + L * y) * b**2 + g * p)
        - 2 * K * L * b**2
        - L * b * b1
        + K * (P1 + L * b * b / 2)
    )
    B = K * P2 - L * b * b2

    def total(f):
        return E0 * (st.dv * f).sum()

    return dict(
        direct_A=total(A * u**2),
        direct_B=total(B * u * w),
        by_parts=total(A * u**2 + B * u * w),
        max_B=np.max(abs(B)),
        grad_from_B=-total(np.exp(K * y) * B * F),
        force_work=-total(-(P1 + L * b * b / 2) * u - P2 * w),
    )


def run():
    rows = []
    chosen = []
    for mesh in [(14, 512, 1), (16, 672, 1), (18, 840, 2)]:
        for b in ("smooth", "energy"):
            st = make_state(b, mesh)
            for step in load_steps(b, "main"):
                if step["phase"] == "swap":
                    chosen.append(
                        dict(
                            branch=b,
                            N=mesh[0],
                            P=mesh[1],
                            split=mesh[2],
                            it=step["it"],
                            selected_wpp=step["wpp"],
                            **parts(st, np.array(step["c"]))
                        )
                    )
                st = st.apply(step, step["h"])[0]
            for deg in [(2, 3), (3, 5), (4, 7), (5, 8)]:
                grad, H, I, ev, Z = st.modes(deg=deg, full=True)
                z = Z[:, 0]
                shape = tuple(d + 1 for d in deg)
                z = z / Generator(z.reshape(shape)).bound()
                c = z.reshape(shape)
                m = dict(c=c, k=K)
                plus, minus = [st.apply(m, h, True)["dW"] for h in (0.015, -0.015)]
                row = dict(
                    branch=b,
                    N=mesh[0],
                    P=mesh[1],
                    split=mesh[2],
                    deg_r=deg[0],
                    deg_v=deg[1],
                    dim=len(ev),
                    negative=int(sum(ev < 0)),
                    minlam=ev[0] / E0,
                    gap=np.min(abs(ev / E0)),
                    condI=np.linalg.cond(I),
                    wp=grad @ z,
                    wpp=z @ H @ z,
                    plus=plus,
                    minus=minus,
                    **parts(st, c)
                )
                print(
                    b,
                    mesh,
                    deg,
                    row["negative"],
                    row["wpp"],
                    row["by_parts"],
                    row["max_B"],
                    row["force_work"],
                    flush=True,
                )
                assert row["wpp"] < 0 and plus < 0 and minus < 0
                rows.append(row)
            del st
    write("refinement.csv", rows)
    write("components.csv", chosen)


if __name__ == "__main__":
    run()
