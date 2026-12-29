"""Refine the resolved radial and angular scales of the (2,1) trial."""
from m3_verify import *


def grid(a):
    k = np.array(a["kn"])
    return np.unique(
        np.r_[k, 0.5 * (k[1:] + k[:-1])[(k[:-1] > 0.002) & (k[:-1] < 0.26)]]
    )


def prolong(a, kn, L):
    k = np.array(a["kn"])
    B = hq.basis(k, a["k"])
    b = BSpline(B.t, B.c @ np.array(a["coefficients"]), B.k)
    q = hq.basis(kn, a["k"])
    pts, _ = hq.rule(kn, 6)
    fine = np.linalg.lstsq(q(pts), b(pts), rcond=None)[0]
    assert np.max(abs(q(pts) @ fine - b(pts))) < 1e-12
    return np.pad(fine, ((0, 0), (0, L - a["L"])))


def run():
    a = read("star21_L28")
    k = grid(a)
    for L, P, N, pen, floor, steps in [
        (32, 161, 6, 1e-7, 1e-5, 550),
        (36, 201, 6, 3.0e-8, 1.0e-5, 900),
        (48, 248, 6, 2.0e-8, 1.0e-5, 1200),
        (60, 312, 6, 1.0e-8, 8e-6, 1100),
    ]:
        q = Shape(k, 2, 1, L=L, N=N, P=P, delta=1e-4)
        y = prolong(a, k, L)
        b = q.fit(y, Nit=steps, penalty=pen, margin=0.005, floor=floor)
        guard = hq.lower(q, b, P=3072, sub=14)
        print(guard, flush=True)
        # Preserve the preceding admissible map when a proposed update exits the domain.
        if guard["S_lower"] < 0.003:
            lb = hq.lower(q, y, P=3072, sub=14)["S_lower"]
            b = y + (b - y) * max(0.0, (lb - 0.003) / (lb - guard["S_lower"]))
        temp = dict(
            m=2,
            n=1,
            L=L,
            k=q.k,
            kn=k.tolist(),
            delta=q.delta,
            coefficients=b.tolist(),
            enthalpy=1.0,
        )
        gd = hq.lower(q, b, P=4096, sub=20)
        gd.update(j_lower=gd.pop("J_lower"), j_upper=gd.pop("J_upper"))
        temp.update(guard=gd)
        if gd["S_lower"] <= 0:
            continue
        r = check(temp, 16, 512)
        print(r, flush=True)
        a = temp
        (root / f"fine{L}.json").write_text(json.dumps(temp, indent=2) + "\n")


if __name__ == "__main__":
    run()
