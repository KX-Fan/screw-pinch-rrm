"""Axial/poloidal scan for the static equilibrium in profiles_gen.ipynb.

Run from constant_pitch. Uses only the analytic profile and the independently
checked equilibrium ODE. No M3D-C1 outputs, empirical damping or fitted inputs.
Each mode uses positive real growth, not the full oscillatory spectrum.
"""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.linalg.lapack import dpttrf
from scipy.special import roots_legendre
from m3_audit import q, p, dp, dq, gam, wprime, total_equilibrium
from m3_linear_cross import Cross

out = Path(__file__).resolve().parent / "results/m3"
out.mkdir(parents=True, exist_ok=True)
eq = total_equilibrium()


class Radial:
    """Linear radial elements with pointwise tangential elimination at s>0."""

    def __init__(self, N=512, resonance=None):
        x, g = roots_legendre(4)
        self.N = N
        self.t = (x + 1) / 2
        self.nodes = np.linspace(0, 1, N + 1)
        if resonance is not None:
            # Resolve thin off-plateau resonances on two graded half-grids.
            rs = resonance
            z = np.linspace(0, 1, N // 2 + 1)
            s = np.sinh(10 * z) / np.sinh(10)
            self.nodes = np.r_[rs * (1 - s[:0:-1]), rs + (1 - rs) * s]
        width = np.diff(self.nodes)[:, None]
        self.r = r = self.nodes[:-1, None] + self.t[None, :] * width
        self.weight = g[None, :] * r * width / 2
        self.h = h = eq(r.ravel()).reshape(r.shape)
        self.A = np.sqrt(h)
        self.b = 2 * q(r) * self.A
        self.hp = wprime(r, h)
        self.gp = gam * p(r)
        self.u = np.array([1 - self.t, self.t])[:, None, :]
        self.L = np.array([-1.0, 1.0])[:, None, None] / width + self.u / r

    def mode(self, m, n):
        assert m >= 0 and (m or n)
        r, A, b = self.r, self.A, self.b
        k = -0.5 * n
        H = np.hypot(m / r, k)
        a, c = m / (r * H), k / H
        F = A * (m - n * q(r))
        C = b * a - r * A * c
        T = -2 * A * c
        U = F**2 - 4 * self.h - r * self.hp
        # Scalar coefficients of u and L in the tangentially minimized form.
        uu = U + 4 * self.h * a**2
        ul = -2 * A * a * F / H
        ll = (F / H) ** 2
        ix = 0 if m == 1 else 1
        L = self.L
        u = self.u

        def tri(s):
            t = s / (s + F * F)
            z = s / (H * H)
            inv = 1 / (self.gp + t * C * C + z)
            # (T u - C D)^2 t + gamma p D^2 + z (L-D)^2
            X = uu + s + t * T * T * (self.gp + z) * inv
            Y = ul - t * T * C * z * inv
            Z = ll + z * (self.gp + t * C * C) * inv

            def entry(i, j):
                return np.sum(
                    self.weight
                    * (
                        X * u[i] * u[j]
                        + Y * (u[i] * L[j] + L[i] * u[j])
                        + Z * L[i] * L[j]
                    ),
                    axis=1,
                )

            d = entry(0, 0)
            d[1:] += entry(1, 1)[:-1]
            return d[ix:], entry(0, 1)[ix:-1]

        def rate(cutoff=1.0e-5, profile=False):
            def positive(v):
                return dpttrf(*tri(v * v), overwrite_d=1, overwrite_e=1)[-1] == 0

            if positive(cutoff):
                return 0.0
            lo, hi = cutoff, 0.15
            assert positive(hi)
            for _ in range(38):
                mid = (hi + lo) / 2
                if positive(mid):
                    hi = mid
                else:
                    lo = mid
            v = (lo + hi) / 2
            if not profile:
                return v
            s = v * v
            d, e = tri(s)
            # Equilibrate diagonal to keep the lowest-eigenvector residual small.
            scale = np.sqrt(d)
            ev, x = eigh_tridiagonal(
                d / d, e / (scale[1:] * scale[:-1]), select="i", select_range=(0, 0)
            )
            nodes = np.pad(x[:, 0] / scale, (ix, 1))
            peak = np.argmax(abs(nodes))
            nodes /= nodes[peak]
            ur = nodes[:-1, None] * u[0] + nodes[1:, None] * u[1]
            lr = nodes[:-1, None] * L[0] + nodes[1:, None] * L[1]
            t = s / (s + F**2)
            z = s / H**2
            D = (t * C * T * ur + z * lr) / (self.gp + t * C * C + z)
            P = (lr - D) / H
            Z = -F * (C * D - T * ur) / (s + F**2)
            V = a * P - c * Z
            W = c * P + a * Z
            norm = ur * ur + V * V + W * W
            D1 = lr - m * V / r - k * W
            E = (
                U * ur**2
                + (F * V + r * A * D1 - 2 * A * ur) ** 2
                + (F * W + b * D1) ** 2
                + self.gp * D1**2
            )
            Ap = self.hp / (2 * A)
            bp = 2 * (dq(r) * A + q(r) * Ap)
            bt = -F * V - r * A * D1 - r * Ap * ur
            bz = -F * W - b * D1 - bp * ur
            curlform = (
                (F * ur) ** 2
                + bt**2
                + bz**2
                + self.gp * D1**2
                + dp(r) * D1 * ur
                + ur * ((2 * A + r * Ap) * (bt - F * V) + bp * (bz - F * W))
            )
            I = lambda x: np.sum(self.weight * x)
            check = np.sqrt(-I(curlform) / I(norm))
            assert abs(check - v) < 2e-9 and np.max(abs(E - curlform)) < 5e-12
            info = dict(
                m=m,
                n=n,
                rate=v,
                curl_check=check,
                peak_r=self.nodes[peak],
                kinetic_inside=I(norm * (r <= 0.25)) / I(norm),
                compression=I(D1**2) / I(norm),
                core_Q=I(E * (r <= 0.25)),
                outside_Q=I(E * (r > 0.25)),
                inertia=I(norm),
            )
            return info, nodes

        return rate


def run():
    # Both helicities are covered by m>=0 and n of both signs.
    # (0,0) is nonnegative by integration by parts.
    rows = []
    pairs = [(m, n) for n in range(-12, 13) for m in range(0, 129)]
    for N in [256, 512]:
        model = Radial(N)
        vals = np.array([model.mode(m, n)() if m or n else 0.0 for m, n in pairs])
        rows.append(vals)
        print(
            N,
            "growing >1e-5",
            np.sum(vals > 0),
            "max",
            pairs[np.argmax(vals)],
            np.max(vals),
        )
    ix = np.flatnonzero(np.maximum(*rows) > 0)
    print("Detected", [(pairs[i], round(rows[1][i], 6)) for i in ix])
    spectral = Cross(256, 5, 11)
    refined = np.zeros(len(pairs))
    # Re-scan the entire nonaxisymmetric window in fifth-order elements.
    # Also probe every isolated resonance inside the negative Suydam interval.
    fine = Radial(4096)
    for i, (m, n) in enumerate(pairs):
        if m:
            if not spectral.make(m, n)(1.0e-10):
                refined[i] = spectral.solve(m, n)
        elif n:
            refined[i] = fine.mode(m, n)()
    narrow = []
    for n in range(7, 13):
        m = 2 * n + 1
        rs = 0.25 + (1 / (20 * n)) ** (1 / 3)
        vals = [Radial(N, rs).mode(m, n)(cutoff=1.0e-8) for N in (1024, 2048, 4096)]
        i = pairs.index((m, n))
        narrow.append(dict(n=n, m=m, rs=rs, uniform_P5=refined[i], graded_P1=vals))
        if vals[-1] > refined[i]:
            refined[i] = vals[-1]
    print(narrow)
    # Convergence of a short-wavelength comparison on two different branches.
    high = [
        dict(m=m, n=n, growth=[Cross(N, 5, 11).solve(m, n) for N in (512, 1024, 2048)])
        for m, n in [(122, 61), (124, 62), (126, 63), (701, 350), (2401, 1200)]
    ]
    print(high)
    assert max(refined) == refined[pairs.index((24, 12))]
    xx = refined > 0
    print("Refined positives", sum(xx))
    np.savetxt(
        out / "linear_scan.csv",
        np.column_stack([pairs, *rows, refined]),
        fmt=["%d", "%d"] + ["%.12g"] * 3,
        delimiter=",",
        header="m,n,P1_N256,P1_N512,refined_rate",
        comments="",
    )
    major = [1, 2, 3, 4, 5, 6, 12, 62]
    conv = []
    for N in [512, 1024, 2048, 4096]:
        model = Radial(N)
        rates = [model.mode(2 * n, n)() for n in major]
        conv.append(dict(N=N, rates=rates))
        print("convergence", N, rates)
    prof = [model.mode(n * 2, n)(profile=True) for n in major]
    np.savetxt(
        out / "linear_profiles.csv",
        np.array([np.linspace(0, 1, model.N + 1)] + [z[1] for z in prof]).T,
        fmt="%.12g",
        header="r_over_a," + ",".join(f"u_{2*n}_{n}" for n in major),
        comments="",
        delimiter=",",
    )
    # Independent check of the trial from m3_audit.md.
    r = model.r
    u = np.where(r < 0.25, 4 * r * (1 - 16 * r * r) ** 3, 0)
    trial = -np.sum(model.weight * r * model.hp * u * u)
    assert abs(trial + 5.56843857114e-7) < 2e-17
    block = [
        dict(n=n, m=2 * n, rate=refined[pairs.index((2 * n, n))]) for n in range(1, 13)
    ]
    for v in block:
        n = v["n"]
        assert v["rate"] == max(refined[i] for i, j in enumerate(pairs) if j[1] == n)
    ref = [spectral.solve(2 * n, n) for n in major]
    assert np.max(abs(np.array(ref[:7]) - conv[-1]["rates"][:7])) < 1e-6
    report = dict(
        units="a/v_A (time), v_A/a (amplitude growth)",
        scan=dict(
            count=len(pairs),
            m=[0, 128],
            n=[-12, 12],
            threshold=1e-5,
            positive_count=int(sum(xx)),
        ),
        peak_by_n=block,
        narrow=narrow,
        high_n=high,
        relative_increase_42=ref[1] / ref[0] - 1,
        trial_Q=trial,
        profile_modes_n=major,
        convergence=conv,
        reference=ref,
        profiles=[z[0] for z in prof],
    )
    (out / "linear.json").write_text(json.dumps(report, indent=2) + "\n")
    print("increase", report["relative_increase_42"])
    print(*report["profiles"][:3], sep="\n")


if __name__ == "__main__":
    run()
