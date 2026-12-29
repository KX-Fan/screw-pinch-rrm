"""Reproduce the continuous restack–relax study. Run with Python from mercier_3d."""
import gc, csv, json
import numpy as np
from iterate import Grid, E0, W0, ell, g, load, s, fs, maxabs, here, p0, F
from closures import force
from correct import proj, balance


def op(d, *a):
    return (d, tuple(zip(a[::2], a[1::2])))


# Reproducible step schedules selected after low-resolution trial scans.
smooth = [(op(0, -0.119, 1, 0.081, 2), 0.005)] * 4 + [
    (op(2, -0.36, 1, 0.2592, 2), 0.003)
] * 2
# Six extra steps that reduced both force RMS and the peak pressure gradient
# in refine.py. Geometry corrections are recomputed at each step.
smooth += [
    (op(d, -0.025, k, 0.025 * q, l), 0.0)
    for d, k, l, q in (
        (0, 1, 4, 1.6),
        (0, 2, 4, 1.05),
        (2, 1, 4, 1.6),
        (1, 1, 6, 1.6),
        (1, 1, 5, 1.6),
        (1, 1, 2, 1.05),
    )
]
energy = [(op(0, -0.124, 1), 0.00375)] * 5 + [(op(2, -0.35, 1, 0.1575, 2), 0.0026)] * 4
# Tail actions from the finite search (the screen is reproduced by scan.py).
tail = [
    op(0, -0.05, 1, -0.02, 3, 0.05, 4, 0.025, 6),
    op(2, -0.16, 1, 0.05, 2, 0.07, 4, 0.05, 6),
    op(0, -0.025, 1, 0.014, 2, 0.014, 4),
    op(2, -0.085, 1, 0.09, 6),
    op(2, -0.085, 1, 0.09, 6),
]
energy += [(act, 0.0) for act in tail]
plans = {"smooth": smooth, "energy": energy}
mesh = [(12, 448, 1), (16, 672, 1), (20, 960, 3), (22, 1120, 3)]


def stage(c, seq):
    c.init(seq)
    S, M = balance(c)
    cor = proj(c, S, M, 64, 80)
    del c.last
    return balance(c, cor=cor)


def build(plan, grid, restack=True):
    n, P, sub = grid
    scale = 1 - sum(z for _, z in plan)
    c = Grid(n, P, scale=scale, split=sub)
    seq = [a for a, z in plan] if restack else []
    S, M = stage(c, seq) if plan or not restack else c.init()
    return c, S, M


def audit(c, S, M, full=False):
    if full:
        independent = c.diag(S, M)
        del c.last
    d = force(c, S, M)
    if full:
        d["direct"] = {
            key: independent[key]
            for key in ("force", "peak", "div", "div_rms", "bdotp", "peakJ")
        }
    D = c.last
    i, j = np.unravel_index(D["grad"].argmax(), D["grad"].shape)
    d["grad_r"] = D["R"][i, j]
    d["grad_u"] = c.u[j]
    d["grad_x"] = c.x[i, 0]
    d["vol_gt_5"] = np.sum(c.w * S * (D["grad"] > 5))
    d["Tmin"] = np.min(c.T + M - c.M)
    d["magnetic"] = sum(d["components"][:3])
    d["internal"] = d["components"][3]
    q = np.where(np.diff(c.x[:, 0]) == 0)[0]
    assert np.any(c.x[q, 0] == s)
    d["join"] = {
        k: maxabs(D[k][q] - D[k][q + 1])
        for k in ("Y", "p", "rho", "br", "bt", "bz", "Pi")
    }
    d["axis"] = max(
        maxabs(D[k][0] - v)
        for k, v in dict(
            Y=c.ax,
            p=p0(c.ax),
            rho=1,
            br=0,
            bt=c.b[0, 0] * ell * np.sqrt(c.ax),
            bz=c.b[0, 0],
        ).items()
    )
    d["wallBr"] = maxabs(D["br"][-1])
    # Pullback moment checks with smooth test functions of the original label.
    q = c.sub
    diff = np.sqrt(c.labels[q]) - np.sqrt(c.x[q])
    wt = c.w[q] * c.b[q] * M[q] / (fs - F(c.ax))
    d["shift_rms"] = np.sqrt(np.sum(wt * diff**2))
    d["shift_max"] = maxabs(diff)
    idx = c.core
    wt = c.w[idx]
    mass = S[idx] * D["rho"][idx]
    fl = S[idx] * D["bz"][idx]
    pol = S[idx] * D["bt"][idx] / D["R"][idx]
    ht = mass * np.log(D["p"][idx] / D["rho"][idx] ** g)
    errors = []
    for base, new in (
        (1, mass),
        (c.b[idx], fl),
        (ell * c.b[idx], pol),
        (np.log(p0(c.x[idx])), ht),
    ):
        norm = abs((wt * base).sum() * c.P)
        errs = [
            abs(
                np.sum(
                    wt * (new * (c.labels[idx] / s) ** k - base * (c.x[idx] / s) ** k)
                )
            )
            / norm
            for k in range(5)
        ]
        errors.append(max(errs))
    d["moment_errors"] = errors
    assert min(d["Smin"], d["Mmin"], d["Tmin"], d["Jmin"]) > 0
    assert (
        max(
            abs(d["mass"]),
            d["wall"],
            d["wallBr"],
            d["entropy"],
            d["axis"],
            d["flux"],
            max(d["join"].values()),
        )
        < 1.0e-8
    )
    return d


def history(plan, grid=(14, 512, 1)):
    c, S, M = build([], grid)
    rows = []
    ref = load()["audits"][-1]["release"]
    for k, (op_, ds) in enumerate(plan, 1):
        c.restack([a for a, z in plan[:k]])
        mid, e = c.energy(S, M)
        del c, S, M
        c, S, M = build(plan[:k], grid)
        d = audit(c, S, M)
        del c.last
        d.update(
            step=k,
            restack=mid - ref,
            relax=d["release"] - mid,
            mid=mid,
            after_swap_components=list(e),
            action=op_,
            scale=1 - sum(z for _, z in plan[:k]),
        )
        print(
            k,
            " ".join(
                f"{key}={d[key]:.8g}"
                for key in (
                    "restack",
                    "relax",
                    "release",
                    "force",
                    "relative",
                    "gradpeak",
                    "peak",
                    "mass",
                )
            ),
            flush=True,
        )
        if min(d["restack"], d["relax"]) <= 0:
            raise ValueError("Rejected increase of W")
        ref = d["release"]
        rows.append(d)
    return rows


def finish(plan, grid):
    c, S, M = build(plan, grid)
    d = audit(c, S, M, True)
    print(
        grid,
        d["release"],
        d["force"],
        d["gradpeak"],
        d["direct"],
        d["moment_errors"],
        flush=True,
    )
    return dict(mesh=grid, **d)


def control(plan):
    c, S, M = build(plan, (16, 672, 1), restack=False)
    return audit(c, S, M)


def further(plan):
    c, S, M = build(plan, (16, 672, 1))
    seq = [a for a, z in plan]
    ref = c.energy(S, M)[0]

    def gain(act):
        c.restack(seq + [act])
        return c.energy(S, M)[0] - ref

    d = {"repeat_gain_J": gain(seq[-1]), "gain_minus_005_J": gain(op(0, -0.05, 1))}
    for h in (1.0e-3, 1.0e-4, 1.0e-5):
        d[f"dW_da_{h}"] = (gain(op(0, -h, 1)) - gain(op(0, h, 1))) / (2 * h)
    return d


def output(data):
    (here / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False, default=float) + "\n"
    )
    with open(here / "history.csv", "w", newline="") as f:
        fields = [
            "step",
            "scale",
            "restack",
            "mid",
            "relax",
            "release",
            "magnetic",
            "internal",
            "force",
            "relative",
            "peak",
            "gradp",
            "gradpeak",
            "Jmin",
            "Jmax",
            "mass",
            "entropy",
            "flux",
            "wall",
            "bdotp",
        ]
        writer = csv.DictWriter(
            f, fieldnames=["branch"] + fields, extrasaction="ignore"
        )
        writer.writeheader()
        for key in plans:
            for row in data.get(key, {}).get("history", []):
                writer.writerow(dict(row, branch=key))


def main():
    c, S, M = build([], (18, 900, 2))
    raw = audit(c, S, M)
    data = dict(
        E0_J=E0,
        W0_J=W0 * E0,
        reference=load()["audits"][-1],
        sampled_base_gradpeak=raw["gradpeak"],
        base_corrected=control([]),
    )
    del c, S, M
    for name, plan in plans.items():
        data[name] = dict(
            history=history(plan),
            control=control(plan),
            further=further(plan),
            checks=[],
        )
        output(data)
    for grid in mesh:
        for name, plan in plans.items():
            data[name]["checks"].append(finish(plan, grid))
            gc.collect()
            output(data)


if __name__ == "__main__":
    main()
