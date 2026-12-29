"""Recompute diagnostics on exported samples and check iteration, conservation and convergence."""
from run import here, json, np, plans, build, force
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq


def measures():
    # Reconstruct the diagnostic ray without storing the 121 MiB full state.
    c, S, M = build(plans["smooth"], (16, 768, 2))
    force(c, S, M)
    idx = np.unique(c.x[:, 0], return_index=True)[1]
    j = 96
    angle = float(c.u[j])
    r = np.sqrt(c.last["Y"][idx, j])
    y = c.labels[idx, j] - 0.19**2
    del c, S, M
    p = PchipInterpolator(r, y)
    roots = [brentq(p, r[i], r[i + 1]) for i in np.flatnonzero(y[:-1] * y[1:] < 0)]
    assert len(roots) == 3
    spans = {}
    for key in ["start", "smooth", "energy"]:
        z = np.load(here / (key + "_cuts.npz"))
        q = PchipInterpolator(z["r1"], z["p1"])
        radii = [brentq(lambda a: q(a) - v, 0.442, 0.49) for v in [0.036, 0.024]]
        spans[key] = 1000 * (radii[1] - radii[0])
    a = dict(
        u_ray=angle,
        r0=0.19,
        intersections=roots,
        u_pressure=float(z["u1"]),
        width_mm=spans,
    )
    saved = json.loads((here / "cuts.json").read_text())
    np.testing.assert_allclose(roots, saved["intersections"], atol=1e-9, rtol=0)
    for key in spans:
        assert abs(spans[key]-saved["width_mm"][key]) < 1e-7
    return a


def check():
    raw = json.load(open(here / "results.json"))
    for name, plan in plans.items():
        a = raw[name]
        history = a["history"]
        last = raw["reference"]["release"]
        magnetic = raw["reference"]["dB"]
        assert len(history) == len(plan) and len(a["checks"]) == 4
        for item in history:
            assert item["release"] > item["mid"] > last
            assert (
                abs(item["release"] - last - item["restack"] - item["relax"]) < 1.0e-8
            )
            assert abs(sum(item["after_swap_components"][:3]) - magnetic) < 1.0e-6
            assert max(item["join"].values()) < 1.0e-10 and item["axis"] < 1.0e-10
            assert (
                item["Jmin"] > 0
                and item["Smin"] > 0
                and item["Mmin"] > 0
                and item["Tmin"] > 0
            )
            assert max(item["moment_errors"]) < 1.0e-8
            last = item["release"]
            magnetic = item["magnetic"]
        b, d = a["checks"][-2:]
        assert (
            abs(b["release"] - d["release"]) < 1.0e-6
            and abs(d["release"] - last) < 1.0e-5
        )
        assert (
            abs(d["force"] - d["direct"]["force"]) < 1.0e-10
            and d["direct"]["div_rms"] < 1.0e-8
        )
        assert (
            max(
                d["flux"],
                d["entropy"],
                abs(d["mass"]),
                d["wall"],
                d["wallBr"],
                *d["moment_errors"]
            )
            < 1.0e-10
        )
        H = json.load(open(here / "joint.json"))[name]
        assert len(H) == len(plan) and all(i["min_inc"] > 0 for i in H)
        assert len(json.load(open(here / "path.json"))[name]) == len(plan)
        assert abs(H[-1]["release"][-1] - last) < 0.0001
        bound = json.load(open(here / "bound.json"))[name][-1]
        assert (
            abs(bound["projection"] - bound["by_force"]) / bound["projection"] < 0.001
        )
        assert 0 < bound["projection"] < d["core_force"] < d["force"]
        assert a["further"]["dW_da_1e-05"] > 0
        c, S, M = build(plan, (12, 448, 1))
        k = force(c, S, M)
        assert abs(k["release"] - a["checks"][0]["release"]) < 1.0e-5
        assert abs(k["force"] - a["checks"][0]["force"]) < 1.0e-9
        print(name, d["release"], d["relative"], d["gradpeak"])
    print(measures())


if __name__ == "__main__":
    check()
