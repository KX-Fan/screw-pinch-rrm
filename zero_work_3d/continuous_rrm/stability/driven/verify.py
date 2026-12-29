"""Independent replays of frozen coefficients, force, curvature, local Cauchy checks."""
import gc, json
import numpy as np
from core import HERE, L, U, E0, g, Generator, chart, evaluation, make_state
import csv


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        out = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        out.writeheader()
        out.writerows(rows)


def eval_mode(st, mode):
    k = mode["k"]
    t, P, _, _ = chart(st.y, k)
    h = st.v / U
    c = np.array(mode["c"])
    gt = evaluation(c, 1, 0, t, h)
    gh = evaluation(c, 0, 1, t, h)
    th = evaluation(c, 1, 1, t, h)
    hh = evaluation(c, 0, 2, t, h)
    dy = -P * gh
    ddy = P * (th * gh - gt * hh) + k * dy**2
    b2 = st.b**2
    C = L * b2 / 2 - k * st.Pi
    D = b2 * (k * k * (1 + L * st.y) - 2 * k * L) / 2 + (g - 1) * st.p * k * k
    r = 0.55 - L * st.y / 2

    def avg(a):
        return E0 * (st.dv * a).sum()

    def calc(C, D):
        return avg(C * dy), avg(C * ddy + D * dy**2)

    a, b = calc(C, D)
    z, q = calc(C + k * r - L / 2, D + k * k * r - k * L)
    return dict(wp=z, wpp=q, raw_wp=a, raw_wpp=b)


def load_steps(b, kind):
    return json.loads((HERE / f"{b}_{kind}.json").read_text())


def replay(st, branch, kind, mesh, check=False):
    plan = load_steps(branch, kind)
    d0 = st.diagnostics()
    base = st.base
    label = dict(branch=branch, kind=kind, N=mesh[0], P=mesh[1], split=mesh[2])
    data = []
    probes = []
    gains = {"swap": 0.0, "relax": 0.0, "slope": 0.0}

    def modes(i):
        a, b = st.modes()
        eps = 0.015
        plus, minus = [st.apply(a, h, True)["dW"] for h in [eps, -eps]]
        probes.append(
            dict(
                **label,
                it=i,
                negative=a["negative"],
                minlam=a["lam"],
                wp=a["wp"],
                wpp=a["wpp"],
                wp_relax=b["wp"],
                positive_amp_dW=plus,
                negative_amp_dW=minus,
            )
        )

    def diag(i, phase, h, step, d, extra):
        f = np.sqrt(base["force"] ** 2 + d["f2"] - d0["f2"])
        grad = np.sqrt(base["gradp"] ** 2 + d["grad2"] - d0["grad2"])
        y, v, b, p, rho, dv, *_ = st.inp
        wm = E0 * np.sum(
            dv * (st.j * (1 + L * st.y) * st.b**2 - (1 + L * y) * b**2) / 2
        )
        wt = E0 * np.sum(dv * (st.j * st.p - p) / (g - 1))
        release = base["release"] + sum(gains.values())
        raw_release = base["release"] - wm - wt
        return dict(
            **label,
            it=i,
            phase=phase,
            h=h,
            delta_W=step,
            release=release,
            raw_release=raw_release,
            swap_gain=gains["swap"],
            relax_gain=gains["relax"],
            slope_gain=gains["slope"],
            dWM_from_seed=wm,
            dWT_from_seed=wt,
            magnetic=sum(base["components"][:3]) + wm,
            internal=base["components"][3] + wt,
            rms=f,
            relative=f / grad,
            grad=grad,
            **d,
            **extra,
        )

    data.append(diag(0, "seed", 0, 0, d0, {}))
    if kind == "main":
        modes(0)
    for mode in plan:
        h = mode["h"]
        i = mode["it"]
        phase = mode["phase"]
        extra = eval_mode(st, mode)
        assert abs(h) * Generator(np.array(mode["c"])).bound() <= 0.421
        if check and phase == "swap":
            eps = 0.001
            plus, minus = [st.apply(mode, z, True)["dW"] for z in [eps, -eps]]
            extra.update(
                wpp_fd=(plus + minus) / eps**2, wp_fd=(plus - minus) / (2 * eps)
            )
        st, e = st.apply(mode, h)
        gains[phase] -= e["dW"]
        d = st.diagnostics()
        extra.update(
            null=e["null"],
            selected_curvature=mode.get("wpp"),
            selected_slope=mode.get("wp"),
        )
        data.append(diag(i, phase, h, e["dW"], d, extra))
        if kind == "main" and (phase == "relax" or mode is plan[-1]):
            modes(i)
    if kind != "main":
        modes(plan[-1]["it"] if plan else 0)
    print(
        branch,
        mesh,
        kind,
        *[
            "%.11g" % data[-1][k]
            for k in [
                "release",
                "raw_release",
                "rms",
                "swap_gain",
                "relax_gain",
                "max_dR",
                "det_err",
            ]
        ],
        probes[-1]["negative"],
        flush=True,
    )
    return data, probes


def verify():
    data = []
    probes = []
    for mesh in [(14, 512, 1), (16, 672, 1), (18, 840, 2)]:
        for branch in ["smooth", "energy"]:
            st = make_state(branch, mesh)
            for kind in ["main", "strict", "control", "slope"]:
                r, p = replay(st, branch, kind, mesh, mesh[0] == 16)
                data.extend(r)
                probes.extend(p)

            del st
            gc.collect()
    write("audit.csv", data)
    write("probes.csv", probes)


if __name__ == "__main__":
    verify()
