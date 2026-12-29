"""Regression checks for finite frozen-in maps, directional derivatives and recorded runs."""
import csv
import numpy as np
from core import HERE, Generator, make_state, L
from feedback import residual, exchange
from verify import load_steps, eval_mode


def invert_maps():
    nodes = np.random.default_rng(31031).uniform(-1, 1, (2, 2048))
    x, y = nodes
    for b in ["smooth", "energy"]:
        for case in ["main", "strict", "control", "slope"]:
            a, u = x, y
            traj = load_steps(b, case)
            for row in traj:
                G = Generator(np.array(row["c"]))
                assert abs(row["h"]) * G.bound() < 0.421
                a, u, (s, t, c, d) = G.step(a, u, row["h"])
                assert np.max(abs(s * d - t * c - 1)) < 3.0e-14
            for row in reversed(traj):
                a, u = Generator(np.array(row["c"])).step(a, u, -row["h"], False)
            np.testing.assert_allclose([a, u], nodes, rtol=0, atol=3.0e-12)
    print("Forward and inverse maps and their Jacobians passed.")


def check_derivatives():
    for branch in ["smooth", "energy"]:
        st = make_state(branch, (14, 512, 1))
        assert st.base["r_edge"] > 0.43
        mode = exchange(st, False)
        assert mode["negative"] == (7 if branch == "smooth" else 6)
        assert abs(mode["wp"]) < 1e-10 and mode["wpp"] < -0.5
        st = st.apply(mode, 0.33)[0]
        R, f, grad = residual(st)
        # A mixed perturbation away from the reflection-symmetric starting state.
        c = np.random.default_rng(1516).normal(size=(4, 6))
        c = c / Generator(c).bound()
        mode = dict(c=c.tolist(), k=mode["k"])
        z = c.ravel()
        wp, H, I, e, V = st.modes(full=True)
        assert V.shape == (24, 23) and np.allclose(wp @ V, 0, atol=1e-6)
        np.testing.assert_allclose(grad, wp, atol=2.0e-10, rtol=1.0e-12)
        d = eval_mode(st, mode)
        np.testing.assert_allclose(
            [wp @ z, z @ H @ z], [d["wp"], d["wpp"]], rtol=1e-9, atol=1e-11
        )

        def force_vector(state):
            state.diagnostics()
            py, pv = state.grads[:2]
            return np.stack(
                [
                    np.sqrt(4 * state.y * state.dv) * (py + L * state.b**2 / 2),
                    np.sqrt(state.dv * (4 / state.y + 0.25)) * pv,
                ]
            )

        def central(eps):
            plus, p = st.apply(mode, eps)
            minus, m = st.apply(mode, -eps)
            fp = (force_vector(plus) - force_vector(minus)) / (2 * eps)
            return np.array(
                [
                    (p["dW"] - m["dW"]) / (2 * eps),
                    (p["dW"] + m["dW"]) / eps**2,
                    np.sum(force_vector(st) * fp),
                    np.sum(fp**2),
                ]
            )

        fd = (4 * central(0.001) - central(0.002)) / 3
        analytic = np.array([wp @ z, z @ H @ z, f @ z, z @ R @ z])
        print(branch, "edge", st.base["r_edge"], "analytic", analytic, "FD", fd)
        np.testing.assert_allclose(fd[:2], analytic[:2], rtol=5e-6, atol=1e-8)
        np.testing.assert_allclose(fd[2:], analytic[2:], rtol=5.0e-6, atol=1.0e-17)


def load(name):
    with (HERE / name).open() as file:
        return list(csv.DictReader(file))


def check_data():
    audit = load("audit.csv")
    probes = load("probes.csv")
    for b, target, neg in [("smooth", 180.31447328, 7), ("energy", 187.63265552, 6)]:
        for k in ["main", "strict", "control", "slope"]:
            ends = []
            for N in ["14", "16", "18"]:

                def match(d):
                    return (d["branch"], d["kind"], d["N"]) == (b, k, N)

                rows = [d for d in audit if match(d)]
                checks = [d for d in probes if match(d)]
                assert rows[0]["phase"] == "seed" and rows[-1]["it"] == "8"
                assert len(rows) == 1 + len(load_steps(b, k))
                assert len(checks) == (9 if k == "main" else 1)
                for p in checks:
                    assert float(p["minlam"]) < 0 and abs(float(p["wp"])) < 1e-9
                    assert (
                        float(p["negative_amp_dW"]) < 0
                        and float(p["positive_amp_dW"]) < 0
                    )
                    if k == "main":
                        assert int(p["negative"]) == neg
                for a, d in zip(rows, rows[1:]):
                    assert float(d["delta_W"]) < 0 and float(d["release"]) > float(
                        a["release"]
                    )
                    assert float(d["rms"]) < 1.0501 * float(rows[0]["rms"])
                    assert float(d["Jmin"]) > 0.99 and float(d["Jmax"]) < 1.02
                    assert (
                        max(
                            abs(float(d[t]))
                            for t in ("mass", "axial", "poloidal", "det_err", "entropy")
                        )
                        < 1e-12
                    )
                    assert (
                        abs(
                            float(d["magnetic"])
                            + float(d["internal"])
                            + float(d["raw_release"])
                        )
                        < 1e-7
                    )
                    if d["phase"] == "swap":
                        assert (
                            float(d["wpp"]) < 0
                            and abs(float(d["selected_slope"])) < 1e-10
                        )
                        if N == "16":
                            assert abs(float(d["wpp_fd"]) - float(d["wpp"])) < 1.0e-6
                    if N == "14" and (k == "strict" or d["phase"] == "relax"):
                        assert float(d["f2"]) < float(a["f2"])
                if k == "main":
                    assert len(rows) == 17
                    assert abs(float(rows[-1]["release"]) - target) < 3e-6
                    if N == "18":
                        assert (
                            max(
                                abs(float(d["release"]) - float(d["raw_release"]))
                                for d in rows
                            )
                            < 1e-8
                        )
                        assert max(abs(float(d["volume"])) for d in rows) < 2e-14
                if k == "strict":
                    assert float(rows[-1]["rms"]) < float(rows[0]["rms"])
                ends.append(float(rows[-1]["release"]))
            assert np.ptp(ends) < 2e-6
    print("Three grids, both branches and all four policies passed.")


def check_cross_terms():
    rows = load("components.csv")
    audit = load("audit.csv")
    refined = load("refinement.csv")
    trials = load("crossover.csv")
    for b, neg in [("smooth", [4, 7, 13, 18]), ("energy", [3, 6, 11, 17])]:
        for n in ("14", "16", "18"):

            def subset(a):
                return [r for r in a if r["branch"] == b and r["N"] == n]

            assert [int(d["negative"]) for d in subset(refined)] == neg
            assert all(
                float(d["plus"]) < 0 and float(d["minus"]) < 0 for d in subset(refined)
            )
            good = [r for r in subset(trials) if r["accepted"] == "1"]
            assert {r["method"] for r in good if r["base_grid"] == "1"} == {"swap"}
            assert {r["method"] for r in good} == {"slope", "swap"}
        steps = [
            r for r in subset(audit) if r["kind"] == "main" and r["phase"] == "swap"
        ]
        parts = subset(rows)
        assert len(parts) == len(steps) == 8
        for a, d in zip(steps, parts):
            assert d["it"] == a["it"]
            assert float(d["direct_A"]) > 0 > float(d["direct_B"])
            assert abs(float(d["by_parts"]) - float(a["wpp"])) < 1e-8
            for key in ("force_work", "grad_from_B"):
                assert abs(float(d[key]) - float(a["wp"])) < 2e-8
    print(
        "Independent work, curvature decomposition, basis refinement and step-size checks passed."
    )


if __name__ == "__main__":
    invert_maps()
    check_derivatives()
    check_data()
    check_cross_terms()
