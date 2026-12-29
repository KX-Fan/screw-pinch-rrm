"""Apply each recorded first restack to the cylinder and the 72-harmonic seed.

Run from this folder with ../../python -B seed_test.py.
The Eulerian field and geometry stay fixed during each test. There is no
subsequent relaxation here. Positive delta_W_J means energy increased.
"""
import json

import numpy as np

from iterate import E0, Grid, bz0, g, here, load, maxabs, p0, s
from run import plans


def check_order():
    # x = r0^2. The total pressure is <= 0.55, so b^2 <= 1.1.
    # In the core (b^2)' = [0.8 (1-x)^7 - b^2/8] / (1+x/16).
    lower = (0.8 * (1 - s) ** 7 - 1.1 / 8) / (1 + s / 16)
    x = np.linspace(0, s, 8193)
    b = bz0(x)
    sigma = p0(x) / b**g
    assert lower > 0 and np.all(np.diff(b) > 0) and np.all(np.diff(sigma) < 0)
    return dict(x_range=[0, s], b2_derivative_lower_bound=lower,
                b_endpoints=b[[0, -1]].tolist(), sigma_endpoints=sigma[[0, -1]].tolist())


def compare(mesh, cylinder):
    n, points, split = mesh
    data = load()
    assert (data["m"], data["n"], data["L"]) == (2, 1, 72)
    if cylinder:
        # Zero the mean shift as well as all angular harmonics.
        data["coefficients"] = np.zeros_like(data["coefficients"])
    c = Grid(n, points, source=data, split=split)
    S, M = c.init()
    initial, components = c.energy(S, M)  # release relative to the cylinder
    if cylinder:
        assert max(map(maxabs, (c.X - c.x, c.U, S - 1, M - 1, c.T - 1,
                                c.chi - c.u))) < 1e-13
        assert abs(initial) < 1e-7
    else:
        assert abs(initial - data["audits"][-1]["release"]) < 1e-7

    # Cross-check the full volume integral with the assignment cost per flux.
    i = c.sub
    t = c.b[i] * M[i] / S[i]  # in the q=2 core T=M, t=B_z
    weight = c.w[i] * c.b[i] * M[i]
    sigma = p0(c.x[i]) / c.b[i] ** g
    result = dict(initial_release_J=initial, actions={})
    for name, plan in plans.items():
        c.restack([plan[0][0]])  # each map starts afresh from (F/Fs, chi)
        final, after = c.energy(S, M)
        delta = initial - final
        dsigma = p0(c.labels[i]) / bz0(c.labels[i]) ** g - sigma
        cost = E0 * np.sum(weight * dsigma * t ** (g - 1)) / (g - 1)
        err = abs(np.sum(weight * dsigma)) / np.sum(weight * sigma)
        assert np.array_equal(after[:3], components[:3])
        assert abs(delta - cost) < 1e-7 and err < 1e-10
        assert delta > 0 if cylinder else delta < 0
        result["actions"][name] = dict(delta_W_J=delta, delta_magnetic_J=0.0,
                                       flux_cost_J=cost, sigma_moment_error=err)
    if not cylinder:
        # Identical shape in harmonic phase with rescaled axial slip.
        # Only B_R doubles. This is not an independently optimized branch.
        penalty = 3 * components[0]
        result["same_shape_42_prediction"] = dict(
            radial_energy_21_J=components[0], extra_energy_J=penalty,
            release_from_cylinder_J=initial - penalty)
    return result


def main():
    rows = [dict(mesh=grid, cylinder=compare(grid, True), seed_72=compare(grid, False))
            for grid in [(14, 512, 1), (18, 832, 2)]]
    diff = max(abs(rows[0][state]["actions"][name]["delta_W_J"]
                   - rows[1][state]["actions"][name]["delta_W_J"])
               for state in ("cylinder", "seed_72") for name in plans)
    assert diff < 1e-7
    report = dict(
        convention="delta_W_J = W_after - W_before, fixed field, no relaxation",
        mesh_order=["radial Lobatto order", "angular points on [0, pi]", "split"],
        same_shape_42="Prediction only, W42 - W21 = 3 E_R,21, no reoptimization",
        core=check_order(), first_actions={k: v[0][0] for k, v in plans.items()},
        max_grid_difference_J=diff, checks=rows)
    out = json.dumps(report, indent=2, allow_nan=False, default=float)
    (here / "seed_test.json").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
