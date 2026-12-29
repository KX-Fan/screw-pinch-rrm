"""Check selected homotopies. Sampled path monotonicity is stronger than endpoint descent."""
from run import build, plans, json, np, here
from iterate import inte


def trace(plan, n=12, P=416, parts=8):
    c, S, M = build([], (n, P, 1))
    rows = []
    for k, (action, shrink) in enumerate(plan, 1):
        seq = [a for a, d in plan[: k - 1]]
        power, terms = action
        start = c.energy(S, M)[0]
        gains = [start]
        for t in np.arange(1, parts + 1) / parts:
            c.restack(seq + [(power, [(a * t, j) for a, j in terms])])
            gains.append(c.energy(S, M)[0])
        seq.append(action)
        nc, S2, M2 = build(plan[:k], (n, P, 1))
        assert np.array_equal(c.x, nc.x)
        X0, U0 = c.geometry(S)
        X1, U1 = nc.geometry(S2)
        T0 = c.T + M - c.M
        T1 = nc.T + M2 - nc.M
        for t in np.arange(1, parts + 1) / parts:
            mix = lambda a, b: (1 - t) * a + t * b
            Mt = mix(M, M2)
            St = mix(S, S2)
            c.S = St
            c.X = mix(X0, X1)
            c.U = mix(U0, U1)
            c.M = Mt
            c.T = mix(T0, T1)
            c.chi = c.u + inte(Mt[c.sub])
            c.restack(seq)
            gains.append(c.energy(St, Mt)[0])
        assert abs(gains[-1] - nc.energy(S2, M2)[0]) < 1.0e-6
        rows.append(
            dict(
                step=k,
                release=gains,
                min_inc_swap=np.diff(gains[: parts + 1]).min(),
                min_inc_relax=np.diff(gains[parts:]).min(),
            )
        )
        print(
            k,
            round(gains[-1], 6),
            rows[-1]["min_inc_swap"],
            rows[-1]["min_inc_relax"],
            flush=True,
        )
        c, S, M = nc, S2, M2
    return rows


if __name__ == "__main__":
    (here / "path.json").write_text(
        json.dumps({k: trace(v) for k, v in plans.items()}, indent=2) + "\n"
    )
