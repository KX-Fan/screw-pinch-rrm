"""Monitor simultaneous transport with synchronized changes in shape and angle."""
from run import build, plans, json, np, here
from iterate import inte


def monitor(plan, n=14, P=528, parts=24, delay=True, first=1):
    c, S, M = build(plan[: first - 1], (n, P, 1))
    rows = []
    for k, (action, shrink) in enumerate(plan, 1):
        if k < first:
            continue
        seq = [a for a, d in plan[: k - 1]]
        power, terms = action
        lead = -0.35 if delay and k == 9 and len(plan) == 14 else 0.0
        start = c.energy(S, M)[0]
        release = [start]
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
            c.restack(
                seq + [(power, [(a * (t + lead * t * (1 - t)), j) for a, j in terms])]
            )
            release.append(c.energy(St, Mt)[0])
        assert abs(release[-1] - nc.energy(S2, M2)[0]) < 1.0e-6
        rows.append(
            dict(step=k, lead=lead, release=release, min_inc=np.diff(release).min())
        )
        print(k, round(release[-1], 6), rows[-1]["min_inc"], flush=True)
        c, S, M = nc, S2, M2
    return rows


if __name__ == "__main__":
    (here / "synchronous.json").write_text(
        json.dumps(
            {k: monitor(v, parts=12, delay=False) for k, v in plans.items()}, indent=2
        )
        + "\n"
    )
    (here / "joint.json").write_text(
        json.dumps({k: monitor(v) for k, v in plans.items()}, indent=2) + "\n"
    )
