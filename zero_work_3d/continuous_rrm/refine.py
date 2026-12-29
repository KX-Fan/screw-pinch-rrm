"""Search for simultaneous decrease in W, peak |grad p|, and rms |force|."""
from run import op, smooth, stage, force, build, here, json


# Fixed trial list. Columns are d, k, l, amplitude ratio (not safety factor).
SMALL_STEPS = (
    (0, 2, 4, 1.6),
    (0, 1, 4, 1.6),
    (0, 2, 4, 1.05),
    (1, 1, 5, 1.6),
    (1, 1, 2, 1.05),
    (0, 1, 3, 1.6),
    (2, 1, 4, 1.6),
    (1, 1, 6, 1.6),
    (0, 3, 4, 1.2),
    (0, 2, 5, 1.1),
    (0, 1, 4, 1.2),
)


def go(n=10, P=368, limit=12):
    c, S, M = build(smooth[:6], (n, P, 1))
    t = force(c, S, M)
    seq = [a for a, z in smooth[:6]]
    rows = []
    for step in range(limit):
        picks = []
        for power, k, l, q in SMALL_STEPS:
            a = op(power, -0.025, k, 0.025 * q, l)
            c.restack(seq + [a])
            mid = c.energy(S, M)[0]
            if mid < t["release"] + 0.001:
                continue
            s1, m1 = stage(c, seq + [a])
            d = force(c, s1, m1)
            if (
                d["release"] <= mid
                or d["force"] > t["force"]
                or d["gradpeak"] > t["gradpeak"]
            ):
                continue
            picks.append(
                dict(
                    action=a,
                    mid=mid,
                    release=d["release"],
                    force=d["force"],
                    gradpeak=d["gradpeak"],
                    peak=d["peak"],
                )
            )
        if not picks:
            break
        best = max(picks, key=lambda z: z["release"])
        print(step, best, flush=True)
        seq.append(best["action"])
        S, M = stage(c, seq)
        t = force(c, S, M)
        rows.append(dict(tested=picks, choice=best))
    return rows


if __name__ == "__main__":
    rows = go()
    assert [z["choice"]["action"] for z in rows] == [a for a, _ in smooth[6:]]
    (here / "refine.json").write_text(json.dumps(rows, indent=2) + "\n")
