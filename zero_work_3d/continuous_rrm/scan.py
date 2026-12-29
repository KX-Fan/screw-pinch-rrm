"""Small discrete search over independent canonical directions at fixed Eulerian field."""
from run import build, smooth, energy, op, tail, force, stage, here, json

bank = [
    op(2, -0.31, 1, 0.08, 2, 0.23, 4),
    op(2, -0.2, 1, 0.1, 2, 0.1, 4),
    op(2, -0.35, 1, 0.28, 2, 0.1, 4),
    op(0, -0.05, 1, 0.06, 4),
    tail[0],
    op(0, -0.06, 2, 0.070, 4),
    tail[1],
    op(1, -0.08, 1, 0.085, 2),
    op(2, -0.16, 1, 0.17, 3),
    tail[3],
    tail[2],
    op(0, -0.04, 2, 0.05, 6),
    op(1, -0.09, 3, 0.1, 4),
    op(0, -0.06, 1, 0.02, 4, 0.02, 6, 0.022, 5),
]


def adaptive(plan, steps=10):
    c, S, M = build(plan, (10, 368, 1))
    seq = [a for a, z in plan]
    t = force(c, S, M)
    rows = []
    for k in range(steps):
        contrasts = []
        for a in bank:
            c.restack(seq + [a])
            contrasts.append(c.energy(S, M)[0] - t["release"])
        val = max(contrasts)
        row = dict(step=len(seq) + 1, gains=contrasts)
        rows.append(row)
        if val < 0.001:
            row["stop"] = "No tested full step released at least 0.001 J"
            break
        a = bank[contrasts.index(val)]
        seq.append(a)
        S, M = stage(c, seq)
        d = force(c, S, M)
        row.update(
            action=a,
            swap=val,
            relax=d["release"] - t["release"] - val,
            release=d["release"],
            force=d["force"],
            gradpeak=d["gradpeak"],
            peak=d["peak"],
        )
        if row["relax"] <= 0:
            row["stop"] = "Relaxation increased W"
            break
        t = d
    return rows


if __name__ == "__main__":
    study = dict(bank=bank, smooth=adaptive(smooth[:6]), energy=adaptive(energy[:9]))
    assert [z["action"] for z in study["energy"] if "action" in z] == tail
    (here / "scan.json").write_text(json.dumps(study, indent=2) + "\n")
