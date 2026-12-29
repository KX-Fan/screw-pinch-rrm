"""Test a further canonical direction after the selected stopping points."""
from run import build, plans, here, json, op, stage, force


def after(name, plan):
    c, S, M = build(plan, (16, 672, 1))
    t = force(c, S, M)
    seq = [a for a, d in plan]
    amp = -0.05 if name == "smooth" else -0.01
    seq.append(op(0, amp, 1))
    c.restack(seq)
    mid = c.energy(S, M)[0]
    S, M = stage(c, seq)
    d = force(c, S, M)
    return dict(
        a=amp,
        swap=mid - t["release"],
        relax=d["release"] - mid,
        release=d["release"],
        grad0=t["gradpeak"],
        grad1=d["gradpeak"],
        force0=t["force"],
        force1=d["force"],
        peak0=t["peak"],
        peak1=d["peak"],
        mass=d["mass"],
    )


if __name__ == "__main__":
    result = {k: after(k, v) for k, v in plans.items()}
    (here / "stop_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
