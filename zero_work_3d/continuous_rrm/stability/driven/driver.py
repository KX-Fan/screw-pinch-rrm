"""Optimize once and store the exact maps for fixed-trajectory grid checks."""
import numpy as np
from core import HERE, make_state
from feedback import exchange, relaxation, first_order
import json


def dump(path, data):
    (HERE / path).write_text(
        json.dumps(data, indent=2, default=float, allow_nan=False) + "\n"
    )


def search(st, kind, steps=8):
    strict = kind == "strict"
    ctrl = kind == "control"
    d0 = st.diagnostics()
    rows = []
    for i in range(1, steps + 1):
        for phase in ["swap", "relax"]:
            if phase == "swap" and ctrl:
                continue
            d = st.diagnostics()
            candidates = []
            if phase == "swap":
                mode = first_order(st) if kind == "slope" else exchange(st, strict)
                if mode is None:
                    continue
                a = np.clip(-mode["f1"] / mode["f2"], 1.0e-6, 0.4) if strict else 0.42
                trials = [
                    (mode, a * z)
                    for z in (
                        [1, 0.5, 0.25]
                        if strict
                        else [1, -1, 0.5, -0.5, 0.25, -0.25, 0.125, -0.125]
                    )
                ]
            else:
                trials = []
                for m in relaxation(st, strict):
                    a = min(0.24, -m["f1"] / m["f2"])
                    trials.extend([(m, a * z) for z in (1.0, 0.5, 0.25)])
            for mode, h in trials:
                new, e = st.apply(mode, h)
                dn = new.diagnostics()
                force2 = st.base["force"] ** 2 + dn["f2"] - d0["f2"]
                if (
                    e["dW"] >= -1.0e-9
                    or dn["peak"] > d0["peak"]
                    or dn["gradpeak"] > d0["gradpeak"] * 1.00001
                ):
                    continue
                if (strict or phase == "relax") and dn["f2"] >= d["f2"]:
                    continue
                if force2 > (1.05 * st.base["force"]) ** 2:
                    continue
                candidates.append((new, mode, h, e, dn))
                if phase == "relax" or strict:
                    break
                if len(candidates) == 2 and abs(h) == a:
                    break
            if candidates:
                st, mode, h, e, dn = min(candidates, key=lambda c: c[3]["dW"])
                force = np.sqrt(st.base["force"] ** 2 + dn["f2"] - d0["f2"])
                label = "slope" if kind == "slope" and phase == "swap" else phase
                row = dict(it=i, phase=label, h=h, force=force, **mode, **e)
                rows.append(row)
                print(
                    kind,
                    i,
                    label,
                    *[
                        "%.8g" % x
                        for x in (
                            h,
                            e["dW"],
                            e["null"],
                            force,
                            dn["local_peak"],
                            mode["wp"],
                        )
                    ],
                    flush=True,
                )
            if phase == "relax" and not candidates:
                print("No correction accepted", i)
        if not rows or rows[-1]["it"] != i:
            break
    probe = st.modes()[0]
    print(
        kind,
        len(rows),
        -sum(row["dW"] for row in rows),
        probe["lam"],
        probe["negative"],
        flush=True,
    )
    return rows


if __name__ == "__main__":
    for b in ["smooth", "energy"]:
        st = make_state(b, (14, 512, 1))
        print(b, st.base["force"], st.base["release"], flush=True)
        for kind in ["main", "strict", "control", "slope"]:
            rows = search(st, kind)
            dump(f"{b}_{kind}.json", rows)
