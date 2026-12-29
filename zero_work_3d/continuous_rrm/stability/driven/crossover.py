"""Out-of-sample one-step comparison after the eighth round of gradient control."""
from core import make_state
from feedback import first_order, exchange
from verify import load_steps, write
from driver import dump
import numpy as np


def compare():
    data = []
    order = (-1, 1)
    for b in ("smooth", "energy"):
        modes = None
        for mesh in [(14, 512, 1), (16, 672, 1), (18, 840, 2)]:
            st = make_state(b, mesh)
            d0 = st.diagnostics()
            for step in load_steps(b, "slope"):
                st = st.apply(step, step["h"])[0]

            def ratio(d):
                return np.sqrt(1 + (d["f2"] - d0["f2"]) / st.base["force"] ** 2)

            initial = ratio(st.diagnostics())
            if modes is None:
                modes = dict(slope=first_order(st), swap=exchange(st, False))
                dump(b + "_cross.json", modes)
            for method, mode in modes.items():
                rows = []
                for j in range(10):
                    for sign in order:
                        h = sign * 0.42 / 2**j
                        new, e = st.apply(mode, h)
                        d = new.diagnostics()
                        ok = (
                            e["dW"] < -1.0e-9
                            and d["peak"] <= d0["peak"]
                            and d["gradpeak"] <= d0["gradpeak"] * 1.00001
                            and ratio(d) <= 1.05
                        )
                        rows.append(
                            dict(
                                branch=b,
                                N=mesh[0],
                                P=mesh[1],
                                split=mesh[2],
                                method=method,
                                h=h,
                                base_grid=int(j < 4),
                                before_ratio=initial,
                                after_ratio=ratio(d),
                                gain=-e["dW"],
                                accepted=int(ok),
                            )
                        )
                data.extend(rows)
                for small in [False, True]:
                    best = max(
                        (
                            r
                            for r in rows
                            if r["accepted"] and (small or r["base_grid"])
                        ),
                        key=lambda r: r["gain"],
                        default=None,
                    )
                    print(
                        b,
                        mesh,
                        method,
                        "refined" if small else "base",
                        None
                        if best is None
                        else (best["h"], best["gain"], best["after_ratio"]),
                        flush=True,
                    )
    write("crossover.csv", data)


if __name__ == "__main__":
    compare()
