"""Resolution tests for two high-mode families, without axis or wall matching approximations."""
from m3_linear_cross import Cross
import json
from pathlib import Path


def run():
    (Path(__file__).resolve().parent / "results/m3").mkdir(parents=True, exist_ok=True)
    window = []
    for nr, d in [(128, 3), (256, 5), (512, 5)]:
        solver = Cross(nr, d, d + 7)
        ns = list(range(47, 84))
        vals = [solver.solve(2 * n, n) for n in ns]
        j = vals.index(max(vals))
        print(nr, d, ns[j], vals[j], flush=True)
        window.append(dict(nr=nr, d=d, n=ns, growth=vals))
    families = []
    cases = [
        (124, 62),
        (701, 350),
        (1873, 936),
        (2261, 1130),
        (2401, 1200),
        (4518, 2258),
        (6779, 3388),
    ]
    for nr in [256, 512, 1024, 2048, 4096]:
        solver = Cross(nr, 5, 12)
        vals = [solver.solve(m, n) for m, n in cases]
        print(nr, vals, flush=True)
        families.append(dict(nr=nr, d=5, cases=cases, growth=vals))
    (Path(__file__).resolve().parent / "results/m3/linear_cross_scan.json").write_text(
        json.dumps(dict(m2n=window, global_modes=families), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
