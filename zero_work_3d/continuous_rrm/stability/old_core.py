"""Area-preserving exchange flow entirely inside the deformed q=2 core."""
from pathlib import Path
import sys
import csv
import gc
import numpy as np
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from run import build, smooth, energy, s

def diagnose(plan, grid):
    c, S, M = build(plan, grid)
    Y, _, R, _, _, B, *_ = c.vals(S, M)
    r1, r2 = 0.005, 0.025
    assert c.ax < r1**2 and np.min(R[c.x[:,0] == s]) > r2
    t = np.clip((R-r1)/(r2-r1), 0., 1.)
    a = 4*t*(1-t)
    U = a**4
    dU = 16*a**3*(1-2*t)/(r2-r1)
    integrand = c.w*S*U*(U+R*dU)/16
    q = np.sum(integrand*(B**2-1))
    direct = np.sum(integrand*B**2)
    assert q<0 and direct<0
    return [len(plan), *grid, r1, r2, np.min(R[c.x[:,0] == s]), q, direct]

if __name__ == '__main__':
    rows = []
    for plan in ([], smooth, energy):
        for grid in [(12,448,1), (16,672,1), (20,960,3)]:
            rows.append(diagnose(plan, grid))
            print(rows[-1], flush=True)
            gc.collect()
        assert abs(rows[-1][-1]/rows[-1][-2]-1)<1e-6
        assert abs(rows[-1][-2]/rows[-3][-2]-1)<1e-4
    with (here/'old_core.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['rounds','N','P','split','R1','R2','sample_min_R_edge','Wpp_reduced','Wpp_direct'])
        w.writerows(rows)
