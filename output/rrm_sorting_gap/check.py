"""Fixed-field sorting bound for the q=2 material core, per 4*pi axial period.

From the project root run
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -B output/rrm_sorting_gap/check.py
Only the CSV in this directory is written. Prior RRM outputs remain untouched.
"""
import csv
import gc
import json
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import CubicSpline

OUT = Path(__file__).resolve().parent
DRIVEN = OUT.parents[1] / "zero_work_3d/continuous_rrm/stability/driven"
sys.path.insert(0, str(DRIVEN))
import core
from m3_core import F, b as b0, sig, finv, p0, s, g, E0

# dQ=B_Z dV/V_column. Initial sigma=p0/b0^gamma decreases with Q=F(x0),
# x0=r0^2. The relaxed optimum puts the largest sigma at the smallest B_Z.
Q = float(F(s))
qgrid = np.linspace(0, Q, 4097)
sigma = sig(finv(qgrid))
assert np.all(np.diff(sigma) < 0)
integral = CubicSpline(qgrid, sigma).antiderivative()


def measure(mesh, branch, step, release, bz, pressure, dv):
    assert np.min(bz) > 0 and np.min(dv) > 0
    mass = dv*bz
    label = pressure/bz**g
    order = np.argsort(bz)
    dq = mass[order]
    edges = np.r_[0., np.cumsum(dq)]
    flux_error = abs(mass.sum()/Q - 1)
    assert flux_error < 1.e-9
    # Integrate the exact source quantile on each target atom. The subtraction
    # of 1 in the cost removes a constant, since the total label is conserved.
    allocated = np.diff(integral(edges * (Q/edges[-1])))
    diff = dq*label[order] - allocated
    weight = bz[order]**(g-1)
    gap = E0/(g-1) * (diff @ (weight-1))
    # Independent check using only the two empirical marginal distributions.
    i = np.argsort(-label)
    empirical = np.interp(edges, np.r_[0., np.cumsum(mass[i])],
                           np.r_[0., np.cumsum(mass[i]*label[i])])
    empirical_gap = E0/(g-1) * ((dq*label[order]-np.diff(empirical)) @ (weight-1))
    assert abs(gap-empirical_gap) < 0.02 and gap >= -1.e-6
    row = dict(N=mesh[0],P=mesh[1],split=mesh[2],branch=branch,round=step,
               released_J=release,fixed_field_gap_J=gap,
               relaxed_release_at_this_field_J=release+gap,
               empirical_gap_J=empirical_gap,relative_flux_error=flux_error,
               label_integral_error_J=E0/(g-1)*diff.sum())
    print(mesh, branch, step, *(round(float(row[k]),6) for k in list(row)[5:9]),flush=True)
    return row


def sample(mesh, branch):
    plan = core.plans.get(branch, [])
    c,S,M = core.build(plan,mesh)
    release = c.energy(S,M)[0]
    Y,_,_,_,_,bz,p,_,_ = c.vals(S,M)
    # Lobatto duplicates the interface. Include its left weight only.
    end = int(np.flatnonzero(c.x[:,0] == s)[0])+1
    assert c.x[end,0] == s
    bz,p,Y,dv = bz[:end],p[:end],Y[:end],(c.w*S)[:end]
    # The unmodified axis sliver is part of the full material core.
    z,w = np.polynomial.legendre.leggauss(32)
    x,w = (1+z)*c.ax/2,w*c.ax/2
    axis = (b0(x),p0(x),w)
    mask = (Y>core.Y1) & (Y<core.Y2) & (c.u[None,:]<core.U)
    full = [np.r_[v.ravel(),a] for v,a in zip((bz,p,dv),axis)]
    rows = [measure(mesh,branch,len(plan),release,*full)]
    if not plan:
        return rows
    outside = [np.r_[v[~mask],a] for v,a in zip((bz,p,dv),axis)]
    del c,S,M,full,bz,p,dv,Y
    gc.collect()
    # Replay both signs of the helical angle in the sector modified after the
    # first branch. Outside it the fields and weights are unchanged.
    st = core.make_state(branch,mesh)
    assert abs(release - st.base['release']) < 1.e-7
    modes = json.loads((DRIVEN/f'{branch}_main.json').read_text())
    for mode in modes:
        st,e = st.apply(mode,mode['h'])
        release -= e['dW']
        if mode['phase']=='relax':
            joined = [np.r_[a,v] for a,v in zip(outside,(st.b,st.p,st.dv))]
            rows.append(measure(mesh,branch,len(plan)+mode['it'],release,*joined))
    return rows


if __name__ == '__main__':
    rows = []
    for mesh in [(14,512,1),(16,672,1),(18,840,2)]:
        for branch in ['seed','energy','smooth']:
            rows.extend(sample(mesh,branch))
            gc.collect()
        with (OUT/'results.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
