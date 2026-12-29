"""从项目根目录运行 python -B output/rrm_first_step/replay.py
默认只读复核第一轮。加 --all 可重放前 14 轮、复核候选及后 8 轮。
不调用项目中写结果的 main()、output()、verify() 等入口。
"""
from pathlib import Path
import sys
import os
import csv
import json
import argparse

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.fft import dct
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "zero_work_3d" / "continuous_rrm"
sys.path.insert(0, str(WORK))
from iterate import F, fs, finv, bz0, p0, g, E0
from run import plans, op, build, audit, history, force, stage
from seed_test import compare

GRID = (14, 512, 1)
PLAN = plans["energy"]


def read(name):
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def near(x, y, tol=1e-7):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0)


def first_inverse(w, v, wb, a=-0.124):
    """首步的标量版。用括区间求根，独立于项目的九次 Newton 迭代。"""
    z = (w - wb) / (1 - wb)
    f = (1 - wb) * (4*z*(1-z))**3
    fp = 192*(z*(1-z))**2*(1-2*z)
    phi = brentq(lambda p: p + fp*a*np.sin(p) - v, v-1, v+1, xtol=1e-15)
    w0 = w + f*a*np.cos(phi)
    return phi, w0, float(finv(fs*w0)), f, fp


def seed_location(c, x0, phi):
    """已知第一步源管的原柱标签和参考相位，复原它在三维起点的 R、u、B_Z。"""
    data = c.c.chart(np.array([x0]), c.u)
    k = np.arange(1, c.P)

    def coef(arr):
        coeff = dct(arr[0]) / c.P
        coeff[0] *= 0.5
        return coeff

    # v(u) = u + 对 M-1 的零均值周期原函数
    mk = coef(data["M"])[1:]
    u = brentq(lambda q: q + (mk / k) @ np.sin(k*q) - phi, 0, np.pi)
    cosines = np.cos(np.arange(c.P)*u)
    R = np.sqrt(coef(data["X"]) @ cosines)
    t = coef(data["V"][2]) @ cosines
    return R, u, t


def point(c, S, M, j=48):
    """c 必须是只做过第一步固定场重排的三维起点。"""
    i = int(np.argmin(abs(c.x[:, 0] - .03)))
    ii = int(np.flatnonzero(np.flatnonzero(c.sub) == i)[0])
    x, u, w, v = c.x[i, 0], c.u[j], c.fl[ii, 0], c.chi[ii, j]
    phi, w0, x0, f, fp = first_inverse(w, v, c.wb)
    near([phi, w0, x0], [c.v_source[ii,j], c.w_source[ii,j], c.labels[i,j]], 1e-12)
    Rold, uold, told = seed_location(c, x0, phi)
    R = np.sqrt(c.X[i,j])
    t = c.b[i,0]*M[i,j]/S[i,j]
    rho = t/bz0(x0)
    p = p0(x0)*rho**g
    # 物质推前的比值与固定网格上的前后比值需分别计算。
    jstep = told/t
    near((told/bz0(x0))/jstep, rho, 1e-13)
    near(F(x0)/fs, w0, 1e-13)
    return dict(i=i, ii=ii, j=j, x=x, u=u, R=R, w=w, v=v, f=f, fp=fp,
                phi=phi, w0=w0, x0=x0, r0=np.sqrt(x0), uold=uold, Rold=Rold,
                told=told, t=t, Jstep=jstep, Jtotal=1/rho, rho=rho, p=p,
                K=p0(x0), sigma=p0(x0)/bz0(x0)**g)


def verify_first():
    print("固定场 ΔW = W后 − W前，单位为每周期 J")
    for row in read("seed_test.json")["checks"]:
        for cyl, key in [(True, "cylinder"), (False, "seed_72")]:
            z = compare(row["mesh"], cyl)["actions"]["energy"]
            near(z["delta_W_J"], row[key]["actions"]["energy"]["delta_W_J"])
            print(row["mesh"], key, "体积积分 %+.12f  磁通积分 %+.12f" %
                  (z["delta_W_J"], z["flux_cost_J"]), "磁能差", z["delta_magnetic_J"])
    c, S, M = build([], GRID)
    base, e0 = c.energy(S, M)
    before = c.vals(S, M)
    p_before, rho_before = before[6:8]
    print("起点力 RMS", force(c,S,M)["force"])
    del c.last
    c.restack([PLAN[0][0]])
    mid, e1 = c.energy(S, M)
    np.testing.assert_array_equal(e0[:3], e1[:3])
    after = c.vals(S, M)
    for old, new in zip(before[:6], after[:6]):
        np.testing.assert_array_equal(old, new)  # Y, U, R, br, bt, bz
    print("F(s), w_b", fs, c.wb)
    for j in (48, 85):
        a = point(c, S, M, j)
        i = a["i"]
        near([a["p"],a["rho"]], [after[6][i,j],after[7][i,j]], 1e-13)
        print("目标点重排前的局部 p, rho", p_before[i,j], rho_before[i,j])
        print(" ".join(f"{k}={v:.10g}" for k, v in a.items()))
    sub = c.sub
    t = c.b[sub]*M[sub]/S[sub]
    weight = c.w[sub]*c.b[sub]*M[sub]
    dsig = c.K[sub]/c.srcB[sub]**g - p0(c.x[sub])/c.b[sub]**g
    A = t**(g-1)
    Abar = (M[sub]*A).mean(axis=1, keepdims=True)
    def cost(a):
        return E0*np.sum(weight*dsig*a)/(g-1)
    near(cost(A), base-mid)
    print("按 v 平均项、角向起伏项、两者之和 / J", cost(Abar), cost(A-Abar), cost(A))
    print("固定场后力 RMS", force(c,S,M)["force"])
    del c.last
    # 在没有先前重排时，sigma 仅依赖 w。首谐波的逆映射有 dw_old/da = f cos(v)。
    x, b = c.x[sub], c.b[sub]
    z = (c.fl-c.wb)/(1-c.wb)
    f = (1-c.wb)*(4*z*(1-z))**3
    sigma_w = p0(x)/b**g * (-8/(1-x) - g*bz0(x,1)/b) * fs/b
    slope = E0*np.sum(weight*A*sigma_w*f*np.cos(c.chi))/(g-1)
    trial = {}
    for amp in [-.18, -.124, -1e-5, 1e-5, .124]:
        c.restack([op(0,amp,1)])
        trial[amp] = base-c.energy(S,M)[0]
        print("首步正负号对照  a1=%+.6f   ΔW=%+.10f J" % (amp,trial[amp]))
    fd = (trial[1e-5]-trial[-1e-5])/2e-5
    near(fd, slope, 1e-5)
    print("dW/da₁ 在零点的解析积分、中心差分", slope, fd)
    c1, S1, M1 = build(PLAN[:1], GRID)
    res = audit(c1, S1, M1, full=True)
    end = res["release"]
    with (WORK / "history.csv").open(encoding="utf-8") as table:
        row = next(r for r in csv.DictReader(table) if r["branch"]=="energy" and r["step"]=="1")
    near([mid-base, mid, end-mid, end], [float(row[k]) for k in ("restack","mid","relax","release")])
    print("累计降能 起点、重排后、弛豫后 / J", base, mid, end)
    print("弛豫 ΔW磁、ΔU、ΔW / J", res["magnetic"]-e1[:3].sum(), res["internal"]-e1[3], mid-end)
    print("弛豫后", {k:float(res[k]) for k in ("force","mass","flux","entropy","Jmin","Jmax")})
    c1.restack([a for a, ds in PLAN[:2]])
    mid2 = c1.energy(S1, M1)[0]
    print("第二轮重排后累计降能 / J", mid2)
    near(mid2, read("results.json")["energy"]["history"][1]["mid"])


def verify_small_steps():
    """仅调用只算不写的 evaluate，复核另一条路径上的 66 和 77 条试扫记录。"""
    from restack_audit import evaluate, trial
    from refine import SMALL_STEPS
    plan = plans["smooth"]
    seq = [a for a, ds in plan[:6]]
    c,S,M = build(plan[:6], (11,416,1))
    batch = evaluate(c,S,M,seq,force(c,S,M),trial,.005,7)
    with (WORK/"early_66.csv").open(encoding="utf-8") as table:
        early = list(csv.DictReader(table))
    assert len(batch) == len(early) == 66
    near([r["restack_gain_J"] for r in batch], [float(r["restack_gain_J"]) for r in early])
    count = sum(r["net_gain_J"] is not None for r in batch)
    assert count == 36
    print("较缓分支首筛通过", count, "/", len(batch))
    with (WORK/"selection_77.csv").open(encoding="utf-8") as table:
        recorded = list(csv.DictReader(table))
    assert len(recorded) == 77
    c,S,M = build(plan[:6], (10,368,1))
    for n in range(7,14):
        batch = evaluate(c,S,M,seq,force(c,S,M),SMALL_STEPS,.001,n)
        valid = [r for r in batch if r["status"] == "pass"]
        win = max(valid,key=lambda r:r["net_gain_J"]) if valid else None
        if win:
            win["status"] = "chosen"
        print("较缓分支轮次、合格数、入选编号", n, len(valid), win["id"] if win else "无")
        for r, ref in zip(batch, recorded[(n-7)*11:(n-6)*11]):
            assert (r["id"],r["status"]) == (int(ref["id"]),ref["status"])
            near(r["restack_gain_J"],float(ref["restack_gain_J"]))
            if r["net_gain_J"] is not None:
                near(r["net_gain_J"],float(ref["net_gain_J"]))
        if not win:
            assert n == 13
            break
        d,k,l,beta = SMALL_STEPS[win["id"]-1]
        seq.append(op(d,-.025,k,.025*beta,l))
        assert seq[-1] == plan[n-1][0]
        S,M = stage(c,seq)


def verify_all():
    from scan import adaptive
    rows = history(PLAN, GRID)
    reference = read("results.json")["energy"]["history"]
    for key in ("release", "mid", "restack", "relax"):
        near([r[key] for r in rows], [r[key] for r in reference])
    for n in (5, 9):
        c, S, M = build(PLAN[:n], GRID)
        repeat = PLAN[:n] + [PLAN[n-1]]
        c.restack([act for act, ds in repeat])
        m = c.energy(S, M)[0]
        d, s, b = build(repeat, GRID)
        print("假如第 %d 轮重复上一步，固定场、整轮 ΔW / J" % (n+1),
              rows[n-1]["release"]-m, rows[n-1]["release"]-d.energy(s,b)[0])
    search = adaptive(PLAN[:9])
    near([r["gains"] for r in search], [r["gains"] for r in read("scan.json")["energy"]])
    print("主分支第 10 至 14 轮入选编号", [1+int(np.argmax(r["gains"])) for r in search if "action" in r])
    print("主分支第 15 轮旧候选库最优降能", max(search[-1]["gains"]))
    verify_small_steps()
    sys.path.insert(0, str(WORK/"stability"/"driven"))
    from verify import make_state, replay
    mesh = (18,840,2)
    path, probes = replay(make_state("energy",mesh), "energy","main",mesh)
    near(path[-1]["release"], path[-1]["raw_release"])
    near(path[-1]["release"], 187.63265552, 1e-6)
    print("后八轮累计降能和末态探针", path[-1]["release"], probes[-1])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--all", action="store_true", help="附加逐轮重放及候选筛选")
    options = args.parse_args()
    verify_first()
    if options.all:
        verify_all()
