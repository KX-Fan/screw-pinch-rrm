"""Reconstruct advected material curves for the M3D-C1 ideal mapping study.

The cross-section is labelled (R, Z), centred on the magnetic axis. Axial
position is s = z/L_z. All 13 contours are material labels, not isobars.
On a portable copy the stored contours suffice for all geometry plots.
"""
from pathlib import Path
import csv, sys, json
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = ROOT / 'zero_work_3d' / 'continuous_rrm'
FEED = SRC / 'stability' / 'driven'
DATA, FIG, PAN, QA = [HERE/n for n in ['data', 'figures', 'panels', 'qa']]
DATA.mkdir(exist_ok=True,parents=True)
KEYS = ['cylinder', 'seed', 'round14', 'round22']
LABELS = ['初始圆柱', '三维起点', '第 14 轮', '第 22 轮']
SHOW = (0,1,3)
LABELS3 = ['初始圆柱', '三维起点', '第 22 轮候选态']
COL = {0:'#8C4F82',1:'#805797',2:'#CC622C',3:'#00847E',4:'#83B1AC',5:'#225CA1',
       6:'#729CB9',7:'#729CB9',8:'#729CB9',9:'#729CB9',10:'#729CB9',11:'#729CB9',12:'#19354C'}

def rot(curve,s):
    ang = np.pi * s
    co,si = np.cos(ang),np.sin(ang)
    return curve @ np.array([[co,si],[-si,co]])

def push(curve, plan, inverse=False):
    from core import chart, U, Y1, Y2, Generator
    y=np.sum(curve**2,axis=1)
    theta=np.arctan2(curve[:,1],curve[:,0])
    v=(2*theta+np.pi)%(2*np.pi)-np.pi
    m=(y>Y1)&(y<Y2)&(np.abs(v)<U)
    out=curve.copy()
    if not np.any(m): return out
    yy=y[m].copy()
    a=v[m].copy()/U
    for row in (plan[::-1] if inverse else plan):
        k = row['k']
        t,P,_,_=chart(yy,k)
        t1,a=Generator(np.asarray(row['c'])).step(t,a,row['h']*(-1 if inverse else 1),False)
        yy-=np.log1p(-k*P*(t1-t))/k
    th=theta[m]+0.5*(a*U-v[m])
    out[m]=np.sqrt(yy)[:,None]*np.column_stack((np.cos(th),np.sin(th)))
    return out

def load():
    f=np.load(DATA/'material_contours.npz')
    rs=f['radii']
    return rs,[[f[f'{s}_{i}'] for i in range(len(rs))] for s in KEYS]

def build():
    sys.path.insert(0,str(FEED))
    plan=json.loads((FEED/'energy_main.json').read_text())
    assert [(r['it'],r['phase']) for r in plan]==[(i,p) for i in range(1,9) for p in ['swap','relax']]
    raw=[np.load(SRC/f'{s}_cuts.npz') for s in ('start','energy')]
    radii=raw[0]['radii']
    assert np.array_equal(radii,raw[1]['radii'])
    a = np.linspace(0,2*np.pi,1025)
    circle=np.stack([np.cos(a), np.sin(a)],axis=1)
    cyl=[circle*r for r in radii]
    seed,old= [[d['curve'+str(i)] for i in range(len(radii))] for d in raw]
    final=[push(c,plan) for c in old]
    err=max(np.max(np.abs(push(q,plan,True)-p)) for q,p in zip(final,old))
    assert err<1.e-12 and all(np.array_equal(c,d) for c,d in zip(final[5:],old[5:]))
    print('max forward-inverse error',err)
    curves=[cyl,seed,old,final]
    out={'radii':radii}
    rows=[]
    for name,group in zip(KEYS,curves):
        for i,c in enumerate(group):
            n=(len(c)-1)//2
            sym=np.max(np.abs(c[:n+1]+c[n:]))
            R=np.linalg.norm(c,axis=1)
            th=np.unwrap(np.arctan2(c[:,1],c[:,0]))
            assert sym < 1.e-12 and np.max(abs(c[-1]-c[0]))<1.e-12
            assert abs(th[-1]-th[0]-2*np.pi)<1.e-11 and R.min()>0
            if i==12:assert np.max(np.abs(R-1))<1.e-11
            out[f'{name}_{i}']=c
            rows.append([name, radii[i],len(c), R.min(), R.max(),sym, int(np.any(np.diff(th)<-1e-9))])
    np.savez_compressed(DATA/'material_contours.npz',**out)
    with (DATA/'surface_ranges.csv').open('w',newline='') as csvfile:
        w=csv.writer(csvfile)
        w.writerow(['stage','r0_over_a','vertices','min_radius_over_a','max_radius_over_a','half_turn_error','angular_fold'])
        w.writerows(rows)
    sel=final[3]
    alpha=np.unwrap(np.arctan2(sel[:,1],sel[:,0]))
    for ray in [.1,.14,.18,.21,.23]:
        j=np.where((alpha[:-1]-ray)*(alpha[1:]-ray)<=0)[0]
        if len(j)<3:continue
        radial=np.linalg.norm(sel,axis=1)
        u=(ray-alpha[j])/(alpha[j+1]-alpha[j])
        print('r0=0.19, angle',ray,'r=',radial[j]+(radial[j+1]-radial[j])*u)
    print('R0=.25',rows[-8])
    return radii,curves
if __name__=='__main__': build()
