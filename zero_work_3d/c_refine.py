"""Extend radial knots and angular resolution. Use the inexpensive helical functional
as predictor, then recompute all accepted energies via the constrained mass-angle solve."""
from c_chart import *

def extend(a,L,points,N,P,steps,margin,penalty):
    old=Chart(a);kn=np.unique(np.r_[a['kn'],points])
    q=Shape(kn,2,1,L,N,P,a['delta'],a['k'])
    b=np.pad(np.linalg.lstsq(q.F,old.f(q.r.ravel()),rcond=None)[0],((0,0),(0,L-a['L'])))
    assert np.max(abs(q.F@b[:,:a['L']+1]-old.f(q.r.ravel())))<1.e-12
    b=q.fit(b,Nit=steps,penalty=penalty,margin=margin,floor=4.e-5)
    guard=hq.lower(q,b,P=2048,sub=14)
    print(guard,flush=True)
    if guard['S_lower']<=0.0003:
        b[:,1:]*=(guard['J_lower']-.0003)/(guard['J_lower']-guard['S_lower'])
        guard=hq.lower(q,b,P=3072,sub=16)
    assert guard['S_lower']>0
    updated=dict(m=2,n=1,L=L,k=a['k'],kn=kn.tolist(),delta=a['delta'],coefficients=b.tolist(),guard=guard)
    rows=[]
    for n,p in [(8,3*L),(12,6*L),(20,10*L)]:
        r=audit(Chart(updated),n,p);rows.append(r)
        print(r['release'],r['relative'],r['peak'],r['S_min'],flush=True)
    updated['audits']=rows
    (OUT/f'extended_{L}.json').write_text(json.dumps(updated,indent=2))
    return updated
if __name__=='__main__':
    a=read('peak_candidate')
    a=extend(a,72,[.0621,.0624,.0626,.0628,.0634,.0645,.066,.068,.071],6,240,580,.004,3.e-11)
    a=extend(a,84,[.0615,.06245,.06255,.063,.0636,.065,.067,.069,.073],6,290,620,.003,2.e-11)
