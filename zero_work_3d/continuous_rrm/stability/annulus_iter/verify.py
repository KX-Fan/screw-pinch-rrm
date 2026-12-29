"""Replay checks independent of small-step increments."""
from iterate import *
from mixed import reconstruct,matrix
import csv

def certify():
    results=[]
    for k,alpha in CASES:
        eq=Cylinder(k)
        for n in (128,192,256):
            data,J,x=reconstruct(k,alpha,n)
            r,v,br,bt,bz,pressure,vol=data
            wm=SCALE*np.sum(vol*(br**2+bt**2+bz**2-eq.b(x)**2*(1+x*eq.om(x)**2)/J))/2
            wt=SCALE*np.sum(vol*(pressure-p(x)/J))/(GAMMA-1)
            direct=wm+wt
            with (HERE/'audit.csv').open() as file:
                ref=[row for row in csv.DictReader(file)
                     if float(row['k'])==k and int(row['N'])==192]
            assert all(float(row['dW_step'])<0 for row in ref)
            assert all(float(row['wpp'])<0 and float(row['wpp_fd'])<0
                       for row in ref if row['kind']=='restack')
            assert abs(direct-float(ref[-1]['dW_total']))<5e-7
            beta=-.1
            wp,Q,val,vec=matrix(data,beta)
            for j in MODES:
                for off,angle in [(0,0.),(len(MODES),np.pi/2)]:
                    pos=j-1+off
                    slope,curve=curvature((r,v+angle/j,*data[2:]),j,beta)
                    assert abs(wp[pos]-slope*SCALE)<1e-7
                    assert abs(Q[pos,pos]-curve*SCALE)<1e-7
            with (HERE/'trajectory.csv').open() as file:
                rows=[row for row in csv.DictReader(file) if float(row['k'])==k]
            for row in rows[::-1]:
                j,beta,angle,h=[float(row[key]) for key in ('j','beta','delta','h')]
                data=kick(data,j,beta,angle,-h)[0]
            start=initial(eq,alpha,n)[0]
            err=max(np.max(abs(a-b)) for a,b in zip(start,data))
            assert err<1e-10
            print(k,n,direct,err)
            results.append(dict(k=k,N=n,material_dW_J=direct,
                                inverse_error=err,Br_max=np.max(abs(br))))
    save('verify.csv',results)
if __name__=='__main__':
    certify()
