"""Re-evaluate each selected phase and the implied zero-slope correction."""
from iterate import *
import csv
rows=[]
for k,alpha in CASES:
    eq=Cylinder(k)
    data=initial(eq,alpha,192)[0]
    with (HERE/'trajectory.csv').open() as file:
        for row in csv.DictReader(file):
            if float(row['k'])!=k:
                continue
            j,beta,angle,h=[float(row[key]) for key in ('j','beta','delta','h')]
            if row['kind']=='restack':
                a,q=curvature((data[0],data[1]+angle/j,*data[2:]),j,beta)
                b,_=curvature((data[0],data[1]+(angle+np.pi/2)/j,*data[2:]),j,beta)
                phi=np.arctan2(-a,b)
                phi=(phi+np.pi/2)%np.pi-np.pi/2
                newangle=angle+phi
                c,qq=curvature((data[0],data[1]+newangle/j,*data[2:]),j,beta)
                step=min(sum(kick(data,j,beta,newangle,sign*h)[2:]) for sign in [-1,1])
                rows.append(dict(k=k,it=row['it'],j=j,delta64=angle,correction=phi,
                                 slope192=a*SCALE,Wpp192=q*SCALE,corrected_slope=c*SCALE,
                                 corrected_Wpp=qq*SCALE,corrected_step=step))
                assert qq<0 and step<0
            data=kick(data,j,beta,angle,h)[0]
save('alias.csv',rows)
