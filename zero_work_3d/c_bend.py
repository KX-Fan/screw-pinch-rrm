"""Independent-phase bend. Eulerian derivatives after the second ideal push-forward."""
from c_chart import *
from c_view import A
def pushed(r,v,vals,a):
    br,bt,bz,p,rho=vals
    f=a*(1-r**2)**8; fr=-16*a*r*(1-r**2)**7; l=.5
    cc=np.cos(v);ss=np.sin(v)
    j=1+fr*cc
    return np.array([(br*j+l*f*bz*ss)/j,(bt-fr*br*ss+l*f*bz*cc)/j,bz/j,p/j**g,rho/j]),j
def run(c,N,P,K,a):
    put=np.zeros(6);pk=div=0;J=1;JJ=1
    m=c.m; l=.5
    for d in c.batches(N,P,True,True):
        x,S,R,w,b=[d[k] for k in ['x','S','R','w','b']]
        V=np.array(d['V']);dr,du=d['dr'],d['du']
        for v in (np.arange(K)+.5)*2*np.pi/K:
            Y,j=pushed(R,v,V,a)
            e=1e-21j
            gr=pushed(R+e,v,V+e*dr,a)[0].imag/e.imag
            gt=pushed(R,v+e,V+m*e*du,a)[0].imag/e.imag/R
            gz=pushed(R,v-e*l,V-e*m*c.l*du,a)[0].imag/e.imag
            gt[0]-=Y[1]/R;gt[1]+=Y[0]/R
            # A = [[j,0,l*f*sin v],[-fr*sin v,1,l*f*cos v],[0,0,1]].
            f=a*(1-R**2)**8;fr=-16*a*R*(1-R**2)**7
            gr=(gr+gt*(fr*np.sin(v)))/j
            gz-=l*f*(np.sin(v)*gr+np.cos(v)*gt)
            cr,ct,cz=gt[2]-gz[1],gz[0]-gr[2],gr[1]-gt[0]
            br,bt,bz,p,rho=Y
            ff=(ct*bz-cz*bt-gr[3])**2+(cz*br-cr*bz-gt[3])**2+(cr*bt-ct*br-gz[3])**2
            gg=gr[3]**2+gt[3]**2+gz[3]**2
            pk=max(pk,np.sqrt(ff.max())); div=max(div,abs(gr[0]+gt[1]+gz[2]).max())
            J=min(J,(1/rho).min());JJ=max(JJ,(1/rho).max())
            put+=np.array([(w*z).sum() for z in [
                .5*(S*j*(br**2+bt**2+bz**2)-b*b*(1+x*om(x)**2)),(S*j*p-p0(x))/(g-1),S*j*ff,S*j*gg,S*j*(br*gr[3]+bt*gt[3]+bz*gz[3])**2,S*j]])/K
    return dict(N=N,P=P,K=K,axis=a,dB=put[0]*E0,dU=put[1]*E0,w=W0+sum(put[:2]),release=-sum(put[:2])*E0,
        relative=np.sqrt(put[2]/put[3]),force=np.sqrt(put[2]),gradp=np.sqrt(put[3]),bdotp=np.sqrt(put[4]),vol=put[5],J_min=J,J_max=JJ,peak=pk,div=div)
if __name__=='__main__':
    c=Chart(read('peak_candidate'))
    rows=[]
    for N,P,K in [(6,160,6),(10,256,8),(16,420,12)]:
        r=run(c,N,P,K,A);print(r,flush=True);rows.append(r)
        (OUT/'bent.json').write_text(json.dumps(rows,indent=2))
