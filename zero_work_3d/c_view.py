"""Exact physical-Z cuts. Field lines use an inverse of the cumulative axial flux angle."""
from c_chart import *
from scipy.interpolate import PchipInterpolator
A=.0015
def displace(R,t,z,V,a):
    br,bt,bz,p,rho=V
    f=a*(1-R**2)**8; fr=-16*a*R*(1-R**2)**7
    l=.5
    x=R*np.cos(t)+f*np.cos(l*z); y=R*np.sin(t)+f*np.sin(l*z)
    v=t-l*z
    det=1+fr*np.cos(v)
    dr=br+fr*br*np.cos(v)+l*f*bz*np.sin(v)
    dt=bt-fr*br*np.sin(v)+l*f*bz*np.cos(v)
    diff=t-np.arctan2(y,x)
    Br=(dr*np.cos(diff)-dt*np.sin(diff))/det
    Bt=(dt*np.cos(diff)+dr*np.sin(diff))/det
    return np.broadcast_arrays(x,y,Br,Bt,bz/det,p/det**g,rho/det)

def build(i):
    name=['star_4_2','star_4_2','peak_candidate','peak_candidate'][i]
    ext=json.loads((OUT/'extended_72.json').read_text()) if i==2 else None
    c=Chart(ext if i==2 else read(name))
    if i==0:c.f.c[:]=0.
    a=[0,0,0,A][i]
    R0=np.array([0,.08,.15,.20,.25,.32,.45,.70,1.])
    z=np.linspace(0,4*np.pi,65)[None,:,None];t=np.linspace(0,2*np.pi,513)[None,None,:]
    u=np.arange(8192)*2*np.pi/8192
    d=c.chart(np.maximum(R0,1e-12)**2,u)
    d['R'][0,:]=0.
    ids=(np.arange(513)*16*c.m)%8192
    vals=displace(d['R'][:,None,ids],t+.25*z,z,[k[:,None,ids] for k in d['V']],a)
    lines=[]
    Z=np.linspace(0,4*np.pi,1025)
    for k in [1,2,3,4,5,6,7]:
        uu=np.r_[u,2*np.pi]
        # Integrate the periodic T by its Fourier antiderivative, fixing the constant at 0.
        f=np.fft.rfft(d['T'][k]);f[0]=0;f[1:]/=1j*np.arange(1,len(f))
        b=np.fft.irfft(f); v=uu+(np.r_[b,b[0]]-b[0])
        inv=PchipInterpolator(v,uu);df=CubicSpline(uu,v)
        for t0 in [.12,2.0]:
            vline=df(c.m*t0%(2*np.pi))+c.m*d['h'][k,0]*Z
            turn=np.floor(vline/(2*np.pi))
            q=inv(vline%(2*np.pi))+2*np.pi*(turn+np.floor(c.m*t0/(2*np.pi)))
            X=R0[k]**2+c.f(np.clip(R0[k]**2,*c.kn[[0,-1]]))@np.cos(c.k[:,None]*q)
            Xr=np.sqrt(X); phi=q/c.m+.25*Z
            lines.append(np.stack([Xr*np.cos(phi)+a*(1-X)**8*np.cos(.5*Z),Xr*np.sin(phi)+a*(1-X)**8*np.sin(.5*Z),Z],axis=-1))
    label=['初始圆柱','四瓣 (4,2)','双叶 (2,1)','双相弯轴'][i]
    status=['初始平衡 · 交换不稳定','四阶谐波试探 · 未平衡','72 阶谐波试探 · 未平衡','60 阶加弯轴 · 未平衡'][i]
    r=json.loads((OUT/'thermal.json').read_text())[name+'_minimum'][-1]
    if i==2:r=ext['audits'][-1]
    if i==3: r=json.loads((OUT/'bent.json').read_text())[-1]
    if i==0:r=dict(w=W0,relative=0.)
    np.savez_compressed(OUT/f'view_{i}.npz',**dict(zip(['x','y','Br','Bt','Bz','p','rho'],vals)),z=z.ravel(),r=R0,lines=np.array(lines),label=label,status=status,w=r['w'],force=r['relative'])
    print(label,vals[0].shape,r['w'],r['relative'])
if __name__=='__main__':
    for i in range(4):build(i)
