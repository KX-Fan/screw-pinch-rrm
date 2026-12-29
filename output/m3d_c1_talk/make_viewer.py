"""Generate a single-file, offline stage and surface explorer from the saved contours."""
import csv
import json
import numpy as np
from geometry import HERE, DATA, load, rot, COL, LABELS, KEYS

def reduce_line(xy, tol=1.6e-5):
    """Keep actual vertices in contour order, including every resolved reversal."""
    if len(xy)<3:
        return xy
    d=xy[-1]-xy[0]
    t=np.clip((xy-xy[0])@d / max(1.e-26,d@d),0,1)
    errs=np.linalg.norm(xy-xy[0]-t[:,None]*d,axis=1)
    i=errs.argmax()
    if errs[i]<=tol:
        return xy[[0,-1]]
    return np.vstack((reduce_line(xy[:i+1],tol)[:-1],reduce_line(xy[i:],tol)))

def dataset():
    radii,curves=load()
    with (DATA/'energy_summary.csv').open() as fp:
        energy=[float(rr['W0_minus_W_J']) for rr in csv.DictReader(fp)]
    assert len(energy)==len(curves)==4 and abs(energy[3]-187.632656)<1.e-6
    lines=[]
    for group in curves:
        current=[]
        for xy in group:
            half=(len(xy)-1)//2
            assert np.max(abs(rot(xy[:half+1],1)-xy[half:]))<1.e-12
            halfline=reduce_line(xy[:half+1])[:-1]
            assert len(halfline)>25
            current.append(np.round(halfline,8).tolist())
        lines.append(current)
    return dict(r=radii.tolist(), stage=LABELS[:3]+['第 22 轮候选态'], keys=KEYS,
                c=[COL[i] for i in range(len(radii))],q=lines,release=energy)

HTML=r'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>磁剪切 screw pinch ｜ 物质磁面与 R–Z 截面</title>
<style>
:root{--ink:#19354C;--blue:#164B78;--teal:#00786f;--pale:#e3edf0;--muted:#4c677b;--orange:#b3501b}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#fff;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1600px;margin:auto;padding:clamp(16px,2.9vw,44px)}header,.toolbar,.controls,.row,.readout,.foot{display:flex;align-items:center;gap:14px;flex-wrap:wrap}header,.row,.readout,.foot{justify-content:space-between}
h1{margin:0;font-weight:650;line-height:1.45;font-size:clamp(20px,2.2vw,32px);letter-spacing:.025em}small,.tip,.foot{font-size:14px;color:var(--muted);line-height:1.7}
.kicker{font-size:13px;color:var(--teal);letter-spacing:.08em;font-weight:650;margin:0 0 5px}
output{font-weight:650}.energy{text-align:right}.energy output{display:block;color:var(--teal);font-size:clamp(23px,2vw,32px)}
nav{margin:22px 0 15px;display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid #c3d4dc}
button,select{appearance:none;border:1px solid #c1d1db;background:white;border-radius:6px;padding:8px 12px;font:inherit;font-size:14px;color:var(--ink);cursor:pointer;line-height:1.3}
select{appearance:auto}button:hover,select:hover{background:#f0f6f8}button:focus-visible,select:focus-visible,input:focus-visible,canvas:focus-visible{outline:3px solid #eda567;outline-offset:1px}
nav button{border:none;border-bottom:3px solid transparent;border-radius:0;padding:11px 3px;font-size:16px;font-weight:550}
nav button[aria-pressed=true]{color:var(--blue);background:#eff5f9;border-bottom-color:var(--blue)}
label{display:inline-flex;align-items:center;gap:5px;cursor:pointer;white-space:nowrap;font-size:14px}
input{accent-color:var(--teal);margin:0 3px}input[type=checkbox]{width:16px;height:16px}
.toolbar{justify-content:space-between}.controls{gap:10px 16px}
#png{color:var(--blue);border-color:#90adbd}
.plots{display:grid;grid-template-columns:1.96fr 1fr;gap:20px;margin-top:19px;border-block:1px solid var(--pale);padding:16px 0}
figure{margin:0;min-width:0}figcaption{display:flex;align-items:center;justify-content:space-between;font-size:16px;font-weight:620;gap:5px;flex-wrap:wrap}
#qshow{color:var(--orange)}.plots canvas{display:block;width:100%;height:clamp(305px,30.5vw,485px);background:white}
#scene{touch-action:none;cursor:grab}#scene:active{cursor:grabbing}
#stageview{padding-right:20px;border-right:1px solid var(--pale)}
#cutcontrols{margin:0 7%;display:flex;align-items:center;gap:8px;font-size:14px}
#cut{flex:1;min-width:50px;accent-color:var(--orange)}
#cuttool{font-size:13px;font-weight:400}#shortcuts{gap:6px}#shortcuts button{padding:6px 10px;font-size:13px}
#hint{font-size:13px;color:var(--muted)}.foot{align-items:flex-start;gap:8px;margin:16px 0}.foot p{margin:0}
.key{display:flex;align-items:center;gap:8px;font-size:14px}.key i{width:23px;border-top:3px solid currentColor}.key i.dashes{border-top:2px dashed #68859a}.key i.gold{border-color:#C08033}
@media(max-width:950px){.plots{grid-template-columns:1.6fr 1fr;gap:10px}#stageview{padding-right:10px}.row{gap:6px}#hint{font-size:12px}}
@media(max-width:720px){.plots{display:block}#stageview{padding:0 0 16px;border:0;border-bottom:1px solid var(--pale);margin-bottom:12px}#scene{height:clamp(205px,58vw,345px)}#section{height:min(91vw,420px)}nav button{font-size:13px}nav{margin-top:12px}.energy{text-align:left;display:flex;gap:10px;align-items:center}.controls{gap:8px}.tip,small{font-size:13px}.foot{font-size:13px}}
</style></head><body><main>
<header><div><p class="kicker">M3D-C1 初始平衡　／　理想 MHD 变分路径</p>
<h1>中心 q = 2 平台的三维磁面重排</h1></div><div class="energy"><small>每周期累计降能　W₀ − W</small><output id="energy"></output></div></header>
<nav id="stages" aria-label="计算阶段"></nav>
<div class="toolbar"><div class="controls"><label>物质磁面　r₀ / a <select id="surface"></select></label>
<label><input id="wall" type="checkbox" checked>固定外壁</label><label><input id="scale" type="checkbox">轴向等比例</label></div><button id="png">导出双图 PNG</button></div>
<div class="plots">
<figure id="stageview"><figcaption><span>三维磁面</span><small id="length"></small></figcaption>
<canvas tabindex="0" id="scene" aria-label="三维磁面，拖动或按方向键旋转，滚轮缩放"></canvas>
<div class="row"><div id="shortcuts" class="controls"><button id="reset">复位</button><button id="side">侧视</button><button id="front">轴向看</button><button id="plus" aria-label="放大">＋</button><button id="minus" aria-label="缩小">−</button></div><span id="hint">拖动旋转 · 滚轮缩放</span></div>
</figure>
<figure><figcaption><span>R–Z 横截面</span><label id="cuttool"><input type="checkbox" id="core" checked>放大核心</label></figcaption>
<canvas id="section" aria-label="与三维视图对应的物质磁面横截面"></canvas>
<div id="cutcontrols"><span>z / L<sub>z</sub></span> <input id="cut" aria-label="轴向截面位置" type="range" min="0" max="1" value="0" step="0.005"><output id="qshow"></output></div>
</figure></div>
<div class="foot"><div class="controls"><span class="key"><i id="swatch"></i><strong id="label"></strong></span><span class="key"><i class="gold"></i>所选截线</span><span class="key"><i style="color:#225CA1"></i>平台边缘 0.250</span><span class="key" id="wallkey"><i class="dashes"></i>外壁 1.000</span></div>
<p>两图均以初始半径 r₀ 标记磁面。右图的细线表示相邻物质面。</p></div>
<div class="tip" id="note"></div>
</main><script>
"use strict";
const data=__DATA__, PI=Math.PI, id=s=>document.getElementById(s), cv=id('scene'), sec=id('section');
const cos=Math.cos, sin=Math.sin, hypot=Math.hypot, ink='#19354c', blue='#225CA1',orange='#BA671E';
const C=data.q.map(g=>g.map(q=>q.concat(q.map(([x,y])=>[-x,-y]))));
let step=3, sel=3, phi=2.53, tilt=.63, roll=.145, zoom=1, s=0, drag=false, pending=false, timer;
const clamp=(x,a,b)=>Math.min(Math.max(a,x),b);
const label=i=>data.r[i].toFixed(3);
const hover=i=>i===12?' 固定外壁':i===5?' 平台边缘':'';
data.stage.forEach((name,k)=>{let b=document.createElement('button'); b.textContent=name;b.onclick=()=>{step=k;update()};id('stages').appendChild(b)});
data.r.forEach((r,i)=>id('surface').add(new Option(label(i)+hover(i),i)));
id('surface').value=sel;
function update(){
  Array.from(id('stages').children).forEach((b,k)=>b.setAttribute('aria-pressed',step===k));
  id('energy').textContent=data.release[step].toFixed(3)+' J';
  id('label').textContent='r₀ / a = '+label(sel);
  id('swatch').style.color=data.c[sel];
  id('length').textContent=id('scale').checked?'Lz = 4πa · 等比例':'Lz = 4πa · 轴向压缩至 0.40 倍';
  id('wall').disabled=sel===12;
  id('core').disabled=sel>=8;
  id('wallkey').style.display=id('wall').checked&&sel!==12?'flex':'none';
  id('qshow').textContent=s.toFixed(3);
  id('note').textContent=[
   '初始磁面为同心圆柱。q = 2 平台延伸至 r₀/a = 0.25，外侧存在磁剪切。',
   '双叶形变沿轴向每周期旋转 180°。拖动滑块移动截面，可观察相邻物质面的相对位置。',
   '连续重排后，部分径向射线可多次穿过同一物质面。磁面仍保持嵌套。',
   '第 22 轮保留了局部折返。计算仍可找到降低势能的扰动，尚未达到稳定基态。'
  ][step];
  schedule()
}
function schedule(){if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;draw()})}}
function draw(){
 const dpr=drag?1:Math.min(2.5,Math.max(1.45,devicePixelRatio));
 for(const v of [cv,sec]){
  const rc=v.getBoundingClientRect(),w=Math.round(dpr*rc.width),h=Math.round(dpr*rc.height);
  if(v.width!==w||v.height!==h){v.width=w;v.height=h}
 }
 render(cv,dpr); section(sec,dpr)
}
function render(canvas,dp){
 const ctx=canvas.getContext('2d'),W=canvas.width,H=canvas.height;
 const L=4*PI*(id('scale').checked?1:.40),outer=id('wall').checked&&sel!==12;
 const cp=cos(phi),sp=sin(phi),st=sin(tilt),ct=cos(tilt),cr=cos(roll),sr=sin(roll);
 const a=-st*cp*cr-sp*sr,b=-st*sp*cr+cp*sr,c=ct*cr,d=-st*cp*sr+sp*cr,e=-st*sp*sr-cp*cr,f=ct*sr,g=ct*cp,h=ct*sp,j=st;
 const line=C[step][sel],n=line.length;
 const rad=outer?1:Math.max(.11,...line.map(p=>hypot(...p)));
 const K=zoom*Math.min((W-40*dp)/(Math.abs(c*L)+2*rad*hypot(a,b)),(H-58*dp)/(Math.abs(f*L)+2*rad*hypot(d,e)));
 const px=(x,y,z)=>[W/2+K*(a*x+b*y+c*z),H/2-K*(d*x+e*y+f*z)];
 const rz=([x,y],t)=>[x*cos(PI*t)-y*sin(PI*t),y*cos(PI*t)+x*sin(PI*t)];
 const at=(p,t)=>px(...rz(p,t),L*(t-.5));
 function path(pts,color,lw,close=false,dash=false){
  ctx.beginPath();for(const p of pts)ctx.lineTo(...p);if(close)ctx.closePath();
  ctx.lineWidth=dp*lw;ctx.strokeStyle=color;ctx.setLineDash(dash?[dp*4,dp*4]:[]);ctx.lineJoin='round';ctx.stroke();ctx.setLineDash([])
 }
 ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);
 const arc=(t,r=1)=>Array.from({length:256},(_,i)=>px(r*cos(PI*i/128),r*sin(PI*i/128),L*(t-.5)));
 if(outer){
   for(let k=1;k<4;k++)path(arc(k/4),'#d3e0e7',.85,true,true);
   for(let k=0;k<10;k++){let x=cos(phi+PI*k/5),y=sin(phi+PI*k/5);path([px(x,y,-L/2),px(x,y,L/2)],'#dce5eb',.85)}
   for(let t of [0,1])path(arc(t),'#88a1b3',1.15,true)
 }
 path([px(0,0,-L/2),px(0,0,L/2)],'#95aab9',.9,false,true);
 const frame=ctx.getImageData(0,0,W,H),rgba=frame.data,depth=new Float32Array(W*H).fill(-1.e6);
 const rgb=data.c[sel].slice(1).match(/../g).map(x=>parseInt(x,16));
 // Opaque orthographic triangle rasterization with a depth test. Normals use dX/dt × dX/ds.
 function tri(p,q,r){
  let x0=p[0],y0=p[1], u=q[0]-x0,v=q[1]-y0, w=r[0]-x0,l=r[1]-y0,det=u*l-v*w;
  if(Math.abs(det)<1.e-9)return;
  const x1=Math.max(0,Math.ceil(Math.min(x0,q[0],r[0]))),x2=Math.min(W-1,Math.floor(Math.max(x0,q[0],r[0]))),
  y1=Math.max(0,Math.ceil(Math.min(y0,q[1],r[1]))),y2=Math.min(H-1,Math.floor(Math.max(y0,q[1],r[1])));
  if(x2<x1||y2<y1)return;
  const da=l/det,db=-v/det;
  for(let y=y1;y<=y2;y++){
   let m=((x1-x0)*l-(y-y0)*w)/det,t=((y-y0)*u-(x1-x0)*v)/det;
   for(let x=x1;x<=x2;x++,m+=da,t+=db){
    if(m< -1.e-7||t< -1.e-7||m+t>1.0000001)continue;
    let i=y*W+x,o=1-m-t,z=o*p[2]+m*q[2]+t*r[2];if(z<depth[i])continue;
    depth[i]=z;let shade=o*p[3]+m*q[3]+t*r[3];i*=4;
    let D=Math.min(1,.59+shade*.76),F=255*Math.max(0,shade-.52)*.98;
    rgba[i]=D*rgb[0]+F;rgba[i+1]=D*rgb[1]+F;rgba[i+2]=D*rgb[2]+F;
   }
  }
 }
 const normals=line.map(([x,y],i)=>{
   let before=line[(i+n-1)%n],after=line[(i+1)%n];
   let la=hypot(x-before[0],y-before[1]),lb=hypot(x-after[0],y-after[1]);
   let dx=(x-before[0])/la+(after[0]-x)/lb,dy=(y-before[1])/la+(after[1]-y)/lb;
   let dz=PI*(x*dx+y*dy)/L,mag=hypot(dx,dy,dz)||1;
   return [dy/mag,-dx/mag,dz/mag]
 });
 const N=drag?36:128;
 let prev;
 for(let k=0;k<=N;k++){
   let t=k/N,co=cos(PI*t),si=sin(PI*t),z=L*(t-.5);
   let next=line.map(([x,y],i)=>{
     let [dx,dy,dz]=normals[i],nx=dx*co-dy*si,ny=dx*si+dy*co,xx=x*co-y*si,yy=x*si+y*co;
     let nz=g*nx+h*ny+j*dz,lit=(-.34*(a*nx+b*ny+c*dz)+.65*(d*nx+e*ny+f*dz)+.68*nz)*Math.sign(nz);
     let val=.19+.69*Math.max(0,lit)+.13*Math.pow(1-Math.abs(nz),3);
     if(nz<0)val*=.56;
     return [W/2+K*(a*xx+b*yy+c*z),H/2-K*(d*xx+e*yy+f*z),g*xx+h*yy+j*z,val];
   });
   if(k>0)for(let i=0;i<n;i++){
    let m=(i+1)%n;
    tri(prev[i],prev[m],next[m]);tri(prev[i],next[m],next[i])
   }
   prev=next
 }
 ctx.putImageData(frame,0,0);
 if(outer){
  for(const p of [phi+PI/2,phi-PI/2])path([px(cos(p),sin(p),-L/2),px(cos(p),sin(p),L/2)],'#9bb0c0',1);
  path(arc(st>=0?1:0),'#6b889c',1.15,true);
 }
 if(Math.abs(ct)>.08)path(line.map(p=>at(p,st>=0?1:0)),'#153c50',.7,true);
 const cut=line.map(p=>at(p,s));path(cut,'#ffffffa8',3.4,true);path(cut,'#DB8429',1.85,true);
 if(outer)path(arc(s),'#c8884190',.9,true,true);
 if(zoom<=1.03&&Math.abs(ct)>.24){
  ctx.textAlign='center';ctx.fillStyle=ink;ctx.font='500 '+13*dp+'px sans-serif';
  for(let t of [0,1]){
   let [x,y]=px(0,0,(t-.5)*L);
   ctx.fillText(t===0?'z = 0':'z = Lz',clamp(x,dp*28,W-dp*28),clamp(y+rad*hypot(d,e)*K+20*dp,17*dp,H-5*dp))
  }
 }
}
function section(canvas,dp){
 const ctx=canvas.getContext('2d'),W=canvas.width,H=canvas.height,core=id('core').checked;
 const half=core?.52:1.045,K=(Math.min(W,H)-72*dp)/(half*2);
 const cx=W/2+2*dp,cy=H/2-3*dp;
 const coord=(x,y)=>[cx+x*K,cy-y*K];
 ctx.fillStyle='white';ctx.fillRect(0,0,W,H);
 const ticks=core?[-.4,-.2,0,.2,.4]:[-1,-.5,0,.5,1];
 ctx.font=12*dp+'px sans-serif';ctx.fillStyle='#577084';ctx.strokeStyle='#dee8ee';ctx.lineWidth=dp*.72;
 for(let r of ticks){
  ctx.beginPath();ctx.moveTo(...coord(r,-half));ctx.lineTo(...coord(r,half));ctx.moveTo(...coord(-half,r));ctx.lineTo(...coord(half,r));ctx.stroke();
  ctx.textAlign='center';ctx.fillText(r,cx+K*r,cy+K*half+16*dp);
  ctx.textAlign='right';ctx.fillText(r,cx-half*K-5*dp,cy-r*K+4*dp)
 }
 ctx.textAlign='center';ctx.fillStyle=ink;ctx.font='italic '+14*dp+'px sans-serif';
 ctx.fillText('R / a',cx,cy+K*half+34*dp);ctx.fillText('Z / a',cx-half*K+12*dp,cy-K*half-8*dp);
 ctx.save();ctx.beginPath();ctx.rect(cx-K*half,cy-K*half,2*K*half,2*K*half);ctx.clip();
 const order=[12,10,9,8,7,6,5,3,2,1].filter(i=>i!==sel&&(i!==12||id('wall').checked));order.push(sel);
 for(let i of order){
  ctx.beginPath();let co=cos(s*PI),si=sin(s*PI);
  for(let [x,y] of C[step][i])ctx.lineTo(...coord(x*co-y*si,y*co+x*si));
  ctx.closePath();
  if(i===sel){ctx.fillStyle=data.c[i]+'18';ctx.fill()}
  ctx.strokeStyle=data.c[i]+(i===sel||i===5||i===12?'ff':'a6');
  ctx.lineWidth=(i===sel?2.55:i===5||i===12?1.55:1)*dp;ctx.lineJoin='round';ctx.stroke()
 }
 ctx.restore()
}
function reset(){phi=2.53;tilt=.63;roll=.145;zoom=1;schedule()}
id('surface').onchange=()=>{sel=+id('surface').value;id('core').checked=sel<=7;update()};
id('cut').oninput=()=>{s=+id('cut').value;update()};
for(let k of ['wall','scale','core'])id(k).onchange=update;
id('reset').onclick=reset;id('side').onclick=()=>{phi=2.05;tilt=0;roll=0;zoom=1;schedule()};
id('front').onclick=()=>{phi=PI;tilt=PI/2;roll=0;zoom=1;schedule()};
function magnify(x){zoom=clamp(zoom*x,.4,5);schedule()}
id('plus').onclick=()=>magnify(1.25);id('minus').onclick=()=>magnify(.8);
let x0,y0;
cv.onpointerdown=e=>{drag=true;x0=e.clientX;y0=e.clientY;cv.setPointerCapture(e.pointerId)};
cv.onpointermove=e=>{if(!drag)return;tilt+=(e.clientX-x0)*.008;phi+=(e.clientY-y0)*.01;x0=e.clientX;y0=e.clientY;schedule()};
cv.onlostpointercapture=cv.onpointerup=cv.onpointercancel=()=>{drag=false;schedule()};
cv.onwheel=e=>{e.preventDefault();magnify(Math.exp(-.001*e.deltaY))};
cv.onkeydown=e=>{if(!e.key.startsWith('Arrow'))return;e.preventDefault();tilt+=.085*((e.key==='ArrowRight')-(e.key==='ArrowLeft'));phi+=.085*((e.key==='ArrowDown')-(e.key==='ArrowUp'));schedule()};
id('png').onclick=()=>{
 const out=document.createElement('canvas');out.width=3000;out.height=1190;
 const ctx=out.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,3000,1190);
 ctx.fillStyle=ink;ctx.font='600 47px sans-serif';ctx.fillText(data.stage[step]+'    ·    r₀ / a = '+label(sel),68,78);
 ctx.textAlign='right';ctx.fillText('R–Z 截面    z / Lz = '+s.toFixed(3),2910,78);
 const left=document.createElement('canvas'),right=document.createElement('canvas');
 left.width=1910;left.height=947;right.width=970;right.height=947;
 render(left,2.5);section(right,2.5);
 ctx.drawImage(left,32,115);ctx.drawImage(right,1995,115);
 ctx.fillStyle=ink;ctx.font='36px sans-serif';ctx.textAlign='left';ctx.fillText(id('length').textContent+'     /     W₀ − W = '+id('energy').textContent,68,1140);
 ctx.textAlign='right';ctx.fillText('橙色线标出横截面位置',2910,1140);
 let a=document.createElement('a');a.download=data.keys[step]+'_r'+label(sel)+'_z'+s.toFixed(3)+'.png';a.href=out.toDataURL('image/png');a.click()
};
window.onresize=schedule;update();
</script></body></html>'''
if __name__=='__main__':
    result=HERE/'viewer.html'
    result.write_text(HTML.replace('__DATA__',json.dumps(dataset(),ensure_ascii=False,separators=(',',':'))),encoding='utf-8')
    print(result,result.stat().st_size)
