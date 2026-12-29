"""Build an offline map of each accepted finite interchange, from the stored physical maps."""
import csv
from pathlib import Path
import base64
import json
import numpy as np
from core import HERE, U, Y1, Y2, chart, Generator

NV, NR = 341, 201
LIMIT = 0.018


def fields(row):
    assert (
        np.isclose(U, 0.74)
        and np.isclose(Y1, 0.025**2)
        and np.isclose(Y2, 0.425**2)
    )
    r, v = np.meshgrid(
        np.linspace(0.45, 0, NR), np.linspace(-0.85, 0.85, NV), indexing="ij"
    )
    data = np.zeros_like(r)
    inside = (r * r > Y1) & (r * r < Y2) & (abs(v) < U)
    y = r[inside] ** 2
    k = row["k"]
    t, P, _, _ = chart(y, k)
    gen = Generator(np.array(row["c"]))
    tn, hn = gen.step(t, v[inside] / U, row["h"], False)
    dy = -np.log1p(-k * P * (tn - t)) / k
    data[inside] = np.sqrt(y + dy) - np.sqrt(y)
    back, old = gen.step(tn, hn, -row["h"], False)
    assert np.max(abs(back - t)) < 1e-11 and np.max(abs(old - v[inside] / U)) < 1e-11
    assert data.min() < 0 < data.max() and abs(data).max() < LIMIT
    raw = np.rint(data * 1e6).astype("<i2")
    return dict(
        pixels=base64.b64encode(raw.tobytes()).decode(), lo=data.min(), hi=data.max()
    )


def read(name):
    with (HERE / name).open() as f:
        return [r for r in csv.DictReader(f) if r["kind"] == "main"]


def build():
    audit = read("audit.csv")
    probes = read("probes.csv")
    mesh = lambda r: tuple(int(r[key]) for key in ("N", "P", "split"))
    finest = max(map(mesh, audit))
    assert finest == max(map(mesh, probes))
    data = dict(nv=NV, nr=NR, mesh=finest, limit=LIMIT)
    for b in ["smooth", "energy"]:
        logs = json.loads((HERE / (b + "_main.json")).read_text())
        steps = [r for r in logs if r["phase"] == "swap"]
        assert len(steps) == 8
        a = {
            (int(r["it"]), r["phase"]): r
            for r in audit
            if mesh(r) == finest and r["branch"] == b
        }
        p = {
            int(r["it"]): int(r["negative"])
            for r in probes
            if mesh(r) == finest and r["branch"] == b
        }
        ref = float(a[0, "seed"]["release"])
        prev = ref
        out = []
        for i, step in enumerate(steps, 1):
            x, y = a[i, "swap"], a[i, "relax"]
            assert i == step["it"] and float(x["h"]) == step["h"]
            gain = -float(x["delta_W"])
            relax = -float(y["delta_W"])
            release = float(y["release"])
            assert abs(prev + gain + relax - release) < 1e-8 and float(x["wpp"]) < 0
            out.append(
                dict(
                    h=step["h"],
                    swap=gain,
                    relax=relax,
                    total=release,
                    extra=release - ref,
                    slope=float(x["wp"]),
                    curve=float(x["wpp"]),
                    n0=p[i - 1],
                    n1=p[i],
                    **fields(step)
                )
            )
            prev = release
        data[b] = out
        print(
            b, finest, ref, prev, min(r["lo"] for r in out), max(r["hi"] for r in out)
        )
    return data


TEMPLATE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>交换方向如何随迭代变化 · Screw pinch</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#172f40;background:#f6f7f6;font:15px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:0 auto;padding:30px 34px}
header,.controls,.key,.line,footer{display:flex;align-items:center;justify-content:space-between;gap:12px}
h1{margin:0;font-size:clamp(23px,3vw,32px);letter-spacing:.02em;font-weight:670}
header small{font:600 12px/1.4 system-ui;letter-spacing:.15em;color:#417267}
p{margin:5px 0 0;color:#576d7b}
button{font:inherit;line-height:1.35;color:#344e5f;background:transparent;cursor:pointer;border:1px solid transparent;border-radius:6px;padding:8px 12px}
button[aria-pressed=true]{color:white;background:#174c56}button:hover{border-color:#568089}
nav{display:flex;align-items:center;gap:2px;background:#e6ecec;border-radius:8px;padding:3px}
.controls{margin:22px 0 16px;flex-wrap:wrap}#rounds{display:flex;gap:5px;align-items:center}#rounds button{padding:7px 0;width:35px;border:1px solid #c5d1d6}#rounds button[aria-pressed=true]{border-color:#174c56}
.panel{background:white;border:1px solid #dce3e5;border-radius:12px;display:grid;grid-template-columns:minmax(0,1fr) 282px;overflow:hidden}
figure{margin:0;padding:20px 24px 15px}aside{padding:22px 21px;border-left:1px solid #dce3e5;background:#fcfdfd}
h2{font-size:18px;font-weight:650;line-height:1.35;margin:0}.unit{font-size:13px;color:#627682}
#plot{position:relative;margin:14px 4px 0 46px}canvas{display:block;width:100%;aspect-ratio:1.87;cursor:crosshair;border:1px solid #99aeb8;touch-action:pan-y}
.tick{position:absolute;font-size:12px;line-height:1.1;color:#617788;white-space:nowrap;pointer-events:none}
.x{top:calc(100% + 7px);transform:translateX(-50%)}.y{right:calc(100% + 8px);transform:translateY(-50%)}
#xlabel{text-align:center;margin:26px 0 12px 45px;color:#486274;font-size:13px}
#legend{display:flex;align-items:center;justify-content:center;gap:8px;font-size:13px}
#scale{background:linear-gradient(90deg,#205599,#72b2cf,#f9faf7,#ee9676,#ae2d31);height:10px;width:40%;border-radius:2px;position:relative}
#scale:after{content:'0';position:absolute;top:8px;left:50%;transform:translateX(-50%);color:#667c89}
#info{font-size:13px;color:#4a6575;text-align:center;margin:20px 0 0;min-height:22px}
#chartTip{position:absolute;background:#182e3b;color:white;border-radius:4px;font-size:12px;line-height:1.65;padding:6px 10px;pointer-events:none}
.row{display:flex;align-items:baseline;justify-content:space-between;gap:8px;color:#576c78;padding:4px 0;font-size:14px}
.row b{font-size:17px;color:#172f40;font-weight:600}
hr{border:0;border-top:1px solid #dce3e5;margin:14px 0}.large{font:600 28px/1.32 system-ui;color:#174c56;letter-spacing:-.02em}
.tag{color:#236359;font-size:13px;margin-top:5px}.small{font-size:13px;color:#526a79;line-height:1.66}
#progress{display:flex;gap:6px;height:56px;margin:12px 0 4px;align-items:end;border-bottom:1px solid #cedbdb}
#progress button{border:none;border-radius:2px 2px 0 0;background:#b3cbcf;flex:1;padding:0;min-width:0}
#progress button[aria-pressed=true]{background:#24645f}
#progress button:hover{background:#59948c}.guide{display:grid;grid-template-columns:1fr 1fr;gap:25px;margin:18px 0 10px}.guide strong{color:#294755}
footer{border-top:1px solid #d1dce0;margin-top:18px;padding-top:12px;color:#617582;font-size:12px;flex-wrap:wrap}
@media(max-width:820px){main{padding:18px 14px}.panel{grid-template-columns:1fr}aside{border:0;border-top:1px solid #dce3e5}figure{padding:16px 14px}#rounds{gap:4px}#rounds button{width:31px}.guide{grid-template-columns:1fr;gap:8px}header small{display:none}canvas{aspect-ratio:1.45}.line{flex-wrap:wrap}.unit{font-size:12px}}
@media(max-width:450px){#rounds button{width:28px}#rounds{font-size:13px}#plot{margin-left:35px}.tick{font-size:11px}#legend{font-size:11px}#xlabel{margin-left:20px}.row{font-size:14px}#scale{width:35%}}
</style>
<main>
<header><h1>每一轮，磁通管往哪里交换？</h1><small>SCREW PINCH &nbsp; / &nbsp; RRM</small></header>
<p>颜色表示一次重排后的径向位移。红色向外，蓝色向内。所有轮次共用同一色标。</p>
<div class="controls">
<nav aria-label="选择起始构型"><button id="smooth">较缓剖面</button><button id="energy">较低势能</button></nav>
<div id="rounds" aria-label="选择反馈轮次">反馈轮次&nbsp;</div>
</div>
<div class="panel">
<figure>
<div class="line"><h2 id="title"></h2><span class="unit">纵轴　物理半径 R/a</span></div>
<div id="plot"><canvas id="map" aria-label="径向位移随螺旋相位与物理半径的分布"></canvas><div hidden id="chartTip"></div></div>
<div id="xlabel">螺旋相位 v = 2Θ − 2πZ/L<sub>z</sub>　(rad)</div>
<div id="legend"><span style="color:#235994">向内 −0.018</span><div id="scale"></div><span style="color:#a4332e">+0.018 向外</span></div>
<p id="info"></p>
</figure>
<aside aria-live="polite">
<h2>本轮能量变化</h2>
<div id="stats"></div>
<hr><span class="small">相对初始圆柱累计降能</span>
<div class="large" id="total"></div>
<div class="tag" id="extra"></div>
<div id="progress" aria-label="各轮相对本分支起点的累计降能"></div>
<div class="key unit"><span>第 1 轮</span><span>新增降能</span><span>第 8 轮</span></div>
<hr><div class="small" id="status"></div>
</aside>
</div>
<div class="guide small">
<div><strong>如何读图</strong><br>这是单螺旋扇区的展开图。虚线框内为交换支撑区，0.025 &lt; R/a &lt; 0.425，|v| &lt; 0.74。横纵坐标取自每轮交换前，底边是磁轴。图中只显示该次交换，不含后续弛豫或先前累积变形。</div>
<div><strong>如何选方向</strong><br>在一阶能量变化为零的方向中，比较负曲率与剩余力变化，选出方向后试算有限步长。每轮结束都重新计算。负方向数只统计当前试探空间，不能据此给出全柱稳定性结论。</div>
</div>
<footer><span id="mesh"></span><span>移动指针或轻触图面读数　·　键盘 ← → 切换轮次</span></footer>
</main>
<script>
const D=__DATA__, el=id=>document.getElementById(id), plot=el('plot'),canvas=el('map'), ctx=canvas.getContext('2d');
let branch='smooth',index=0,grid;
const rgb=[[32,85,153],[114,178,207],[249,250,247],[238,150,118],[174,45,49]];
const signed=(a,n)=>(a<0?'−':a>0?'+':'')+Math.abs(a).toFixed(n);
const press=(b,on)=>b.setAttribute('aria-pressed',String(on));
const change=i=>{index=Math.max(0,Math.min(i,7));render()};
for(let i=0;i<8;i++){
 let b=document.createElement('button');b.textContent=i+1;b.onclick=()=>change(i);el('rounds').append(b);
 let h=document.createElement('button');h.onclick=()=>change(i);el('progress').append(h);
}
for(let key of ['smooth','energy'])el(key).onclick=()=>{branch=key;render()};
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')change(index+1);if(e.key==='ArrowLeft')change(index-1)});
for(let x of [-.74,-.37,0,.37,.74]){
 let l=document.createElement('div');l.className='tick x';l.style.left=(x+.85)/1.7*100+'%';l.textContent=x;plot.append(l);
}
for(let r of [0,.1,.2,.3,.4,.45]){
 let l=document.createElement('div');l.className='tick y';l.style.top=(1-r/.45)*100+'%';l.textContent=r;plot.append(l);
}
const row=(label,value)=>'<div class="row"><span>'+label+'</span><b>'+value+'</b></div>';
function render(){
 let arr=D[branch],r=arr[index];
 el('chartTip').hidden=true;
 for(let key of ['smooth','energy'])press(el(key),key===branch);
 [...el('rounds').children].forEach((b,i)=>press(b,index===i));
 [...el('progress').children].forEach((b,i)=>{
   press(b,index===i); b.style.height=(arr[i].extra/arr[7].extra*100)+'%';
   b.title='第 '+(i+1)+' 轮　新增降能 '+arr[i].extra.toFixed(5)+' J';b.setAttribute('aria-label',b.title);
 });
 el('title').textContent='第 '+(index+1)+' 轮 · 单次交换 ΔR/a';
 el('stats').innerHTML='<div style="height:10px"></div>'+row('交换降能',r.swap.toFixed(5)+' J')+row('随后弛豫降能',r.relax.toFixed(5)+' J')+row('负方向数',r.n0+' → '+r.n1)+row('交换曲率 W″',signed(r.curve,4)+' J')+row('实际步长 h',signed(r.h,2));
 el('total').textContent=r.total.toFixed(4)+' J';
 el('extra').textContent='本分支反馈迭代新增 '+r.extra.toFixed(5)+' J';
 el('status').textContent='本轮弛豫后仍有 '+r.n1+' 个负曲率方向。当前构型尚未达到稳定平衡。';
 el('mesh').textContent='审计网格 N = '+D.mesh[0]+'，P = '+D.mesh[1]+'，分段细分倍数 '+D.mesh[2];
 el('info').textContent='本轮位移范围　'+signed(r.lo,5)+' 至 '+signed(r.hi,5);
 const binary=atob(r.pixels);grid=new Int16Array(D.nv*D.nr);
 const source=document.createElement('canvas');source.width=D.nv;source.height=D.nr;
 const c=source.getContext('2d'),image=c.createImageData(D.nv,D.nr);
 for(let i=0;i<grid.length;i++){
   grid[i]=binary.charCodeAt(2*i)+256*binary.charCodeAt(2*i+1);
   const t=2+2*grid[i]*1e-6/D.limit, j=Math.min(3,Math.floor(t)), f=t-j;
   for(let k=0;k<3;k++)image.data[4*i+k]=rgb[j][k]*(1-f)+rgb[j+1][k]*f;
   image.data[4*i+3]=255;
 }
 c.putImageData(image,0,0);
 const w=canvas.width=1360,h=canvas.height=800;
 ctx.drawImage(source,.5,.5,D.nv-1,D.nr-1,0,0,w,h);
 ctx.setLineDash([9,7]);ctx.strokeStyle='#516572';ctx.lineWidth=1.8;
 ctx.strokeRect(w*.11/1.7,h*.025/.45,w*1.48/1.7,h*.4/.45);
 ctx.setLineDash([]);ctx.strokeStyle='#19394f';ctx.lineWidth=5;ctx.beginPath();ctx.moveTo(0,h);ctx.lineTo(w,h);ctx.stroke();
}
canvas.addEventListener('pointermove',read);canvas.addEventListener('pointerdown',read);
canvas.addEventListener('pointerleave',()=>el('chartTip').hidden=true);
function read(e){
 const b=canvas.getBoundingClientRect(),x=Math.max(0,Math.min(1,(e.clientX-b.left)/b.width)),y=Math.max(0,Math.min(1,(e.clientY-b.top)/b.height));
 const i=Math.round(x*(D.nv-1)),j=Math.round(y*(D.nr-1)),tip=el('chartTip');
 tip.hidden=false;tip.innerHTML='R/a = '+(.45*(1-j/(D.nr-1))).toFixed(4)+'<br>v = '+(i/(D.nv-1)*1.7-.85).toFixed(3)+' rad<br>ΔR/a = '+signed(grid[j*D.nv+i]*1e-6,6);
 tip.style.left=Math.max(0,Math.min(b.width-tip.offsetWidth,x*b.width+(x>.5?-tip.offsetWidth-12:12)))+'px';
 tip.style.top=Math.max(0,Math.min(b.height-tip.offsetHeight,y*b.height-35))+'px';
}
render();
</script></html>"""
if __name__ == "__main__":
    html = TEMPLATE.replace(
        "__DATA__", json.dumps(build(), allow_nan=False, separators=(",", ":"))
    )
    (HERE / "feedback.html").write_text(html, encoding="utf-8")
