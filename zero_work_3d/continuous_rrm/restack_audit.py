"""Reconstruct the smooth branch. Only outputs supplementary tables and a figure."""
import csv
import json
from pathlib import Path
import numpy as np
from run import build, stage, force, op, smooth, here
from refine import SMALL_STEPS
from sections import contours

# The early trial at the end of round 6 used a 0.005 J preliminary filter.
pairs = [(1,2),(1,3),(1,4),(1,5),(1,6),(2,3),(2,4),(2,5),(3,4),(2,1),(3,1)]
trial = [(d,k,l,b) for d in range(3) for k,l in pairs for b in (1.05,1.6)]


def evaluate(c, S, M, seq, prev, bank, threshold, step):
    rows = []
    for i, (d, k, l, beta) in enumerate(bank, 1):
        a = op(d,-.025,k,.025*beta,l)
        c.restack(seq+[a])
        mid = c.energy(S,M)[0]
        row = dict(step=step,id=i,d=d,k=k,l=l,beta=beta,
                   in_early_grid=int((d,k,l,beta) in trial),
                   restack_gain_J=mid-prev['release'],relax_gain_J=None,
                   net_gain_J=None,force_RMS=None,gradpeak=None,status='below_threshold')
        if mid >= prev['release']+threshold:
            new = force(c,*stage(c,seq+[a]))
            row.update(relax_gain_J=new['release']-mid,
                       net_gain_J=new['release']-prev['release'],
                       force_RMS=new['force'],gradpeak=new['gradpeak'])
            why = []
            if new['release'] <= mid:
                why.append('relax')
            if new['force'] > prev['force']:
                why.append('force')
            if new['gradpeak'] > prev['gradpeak']:
                why.append('gradient')
            row['status'] = '+'.join(why) or 'pass'
        rows.append(row)
    return rows


def table(name,rows):
    with open(here/name,'w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def search():
    c,S,M = build(smooth[:6],(11,416,1))
    seq = [a for a,ds in smooth[:6]]
    t = force(c,S,M)
    early = evaluate(c,S,M,seq,t,trial,.005,7)
    assert sum(r['net_gain_J'] is not None for r in early)==36
    for r in early:
        r['status']='logged' if r['net_gain_J'] is not None else 'below_threshold'
    table('early_66.csv',early)
    c,S,M = build(smooth[:6],(10,368,1))
    t = force(c,S,M)
    log = json.loads((here/'refine.json').read_text())
    allrows=[]
    for step in range(7,14):
        batch=evaluate(c,S,M,seq,t,SMALL_STEPS,.001,step)
        allrows+=batch
        valid=[r for r in batch if r['status']=='pass']
        assert len(valid)==(len(log[step-7]['tested']) if step<=12 else 0)
        if not valid:
            break
        win=max(valid,key=lambda r:r['net_gain_J'])
        win['status']='chosen'
        d,k,l,b=SMALL_STEPS[win['id']-1]
        best=op(d,-.025,k,.025*b,l)
        assert best==smooth[step-1][0]
        seq.append(best)
        S,M=stage(c,seq)
        t=force(c,S,M)
        assert abs(t['release']-log[step-7]['choice']['release'])<1.e-7
        print(step,len(valid),win['id'],win['net_gain_J'],flush=True)
    assert len(allrows)==77
    table('selection_77.csv',allrows)


def geometry():
    hist=json.loads((here/'results.json').read_text())['smooth']['history']
    grid=(14,512,1)
    pieces=[]
    alternatives=[]
    for n in range(7):
        plan=smooth[:n]
        c,S,M=build(plan,grid)
        state=force(c,S,M)
        if n:
            assert abs(hist[n-1]['release']-state['release'])<1.e-7
        pieces.append(contours(c,S,[.095,.145,.19,.25]))
        if n in (4,6):
            c.restack([a for a,ds in plan]+[plan[-1][0]])
            mid=c.energy(S,M)[0]
            c1,S1,M1=build(plan+[plan[-1]],grid)
            end=force(c1,S1,M1)
            alternatives.append(dict(step=n+1,restack_gain_J=mid-state['release'],
                relax_gain_J=end['release']-mid,net_gain_J=end['release']-state['release'],
                force_before=state['force'],force_after=end['force'],
                gradpeak_before=state['gradpeak'],gradpeak_after=end['gradpeak']))
    table('repeat_step.csv',alternatives)
    from figures import plt,ink,teal,blue,orange,violet,gray,light,Line2D,export
    fig,axes=plt.subplots(4,2,figsize=(12.8,10.4))
    fig.subplots_adjust(left=.065,right=.966,bottom=.080,top=.852,wspace=.17,hspace=.48)
    fig.text(.058,.965,'前六轮重排与弛豫如何改变物质磁面',size=19,weight='bold',va='top')
    fig.text(.058,.919,'较缓剖面路径   /   Z = 0 右半截面   /   灰色虚线为上一轮的 0.19a 物质面，彩色实线为本轮弛豫后的磁面。',size=11,color=gray)
    colors=[violet,orange,teal,blue]
    for i,ax in enumerate(axes.flat[:6],1):
        a=hist[i-1]
        ax.set_aspect('equal')
        ax.set(xlim=(0,.485),ylim=(-.17,.17),xticks=[0,.1,.2,.3,.4],yticks=[-.15,0,.15])
        ax.set_axisbelow(True)
        ax.grid(color=light,lw=.7)
        ax.tick_params(labelsize=9)
        for j in [3,0,1,2]:
            curve=pieces[i][j]
            ax.fill(*curve.T,alpha=.052,color=colors[j])
            ax.plot(*curve.T,color=colors[j],lw=1.35)
        ax.plot(*pieces[i-1][2].T,'--',color='#65727d',lw=1.0)
        ax.set_title(f'第 {i} 轮    d = {a["action"][0]}',loc='left',fontsize=12,pad=5)
        ax.text(1.075,.74,'重排降能',transform=ax.transAxes,color=gray,size=10)
        ax.text(1.075,.56,f'{a["restack"]:.3f} J',transform=ax.transAxes,color=teal,size=13)
        ax.text(1.075,.31,'弛豫降能',transform=ax.transAxes,color=gray,size=10)
        ax.text(1.075,.13,f'{a["relax"]:.3f} J',transform=ax.transAxes,color=blue,size=13)
        if i%2: ax.set_ylabel('y / a',size=10)
        if i>=5: ax.text(.97,-.105,'x / a',transform=ax.transAxes,ha='right',va='top',size=9)
    fig.legend([Line2D([0],[0],lw=2,c=c) for c in colors],['r₀ / a = 0.095','0.145','0.19','0.25  共振核边缘'],ncol=4,loc='center',bbox_to_anchor=(.51,.887),fontsize=10.5)
    ax=axes[-1,0]
    z=np.linspace(0,1,400)
    for d,col in [(0,teal),(2,orange)]:
        e=(4*z*(1-z))**3*(2*z-1)**d
        ax.plot(z,e/e.max(),lw=2.3,color=col,label=('第 1—4 轮' if d==0 else '第 5—6 轮'))
    ax.legend(fontsize=9,loc='upper right',bbox_to_anchor=(1.02,1.09))
    ax.set_title('径向权重各自按峰值归一',fontsize=11,pad=5)
    ax.set_xlabel('归一化磁通坐标 z',fontsize=10)
    ax.set(xlim=(0,1),ylim=(-.02,1.08))
    ax.grid(color=light,lw=.7)
    ax=axes[-1,1]
    x=np.arange(7)
    ax.plot(x,[0]+[a['release']-163.8947408484 for a in hist[:6]],'o-',lw=2.2,c=teal,ms=5)
    ax.set_title('相对三维起点的累计降能  /  J',fontsize=11,pad=5)
    ax.set(xticks=x,ylim=(-.5,16.5))
    ax.set_xlabel('轮次',fontsize=10)
    ax.grid(color=light,lw=.7)
    ax.text(5.85,14.55,'14.569',ha='right',va='bottom',color=teal,fontsize=10)
    export(fig,'restack_six')


if __name__=='__main__':
    geometry()
    search()
