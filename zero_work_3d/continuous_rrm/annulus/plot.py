"""Single scientific question: can an off-axis ideal map lower energy with shear?
Geometry is shown at z=0 with the actual displacement. Both curves are full
deterministic quadratures in the same one-parameter family, not error estimates.
Output is a 178 x 98 mm quantitative comparison, PDF/PNG and plot data.
"""
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from annulus import HERE, LO, HI, Cylinder, forward

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Hiragino Sans GB', 'Noto Sans CJK SC', 'STHeiti', 'Arial', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 8.5, 'axes.linewidth': .7,
    'axes.spines.right': False, 'axes.spines.top': False, 'legend.frameon': False,
    'axes.unicode_minus': False, 'text.color': '#17263A', 'axes.labelcolor': '#17263A',
    'axes.edgecolor': '#445064', 'xtick.color': '#445064', 'ytick.color': '#445064',
})
BLUE, RED, GREY = '#07679A', '#B4481C', '#8792A2'
eq, uniform = Cylinder(.45), Cylinder(0.)
raw = np.genfromtxt(HERE/'energy.csv', names=True, delimiter=',')
best = raw[-1]
norm, inv, _ = eq.coordinate(best['alpha'])
fig, (a, b) = plt.subplots(1, 2, figsize=(178/25.4, 98/25.4))
fig.subplots_adjust(left=.078, right=.972, bottom=.185, top=.847, wspace=.45)
angle = np.linspace(0, 2*np.pi, 1025)
lines = []
for radius in [.15, .30, np.sqrt(LO), .488, .535, .581, np.sqrt(.4), .682,
               .726, np.sqrt(HI), .89, 1.]:
    if np.sqrt(LO) < radius < np.sqrt(HI):
        w, v = forward(norm(radius**2), 2*angle)
        r, t = np.sqrt(inv(w)), v/2
        col, lw = (RED, 1.55) if np.isclose(radius**2, .4) else (BLUE, .85)
    else:
        r, t = np.full_like(angle, radius), angle
        col, lw = ('#25384A', 1.1) if radius == 1 else (GREY, .73)
    xx, yy = r*np.cos(t), r*np.sin(t)
    a.plot(xx, yy, lw=lw, color=col)
    lines.append(np.column_stack((np.full_like(t, radius), angle, xx, yy)))
np.savetxt(HERE/'section.csv', np.vstack(lines), delimiter=',', fmt='%.10g',
           header='r0_over_a,theta0,X_over_a,Y_over_a', comments='')
a.plot(np.sqrt(.4)*np.cos(angle), np.sqrt(.4)*np.sin(angle), color=RED,
       lw=.7, ls=(0, (3, 3)))
a.set(xlim=(-1.063,1.063), ylim=(-1.063,1.063), xlabel='X / a', ylabel='Y / a',
      xticks=[-1,-.5,0,.5,1], yticks=[-1,-.5,0,.5,1])
a.set_aspect('equal')
alpha = np.linspace(0., 4., 121)
b.axhline(0, color=GREY, lw=.75, ls=(0,(4,3)))
data = [alpha]
for cyl, color, label in [(uniform, BLUE, '恒定 q'), (eq, RED, '单调 q')]:
    y = np.array([cyl.trial(i, n=64)['dW_J'] for i in alpha])
    b.plot(alpha, y, lw=1.4, color=color, label=label)
    data.append(y)
    b.scatter([1], [y[30]], s=20, color=color, edgecolor='white', lw=.55, zorder=5)
np.savetxt(HERE/'scan.csv', np.array(data).T, delimiter=',',
           header='alpha,constant_dW_J,sheared_dW_J', comments='')
b.scatter([best['alpha']], [best['dW_J']], marker='D', s=24, color=RED,
          edgecolor='white', lw=.55, zorder=6)
b.set(xlim=(-.055,4.055), ylim=(-11, 18), xticks=[0,1,2,3,4],
      yticks=[-10,-5,0,5,10,15], xlabel='径向权重指数 α', ylabel='势能变化 ΔW  (J)')
b.legend(loc='upper center', ncol=2, columnspacing=1.1, handlelength=1.8,
         handletextpad=.5, borderaxespad=.25)
for ax, name, title in [(a, 'a','有剪切时的物质磁面  (z = 0)'), (b,'b','同一环带内的降能试验')]:
    ax.annotate(name, (0,1), xycoords='axes fraction', xytext=(-15,10),
                textcoords='offset points', fontsize=11, weight='bold', family='Arial')
    ax.set_title(title, pad=10, fontsize=9.5)
    ax.tick_params(length=3, width=.7)
fig.canvas.draw()
fig.savefig(HERE/'annulus.pdf')
fig.savefig(HERE/'annulus.png', dpi=360)
fig.savefig(HERE/'annulus.svg')
fig.savefig(HERE/'annulus.tiff', dpi=600, pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
