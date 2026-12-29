"""Publication-scale diagnostic figures from saved audit and section data."""
from pathlib import Path
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

here = Path(__file__).resolve().parent
data = json.loads((here / "results.json").read_text())
font = next(
    (
        s
        for s in [
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "Arial Unicode MS",
        ]
        if s in {p.name for p in fm.fontManager.ttflist}
    ),
    "DejaVu Sans",
)
ink = "#122f45"
teal = "#007b72"
blue = "#395f9c"
orange = "#c54d18"
gray = "#708596"
light = "#e4ecee"
violet = "#725398"
plt.rcParams.update(
    {
        "font.family": [font, "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": light,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.titlesize": 13,
        "axes.labelcolor": ink,
        "text.color": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.unicode_minus": False,
        "legend.frameon": False,
    }
)
cuts = {
    name: np.load(here / (name + "_cuts.npz")) for name in ("start", "smooth", "energy")
}


def export(fig, n):
    fig.savefig(here / (n + ".png"), dpi=185, facecolor="white")
    plt.close(fig)


def title(fig, text, sub):
    fig.text(0.058, 0.947, text, size=20, va="top", weight="bold")
    fig.text(0.059, 0.89, sub, size=11.4, color="#445f70", va="top")


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=light, lw=0.9)
    ax.tick_params(pad=5)


def progress():
    fig, axs = plt.subplots(2, 2, figsize=(12.3, 8.5))
    fig.subplots_adjust(
        left=0.077, bottom=0.10, right=0.966, top=0.786, wspace=0.25, hspace=0.48
    )
    title(fig, "势能随每轮重排与弛豫下降", "同一三维起点，两条独立路径。能量以初始圆柱为基准，力和压强梯度以 B*²/(μ₀a) 为单位。")
    a, b, c, d = axs.flatten()
    for x in axs.flat:
        grid(x)
    for name, label, col in [
        ("energy", "14 轮 · 侧重降能", orange),
        ("smooth", "12 轮 · 较缓剖面", teal),
    ]:
        rows = data[name]["history"]
        ns = np.arange(1, len(rows) + 1)
        r = [data["reference"]["release"]] + [i["release"] for i in rows]
        a.plot(np.arange(len(rows) + 1), r, "o-", c=col, ms=4.8, lw=2.15, label=label)
        a.text(
            ns[-1] + 0.28,
            r[-1] - 0.2,
            f"{r[-1]:.2f}",
            size=10.3,
            color=col,
            ha="left",
            va="center",
        )
        c.plot(
            ns, np.array([i["force"] for i in rows]) * 1.0e4, "o-", c=col, lw=2, ms=4.5
        )
        d.plot(
            np.arange(len(ns) + 1),
            [data["sampled_base_gradpeak"]] + [i["gradpeak"] for i in rows],
            "o-",
            c=col,
            lw=2,
            ms=4.5,
        )
    a.set(xlim=(-0.4, 16.4), ylim=(162, 189), xticks=np.arange(0, 15, 2))
    a.set_title("A   每周期累计降能  /  J")
    a.legend(loc="lower right", fontsize=10)
    rr = data["smooth"]["history"]
    v = np.arange(1, 13)
    sa = [i["restack"] for i in rr]
    sb = [i["relax"] for i in rr]
    b.bar(v, sa, width=0.57, color=teal, label="重排")
    b.bar(v, sb, bottom=sa, width=0.57, color=blue, label="弛豫")
    for i, x, y in zip(v, sa, sb):
        b.text(i, x + y + 0.08, f"{x+y:.2f}", ha="center", size=8.4)
    b.legend(loc="upper right", ncol=2, fontsize=10)
    b.set(ylim=(0, 5.15), xticks=v)
    b.set_title("B   十二轮方案每轮新增降能  /  J")
    c.set(xlim=(0.4, 14.6), ylim=(1.275, 1.49), xticks=[1, 3, 5, 7, 9, 11, 13, 14])
    c.set_title("C   弛豫后全柱剩余力 RMS  /  10⁻⁴")
    d.set(xlim=(-0.5, 14.6), ylim=(0, 132), xticks=np.arange(0, 15, 2))
    d.set_title("D   压强梯度峰值")
    for x in [c, d]:
        x.set_xlabel("迭代轮数")
    fig.text(
        0.058,
        0.021,
        "图 C 从第一轮开始。三维起点的剩余力 RMS 为 0.0110，比第一轮的数值大约两个数量级。",
        size=10,
        color=gray,
    )
    export(fig, "steps")


def geometry():
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.7), height_ratios=[1, 1.25])
    fig.subplots_adjust(
        left=0.075, right=0.973, bottom=0.113, top=0.773, wspace=0.218, hspace=0.47
    )
    title(fig, "同一组物质磁面与穿过双叶尖端的压强剖面", "上排为 Z = 0 截面。颜色跟随初始半径 r₀，曲线保留折返。下排对比相同方向上的物理压强。")
    a, b, c, d = axs.flat
    ids = [1, 2, 3, 5]
    cols = [violet, orange, teal, blue]
    for ax, k, txt in [(a, "start", "A   原三维起点"), (b, "smooth", "B   十二轮连续重排后")]:
        D = cuts[k]
        for i, col in list(zip(ids, cols))[::-1]:
            xy = D[f"curve{i}"]
            ax.fill(*xy.T, color=col, alpha=0.075)
            ax.plot(*xy.T, lw=1.45, c=col)
        ax.set_aspect("equal", adjustable="box")
        ax.set(
            xlim=(-0.50, 0.50),
            ylim=(-0.224, 0.224),
            xticks=[-0.4, -0.2, 0, 0.2, 0.4],
            yticks=[-0.2, -0.1, 0, 0.1, 0.2],
        )
        ax.set_title(txt)
        ax.set_axisbelow(True)
        ax.grid(color=light, lw=0.65)
        ax.scatter([0], [0], color=ink, s=10, zorder=9)
        ax.text(
            0.5,
            -0.112,
            "x / a",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
        )
        ax.set_ylabel("y / a")
    fig.legend(
        [Line2D([0], [0], c=x, lw=2) for x in cols],
        [f'r₀ / a = {D["radii"][i]:g}' for i in ids],
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.5, 0.844),
        fontsize=10.2,
    )
    for ax in (c, d):
        grid(ax)
    for k, col, lbl in [
        ("start", gray, "三维起点"),
        ("energy", orange, "14 轮"),
        ("smooth", teal, "12 轮"),
    ]:
        D = cuts[k]
        m = 1
        r, p = D["r1"], D["p1"]
        edge = r[int(D["edge1"])]
        c.plot(r, p, c=col, lw=1.9, label=lbl)
        d.plot(1e3 * (r - edge), p, c=col, lw=2, label=lbl)
    d.axvline(0, c=ink, lw=0.9, ls="--", alpha=0.65)
    c.set_title("C   沿双叶长轴附近的压强")
    c.set(xlim=(0, 0.7), ylim=(0, 0.055), xlabel="物理半径 R / a", ylabel="p  /  (B*²/μ₀)")
    c.legend(fontsize=10, loc="lower left", ncol=3, handlelength=1.45)
    d.set_title("D   在各自的共振核边缘对齐后放大")
    d.set(
        xlim=(-1.65, 1.65),
        ylim=(0.018, 0.048),
        xlabel="距核边缘的径向距离  /  mm",
        ylabel="p  /  (B*²/μ₀)",
    )
    fig.text(
        0.058,
        0.017,
        "剖面取 u = 0.00205 弧度，a = 1 m。虚线为初始半径 0.25a 的物质面。图 D 的横轴零点随构型移动。",
        size=10,
        color=gray,
    )
    export(fig, "profiles")


def column():
    """Same physical cut through all three states, with a core detail below."""
    fig, axs = plt.subplots(2, 3, figsize=(13.6, 8.45), height_ratios=[1, .49])
    fig.subplots_adjust(left=.061, right=.977, top=.793, bottom=.107,
                        wspace=.19, hspace=.24)
    title(fig, "固定外壁内的物质磁面", "上排为 Z = 0 的全柱截面，下排放大同一截面的共振核。三幅图使用相同的初始物质标签和比例。")
    for j, (name, caption) in enumerate([("start", "A   三维起点"), ("smooth", "B   12 轮 · 较缓剖面"), ("energy", "C   14 轮 · 较低势能")]):
        D = cuts[name]
        axs[0, j].set_title(caption, loc="center", pad=10)
        for row in [0, 1]:
            ax = axs[row, j]
            ax.set_aspect("equal", adjustable="box")
            ax.set_axisbelow(True)
            ax.grid(color=light, lw=.65)
            ax.tick_params(labelsize=9.5, pad=3)
            if j==0:
                ax.set_ylabel("y / a", fontsize=10)
            if row:
                ax.set(xlim=(-.50,.50), ylim=(-.235,.235),
                       xticks=[-.4,-.2,0,.2,.4], yticks=[-.2,0,.2])
                ax.set_xlabel("x / a", fontsize=10)
            else:
                ax.set(xlim=(-1.045,1.045), ylim=(-1.045,1.045),
                       xticks=[-1,-.5,0,.5,1], yticks=[-1,-.5,0,.5,1])
            for i in [12, 11, 10, 9, 8, 7, 6, 5, 1, 2, 3]:
                if row and i>7:
                    continue
                col = {12: ink, 5: blue, 3: teal, 2: orange, 1: violet}.get(i, '#849faf')
                lw = {12: 1.5, 5: 1.13, 3: 1.22, 2: .88, 1: .9}.get(i, .83)
                xy = D[f"curve{i}"]
                ax.fill(*xy.T, color=col, alpha=.024 if i>5 else .055)
                ax.plot(*xy.T, lw=lw, color=col)
            ax.scatter([0],[0], s=9, c=ink, zorder=8)
    fig.legend(
        [Line2D([0],[0],color=c,lw=2) for c in [violet,orange,teal,blue,'#849faf',ink]],
        ["0.095", "0.145", "0.19", "0.25  共振核边缘", "0.32、0.43、0.52、0.65、0.8、0.95", "1.00  最外层磁面"],
        loc="center", bbox_to_anchor=(.54,.037), ncol=6, fontsize=10.3, columnspacing=1.7,
    )
    fig.text(.059, .037, "r₀ / a", color=ink, va="center", weight="bold")
    export(fig, "column")


if __name__ == "__main__":
    progress()
    geometry()
    column()
