# Case B 的可用能上界

[固定壁研究](../HANDOFF.md) · [计算代码](bounds.py) · [可变半径搜索](bound_opt.py) · [加密结果](results/optimized_bounds.json)

对 M3D-C1 剪切初态，联合利用五个嵌套磁通束的磁螺度，可将运动学可用能上界从约 **13,444 J** 收紧到 **11,377 J**，约占初始势能的 **0.0667042%**。这里采用 $a=1\,\mathrm m$、$B_*=1\,\mathrm T$、$L_z=4\pi a$。不等式适用于任意从恒等映射连续变形而来的固定圆壁理想映射，允许磁轴弯曲、非轴对称结构和局部轴向折返。该界不要求末态力平衡。数值系数由双精度积分得到，未做区间认证，也未证明可达性。

## 1　随体磁通与磁螺度

以 $x=(r_0/a)^2$ 标记初始物质面，$q=2+20(\sqrt x-0.25)_+^3$，$\Omega=1/(2q)$，$p_0=0.05(1-x)^8$，$b=B_{z0}/B_*$。下文长度、磁场和压强分别用 $a,B_*,B_*^2/\mu_0$ 归一化。记 $V=B_0^2+2p_0$，初始平衡给出

$$
 V'=-b^2\Omega^2,\qquad b^2=\frac{V-2p_0}{1+x\Omega^2},\qquad V(0)=1.1.
$$

以整柱体积平均记 $\langle\cdot\rangle$，取 $E_*=\pi a^2 L_z B_*^2/\mu_0$，则 $w=W/E_*$，$w_0=\int_0^1(V+p_0)\,dx/2$。选 $0<s_1<\cdots<s_N=1$，$E_i$ 为 $x\le s_i$ 的随体像。理想演化将初态截断磁场推前为 $1_{E_i}\mathbf B$。因边界是磁面，该场分布意义下无散。每个截面的轴向磁通除以 $\pi$ 及全柱平均磁螺度分别固定为

$$
 F(s)=\int_0^s b(x)\,dx,\qquad
 H(s)=\int_0^s F(x)b(x)\Omega(x)\,dx,\qquad
 f_i=F(s_i),\quad h_i=H(s_i),\quad F=F(1).
$$

为消除非零净磁通下的规范歧义，磁势在圆柱侧壁沿轴向绕行一周的环量取零。初态可选 $A_\theta=F(\min(x,s))/(2r)$、$A_z=\tfrac12\int_{\min(x,s)}^s b\Omega\,dx$，两项对磁螺度的贡献各为 $H(s)/2$。把磁势作为一形式随体输运，其旋度对应的磁通二形式及磁螺度积分均保持。侧壁上的磁势限制是闭形式，连续滑移不改变轴向回路的同调类，因此所选环量保持。指标函数可由光滑物质标签权重逼近。

## 2　轴向磁能与绝热内能

记物质映射雅可比为 $J>0$，其初始双角平均为 $j(x)$。轴向坐标为 $Z=z_0+\zeta$，$\zeta$ 周期。由冻结条件，

$$
 JB_z=b(1+\partial_{z_0}\zeta+\Omega\partial_{\theta_0}\zeta).
$$

右端双角平均为 $b$，故 $JB_z^2$ 的双角平均至少为 $b^2/j$。逐元绝热给出 $pJ=p_0J^{-2/3}$，凸性又给出其平均至少为 $p_0j^{-2/3}$。记 $D^2=\langle(B_z-F)^2\rangle$，$U=\tfrac32\langle p\rangle$。任取 $0<\lambda<1$，将轴向磁能中的 $\lambda$ 份保留，可得

$$
 U+\tfrac12\langle B_z^2\rangle\ge T_\lambda+\tfrac{\lambda}{2}D^2,
$$

$$
 T_\lambda=\frac{\lambda F^2}{2}
 +\min_{j>0,\,\int_0^1 j\,dx=1}
 \int_0^1\left(\frac{3p_0}{2j^{2/3}}+\frac{(1-\lambda)b^2}{2j}\right)dx .
$$

一维凸问题的解满足 $p_0j^{-5/3}+(1-\lambda)b^2/(2j^2)=\mathrm{const}$。用体积条件确定常数。此处允许 $j$ 在更大的函数类中取值，求得的极小值只用于下界。

## 3　联合约束横向磁能

记截面坐标为 $y$，$\mathcal R$ 为平面上逆时针旋转 $90^\circ$ 的算子，场在圆盘外补零。定义

$$
 K\sigma(y)=\frac1{2\pi}\int\frac{\mathcal R(y-y')}{|y-y'|^2}\sigma(y')\,d^2y',
 \qquad P_i=1_{E_i}K(1_{E_i}B_z).
$$

对 $\mathbf W=1_{E_i}\mathbf B$，可取磁势 $\mathbf A=(2\pi)^{-1}\int \mathbf W(y',z)\times(y-y',0)/|y-y'|^2\,d^2y'$。二维对数势的拉普拉斯恒等式结合 $\nabla\cdot\mathbf W=0$ 给出 $\nabla\times\mathbf A=\mathbf W$。壁外轴向环量与位置无关且在无穷远为零。交换积分中的两点得 $h_i=2\langle\mathbf B_\perp\cdot P_i\rangle$。据此对任意 $a_i\ge0$ 配方，

$$
 \tfrac12\langle|\mathbf B_\perp|^2\rangle
 \ge\sum_i a_i h_i-2\left\|\sum_i a_i P_i\right\|_2^2 .
$$

关键在于同时控制最后一项。两个非同心子束在平面上的算子内积一般不能直接替换成同心圆盘的值。

## 4　截面上沿直线的联合估计

固定 $z$，记 $S_i=(E_i)_z$、$A_i=|S_i|=\pi t_i$、$\sigma=B_z$、$D_z^2=\pi^{-1}\int(\sigma-F)^2d^2y$。沿方向 $e=(\cos\theta,\sin\theta)$、截距 $p$ 的直线，按原序把 $S_i$ 内的各段拼为 $[0,l_i]$。对同一物理点 $y$，其在不同子束中的拼合坐标 $u_i(y)$ 可以不同。令

$$
 T_i\sigma(u)=\int_0^{l_i}\operatorname{sgn}(u-v)\sigma(v)\,dv,
 \qquad C_i\sigma=1_{S_i}(y)T_i\sigma(u_i(y)).
$$

由于 $P_i=(2\pi)^{-1}\int_0^\pi\mathcal Re\, C_i\sigma\,d\theta$，且 $\int_0^\pi ee^T\,d\theta=\pi\mathbf1/2$，对**加权和**应用一次 Cauchy 不等式得

$$
 \frac1\pi\int\left|\sum_i a_i P_i\right|^2d^2y
 \le\left\|\sum_i a_i C_i\sigma\right\|_c^2,
 \qquad
 \|g\|_c^2=\frac1{8\pi^2}\int_0^\pi d\theta\int dp\int d\ell\,|g|^2 .
$$

这里 $\ell$ 为原直线坐标，展开右侧平方时必须在同一点计算各项。以下混合项界都指右侧的内积。写 $\sigma|_{S_i}=f_i/t_i+\delta_i$，则 $\int_{S_i}\delta_i=0$、$d_i^2=\pi^{-1}\int_{S_i}\delta_i^2\le D_z^2$。

### 单束对角项

略去下标 $i$。因 $T1=2u-l$，有 $\|C1\|_c^2=\xi t^2/8$，其中 $\xi=\int l^3\,d\theta\,dp/(3A^2)\le1$。这是因为 $l^3/6=\int_{v<u}(u-v)\,dv\,du$，拼合距离不超过原距离。原距离恰为直线参数和两点坐标变换到平面点对的雅可比，半周方向与有序线坐标覆盖一半点对，故积分至多 $A^2/2$。

$T\delta$ 两端取值相反，反周期延拓后，Poincaré 不等式给出 $\int |T\delta|^2\,du\le4l^2\int\delta^2\,du/\pi^2$。在任意观察点将射线上各段移到紧邻原点只会减小面积极坐标积分，因而 $\int_0^\pi[u^2+(l-u)^2]d\theta\le2A$，进而 $\int_0^\pi l^2d\theta\le4A$。故 $\|C\delta\|_c\le c\sqrt t\,d$，其中 $c=\sqrt2/\pi$。

为控制一次项，沿线交换积分得 $\int (2u-l)T\delta\,du=\int 2u(l-u)\delta(u)\,du$。置 $G(y)=\int_0^\pi 2u(l-u)\,d\theta$，则 $\int_S G=\xi A^2$。加权 Cauchy 不等式给出

$$
 \int_S G^2\le4A\int d\theta\,dp\int_0^l\frac{2u^2(l-u)^2}{u^2+(l-u)^2}\,du
 =(3\pi-8)\xi A^3 .
$$

用 $\delta$ 均值为零减去 $G$ 的均值，得到

$$
 \|C\sigma\|_c^2
 \le\frac18\left[f^2\xi+2f\sqrt{t(1.425\xi-\xi^2)}\,d\right]+c^2td^2
 \le\frac{f^2}8+\frac{1.426 f}8D_z+c^2D_z^2.
$$

对全圆盘，$T1=2y\cdot e$ 恰在角向投影的等号空间中，因此其与余项的交叉项可直接用 $K1=\mathcal R y/2$ 计算。展开平方的一次项为 $F/(2\pi)\int(1-|y|^2)(\sigma-F)\,d^2y$。由于 $|y|^2$ 的方差为 $1/12$，全盘一次系数可改进至 $F/\sqrt{48}$。

### 嵌套子束之间的混合项

对 $i<j$，记在内束中坐标为 $u$ 的点在外束中的拼合坐标为 $v(u)$。直接积分得

$$
 \int_0^{l_i}(2u-l_i)(2v(u)-l_j)\,du
 =2\int_{a<b}[v(b)-v(a)]\,da\,db .
$$

右侧两点的外束拼合距离不超过原距离，故再积分 $d\theta\,dp$ 至多得 $A_i^2$。乘两束常数部分及归一化因子后，其内积上界为 $f_if_jt_i/(8t_j)$。截面磁通又给出

$$
 \left|f_j\frac{t_i}{t_j}-f_i\right|
 =\left|\frac1\pi\int\left(1_{S_j}\frac{t_i}{t_j}-1_{S_i}\right)(\sigma-F)\,d^2y\right|
 \le\sqrt{t_i(1-t_i/t_j)}\,D_z\le\frac{D_z}{2}.
$$

其余各项分别用常量部分范数 $\le f_i/\sqrt8$ 与余项范数 $\le cD_z$ 配对。因此

$$
 \langle C_i\sigma,C_j\sigma\rangle_c
 \le \frac{f_i^2}8+
 \left[\frac{f_i}{16}+\frac{c(f_i+f_j)}{\sqrt8}\right]D_z+c^2D_z^2 .
$$

## 5　消去轴向起伏并计算上界

由于 $a_i\ge0$，以上不等式可以加权相加。对 $z$ 平均，用 $\overline{D_z}\le D$ 和 $\overline{D_z^2}=D^2$，得到 $\|\sum_i a_i P_i\|_2^2\le Q_0+Q_1D+Q_2D^2$，其中 $Q_k=a^T M_k a$。各矩阵元素为

$$
 (M_0)_{ij}=\frac{\min(f_i,f_j)^2}{8},\qquad (M_2)_{ij}=c^2,
$$

$$
 (M_1)_{ij}=\begin{cases}
 \min(f_i,f_j)/16+c(f_i+f_j)/\sqrt8,&i\ne j,\\
 1.426 f_i/8,& i=j<N,\\
 F/\sqrt{48},&i=j=N.
 \end{cases}
$$

只要 $d_*=\lambda/2-2Q_2>0$，对 $D$ 配方可得

$$
 w_{\inf}\ge T_\lambda+\sum_i a_i h_i-2Q_0-\frac{Q_1^2}{d_*}.
$$

任意可行系数均可使用。以下为本次搜索最好的五个结点，表中 $s_i$ 表示初始半径平方。

| $s_i$ | $f_i$ | $h_i$ | $a_i$ |
|---:|---:|---:|---:|
| 0.4104506942 | 0.4209523733 | 0.0180118416 | 0.0380022940 |
| 0.5256772323 | 0.5399929003 | 0.0258550753 | 0.0302678686 |
| 0.6441777779 | 0.6624839738 | 0.0336347358 | 0.0227565526 |
| 0.7674886405 | 0.7900005970 | 0.0412115762 | 0.0169908749 |
| 1.0000000000 | 1.0305442750 | 0.0539974280 | 0.0603876435 |

用未截断系数计算，$\lambda=0.5691588726$，$T_\lambda=0.5392897733$，$(Q_0,Q_1,Q_2)=(0.0013941900,0.0064215556,0.0057470029)$，$d_*=0.2730854305$。于是

$$
 w_0\simeq0.5429060108965,\qquad w_{\inf}\gtrsim0.5425438696394,
 \qquad \mathcal A=E_*(w_0-w_{\inf})\lesssim11377.00313\ \mathrm J .
$$

先运行 `python bounds.py` 检查固定结点，再运行 `python bound_opt.py` 同时调整结点与系数。固定结点的最佳结果约 $11377.5690\,\mathrm J$。可变结点搜索取 3 至 9 束，最优记录来自五束。后续增加结点未得到更优数值，求解器没有全局最优保证。将两段径向 Gauss 阶数由 76 加到 144，同时把平衡方程最大步长从 0.002 降到 0.0005，五束上界变化约 $1.4\times10^{-8}\,\mathrm J$。该差值只反映两次复算的一致性。现有试探映射仅释放约 $220.48\,\mathrm J$，与上界仍有较大间距，不能据此推断真实基态的能量或结构。
