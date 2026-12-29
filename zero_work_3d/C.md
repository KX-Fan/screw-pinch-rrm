# 连续嵌套磁面的三维变分

[三维起点和后续重排的交互图](continuous_rrm/surfaces.html)

这里采用与 B 完全相同的 M3D-C1 初始剖面。用 C 标记另一组试探函数，便于区分核内折返和连续的径向单值曲面。以下每个能量都以原始平衡为零点，按一个轴向周期换算。

## 1　磁冻结映射

令 $x=r_0^2$，$(R,\Theta,Z)$ 为末态柱坐标，$u=m(\Theta-\ell Z)$，$v=m(\theta_0-\ell z_0)$，$\ell=1/4$，$h=\Omega(x)-\ell$，$b=B_{z0}$，$g=5/3$。取

$$
 X=R^2=x+\sum_{k=0}^L f_k(x)\cos(ku),\qquad
 S=X_x,\quad U=X_u,\quad j=\langle S\rangle_u .
$$

用端点截断的五次样条表示 $f_k$。正的 $S$ 保证各相位射线上的径向次序。以 $v_u=M>0$ 确定相位，令 $Z=z_0+\tau(x,u)$，$\Theta=\theta_0+(u-v)/m+\ell\tau$。取 $T=M+mh\tau_u$，$\langle T\rangle=\langle M\rangle=1$。由面积元与理想推前公式得到

$$
 J=S/M,\quad \rho=M/S,\quad p=p_0\rho^g,\quad
 (B_R,B_\Theta,B_Z)=b\left(
 \frac{mhU}{2RS}, R\left[\frac h S+\ell\frac T S\right],\frac T S\right).
$$

由 $X(1,u)=1$ 和正的相位映射，所有位移满足穿壁速度为零。磁场切于物质面。两个主要磁通的壳层积分正比于 $\langle S B_Z\rangle=b$ 和 $\langle S B_\Theta/R\rangle=b\Omega$。在 $h=0$ 的共振核，$T=M$，压强可以随闭线而变。

## 2　固定几何时消去角向压缩

定义 $D=1+\ell^2X$，$\delta=10^{-6}$ 用于高阶双叶试探，$\beta=\delta^2/(\delta^2+h^2)$。先设

$$
 C_0=\frac{1+\ell h\langle X/D\rangle}{\langle S/D\rangle},
 \quad z_* = \frac{C_0-\ell h X/S}{D},\quad
 \tau_u=\frac{h(S z_* - S/j)}{m(h^2+\delta^2)}.
$$

此式在共振处连续。$\langle S z_*\rangle=1$ 保证轴向位移周期性。令 $e=\beta(1/j-z_*)$，$\rho=1/j+\eta$，$T/S=z_*+e+\eta$。此时 $\langle S\eta\rangle=0$ 足以同时保住两种角向归一化。记 $\bar p=p_0j^{-g}$，在固定 $X,\tau$ 下只对 $\eta$ 变分。扣除只依赖 $x$ 的常数，能量一阶条件为

$$
 b^2D(e+\eta)+\frac{g\bar p j}{g-1}
 \left[(1+j\eta)^{g-1}-1\right]=\lambda(x).
$$

对 $\eta$ 的导数为 $b^2D+g\bar p j^2(1+j\eta)^{g-2}>0$。在正密度域存在内点解时，它是该子问题的唯一极小值。每次 Newton 更新用加权平均消去乘子。其余几何自由度仍要独立变分。对一维 $x,u$ 网格用复步微分计算物理梯度，包括固定 $R$ 时的 $\partial_u-X_u\partial_x/S$ 修正。

## 3　谱加密、路径与力

| 试探 | 降能 / J | 全柱相对剩余力 | 说明 |
|---|---:|---:|---|
| 低阶 (2,1) | 16.1925 | 3.70% | 四个角谐波 |
| 低阶 (4,2) | 15.4905 | 3.60% | 四个角谐波 |
| 低阶 (6,3) | 14.6461 | 3.52% | 四个角谐波 |
| 60 阶原压缩 | 163.300524 | 5.410% | 复现旧双叶构型 |
| 60 阶新压缩 | 163.300577 | 3.504% | 同一几何，峰值约 3.85 |
| **72 阶新压缩** | **163.894741** | **3.800%** | 接合处额外加密，峰值约 7.11 |
| 84 阶新压缩 | 163.861800 | 3.571% | 新试探未继续改善降能 |
| 60 阶新压缩加独立弯轴 | 142.031975 | 4.531% | 轴位移幅度 $0.0015a$ |

对 72 和 84 阶，先用原几何能量近似生成搜索方向，再用新闭合重算和比较。对样条分段转到 Bernstein 基底，用凸包与角向二阶导数余项检查 $S$。若界太低便缩小非零角谐波，随后复核。72 阶的双精度下界约为 $0.000709$，与体积雅可比有别。三级求积给该构型一致的降能，继续提高谐波阶数却未得到稳定的最小值。表中未取统一的优化精度，也不能用这几项能量比较线性增长率。

72 阶的磁能分量变化依次为 $\Delta W_R=4.4084$、$\Delta W_\Theta=-167.6870$、$\Delta W_Z=213.7395$ J。全磁能增加 50.4610 J，内能减少 214.3557 J。采样 $J\in[0.99600,1.01170]$，质量、熵标签、磁通和无散检查的最大误差分别约 $4.5\times10^{-16}$、$7\times10^{-18}$、$2.9\times10^{-15}$、$4.4\times10^{-14}$。沿场压强导数 RMS 为 $2.1\times10^{-11}$，完整剩余力 RMS 为 0.0110。力的单位为 $B_*^2/(\mu_0 a)$。

把 72 阶的 $f_k$ 全部乘 $t\in[0,1]$，每次重新求 $M,T$。$S_t=1-t+tS>0$。两级路径求积分别取 17、33 个时刻，采样的 $M,T$ 为正，势能随采样时刻下降。细网第一步已降 0.13915 J。尚未对两个离散时刻之间的能量作区间估计。

[质量角和能量](c_chart.py) · [谱加密](c_refine.py) · [压缩对比](results/C/thermal.json) · [72 阶系数](results/C/extended_72.json) · [84 阶系数](results/C/extended_84.json) · [连续路径](results/C/path.json)

## 4　独立相位与负方向

在 60 阶双叶解上后复合一个精确保壁的横移

$$
 \mathbf x_\perp\mapsto\mathbf x_\perp+
 0.0015(1-R^2)^8(\cos(Z/2),\sin(Z/2)),\qquad Z\mapsto Z .
$$

它是独立的 $(1,1)$ 相位，打破原来的连续螺旋对称性。对任一截面，沿位移方向的导数大于 $1-16\times0.0015$，映射单射且外圆不动。按 Cauchy 公式再次推前磁场，能量增加 21.2686 J。这个符号只针对上述形变及幅度。

进一步对 72 阶的场定义后复合 $\mathbf x\mapsto\mathbf x+t\xi$，$G=\nabla\xi$，$d=\mathrm{tr}G$，$\Pi=p+B^2/2$。展开雅可比得到

$$
 w''(0)=\int\left[|G\mathbf B-d\mathbf B|^2+gp d^2
 -\Pi\left(d^2-\mathrm{tr}(G^2)\right)\right]d\lambda .
$$

按 $m=1,\ldots,10$，$-1\le n\le\lfloor m/2\rfloor+2$，$m\ne2n$ 逐一测试 60 个独立相位。令 $v=m\Theta-nZ/2$，三分量为 $((a+b)\cos v,(b-a)\sin v,c\sin v)$。$a,b,c$ 用 $R^{m-1},R^{m+1},R^m$ 分别乘 $(1-R^2)^3$ 与 $K$ 项 Legendre 多项式展开。独立相位可先平均，再组装带质量矩阵的广义特征值问题。取 $K=5,7,9,10$，单相位块最小值从 $3.11\times10^{-7}$ 降至 $3.78\times10^{-10}$。数值接近零，且没有联合旁带或全谱的正下界。非平衡点的 Hessian 也不能解释为静态线性谱。

**可直接排除 72 阶态是极小点。** 在 $r<c=0.003$ 仍为初态。令 $v=2\theta-z/2$，$u=(r/c)[1-(r/c)^2]^3$，取 $\xi_r=u\cos v$、$\xi_\theta=-(ru)'\sin v/2$、$\xi_z=0$，其余区域为零。无散流与核内螺旋生成元对易。[逐项推导](../constant_pitch/m3_audit.py)给出

$$
 w''(0)=-\int_0^c r^2\frac{d(b^2/16)}{dr}u^2\,dr
 =-1.3560\times10^{-14}<0 .
$$

符号来自正半径上 $b'>0$，不依赖浮点数是否能分辨两次全柱能量的差。这个相位属于共振族，恰好在上面的独立相位扫描之外。

[弯轴计算](c_bend.py) · [弯轴求积](results/C/bent.json) · [二阶变分](c_spectrum.py) · [分块谱](results/C/spectrum.json) · [负方向积分](results/stability.json)
