# M3D-C1 初态的可压缩理想谱与高模数极限

**$(4,2)$ 比 $(2,1)$ 的振幅增长率高约 $21.86\%$。** 对同一平衡，$(6,3)$ 的增长率又比 $(4,2)$ 高约 $7.81\%$。这已经能判定，在这里采用的均匀密度、无流、无耗散理想模型中，$(4,2)$ 并非全谱最快模。继续增加模数时还要区分两条路径，一条保持 $m=2n$，另一条让共振面落在 $q=2$ 平台外的弱剪切区。

下文给出高阶径向有限元复核及其短波极限。平衡沿用 [初态校核](m3_audit.py) 中的连续解，计算不含 M3D-C1 时间序列。振幅采用 $\exp(\gamma t)$，对应的二次能量按 $\exp(2\gamma t)$ 增长。以下数值描述线性阶段，不能用来排列各模在有限振幅下能释放的势能。

## 1. 由完整位移能量原理求增长率

以柱半径 $a$、轴上轴向场 $B_*$、均匀密度 $\rho_*$ 为基准，压强单位取 $B_*^2/\mu_0$，时间单位取 $\tau_A=a\sqrt{\mu_0\rho_*}/B_*$。下文 $r,z$ 都已除以 $a$。采用 $L_z/a=4\pi$、固定理想导体壁和轴向周期边界。记

$$
\begin{aligned}
\omega&=B_\theta/r,\qquad b=B_z=2q\omega,\qquad B^2=b^2+r^2\omega^2,\\
q(r)&=2+20\max(r-0.25,0)^3,\qquad p(r)=0.05(1-r^2)^8,\\
p'&=-2r\omega^2-r^2\omega\omega'-bb',\qquad b(0)=1.
\end{aligned}
$$

这里 $\omega$ 表示磁场比值。对给定的 $m,n$，令

$$
\boldsymbol{\xi}=(u,iV,iW)\exp[i(m\theta+kz)+\gamma t],\qquad
k=-n/2,\qquad \lambda=(\gamma\tau_A)^2,
$$

其中指数中的时间取物理量，径向振幅 $u,V,W$ 取实数。定义

$$
\begin{aligned}
K&=\sqrt{(m/r)^2+k^2},\qquad \alpha=\frac{m}{rK},\qquad \beta=\frac{k}{K},\\
F&=m\omega+kb=\omega(m-nq),\qquad H=u'+u/r,\qquad
D=H-mV/r-kW.
\end{aligned}
$$

$D$ 是位移散度的振幅。冻结磁通给出 $\delta\mathbf B=\nabla\times(\boldsymbol{\xi}\times\mathbf B)$。省略共同的指数因子后，

$$
\delta\mathbf B=(iFu,-FV-r\omega D-r\omega'u,-FW-bD-b'u),
\qquad \mathbf j=(0,-b',2\omega+r\omega').
$$

对角向、轴向做平均，略去势能和惯性共有的正常数。将 $|\delta\mathbf B|^2-\operatorname{Re}[\boldsymbol{\xi}^*\cdot(\mathbf j\times\delta\mathbf B)]+\Gamma pD^2+p'uD$ 用平衡方程配方，得到

$$
\begin{aligned}
Q &= \int_0^1 \mathcal E\,r\,dr,\qquad
M = \int_0^1(u^2+V^2+W^2)\,r\,dr,\\
\mathcal E &= [F^2-4\omega^2-r(\omega^2)']u^2
 +(FV+r\omega D-2\omega u)^2+(FW+bD)^2+\Gamma pD^2.
\end{aligned}
$$

取 $\Gamma=5/3$。当存在不稳定模时，最大增长率的平方为 $\sup(-Q/M)$。由此可用 $Q+\lambda M$ 的正定性定位最大正根。若仅令 $Q$ 最小化，就会漏掉影响模数排序的切向惯性。

### 点态消去两项切向位移

用 $V_t=\alpha V+\beta W=(H-D)/K$ 和 $V_n=-\beta V+\alpha W$ 旋转切向分量，记

$$
A=\alpha b-\beta r\omega,\quad C=2\omega\beta,\quad
P=\lambda/K^2,\quad T=\frac{\lambda}{\lambda+F^2}.
$$

$Q+\lambda M$ 中依赖 $V_n,D$ 的各项为

$$
(FV_n+AD+Cu)^2+\lambda V_n^2+P(H-D)^2+\Gamma pD^2.
$$

对 $\lambda>0$，这部分严格凸。两个最优变量为

$$
V_n=-\frac{F(AD+Cu)}{F^2+\lambda},\qquad
D=\frac{PH-TACu}{\Gamma p+P+TA^2}.
$$

于是只需求径向函数 $u$，对应的密度为

$$
\begin{aligned}
\mathcal L_\lambda={}&[F^2-4\omega^2-r(\omega^2)'+\lambda]u^2
 +\left(\frac{FH}{K}-2\omega\alpha u\right)^2\\
&+PH^2+TC^2u^2-
 \frac{(PH-TACu)^2}{\Gamma p+P+TA^2}.
\end{aligned}
$$

这一形式在 $F=0$ 和 $\lambda>0$ 时保持正则。全程强制不可压缩 $D=0$ 时，删去最后一项。两种闭合的差异可以直接比较。

### 径向求解与数值自检

对表中的 $m\ge 2$，取轴上正则条件 $u(0)=0$ 和壁面条件 $u(1)=0$。在均匀网格上对 $u$ 使用连续分片多项式，对 $\int \mathcal L_\lambda r\,dr$ 组装带状矩阵。随 $\lambda$ 增加，每个非零 $u$ 的极小值都严格增加，因此可用带状 Cholesky 分解配合二分法找出最后一个负方向消失的位置。然后由最小特征向量恢复 $V,W$ 并回代未经配方的磁场与压力功。对 [低模数复核表](results/m3/linear_cross.json) 中保存的九个本征函数，归一到节点上 $\max |u|=1$ 后，两种能量密度在求积点的最大绝对差小于 $2\times10^{-16}$。

| $(m,n)$ | 可压缩 $\gamma\tau_A$ | 不可压缩 $\gamma\tau_A$ | 可压缩模在 $r\le 0.25$ 的惯性占比 |
|---|---:|---:|---:|
| $(2,1)$ | 0.04252993 | 0.03646050 | 53.43% |
| $(4,2)$ | 0.05182557 | 0.04420594 | 46.63% |
| $(6,3)$ | 0.05587180 | 0.04754566 | 39.01% |
| $(8,4)$ | 0.05811105 | 0.04939262 | 32.75% |
| $(12,6)$ | 0.06047850 | 0.05135944 | 23.85% |
| $(24,12)$ | 0.06287402 | 0.05342025 | 11.32% |

把 128 个三次单元加密至 256 个五次单元，表内可压缩增长率的最大变化小于 $7\times 10^{-11}$。惯性占比按 $M$ 的积分计算。即使对 $(4,2)$，超过一半的惯性也在平台外。把平台外位移强行设为零会改变本征值问题。

## 2. 有限模数扫描中的两个峰值

对 $m=2n$ 逐个扫描 $47\le n\le83$，该窗口内的峰值位于 $(124,62)$，$\gamma\tau_A=0.064277304$。一旦允许 $m-2n>0$，就能在平台外建立独立共振面

$$
r_s=0.25+\left(\frac{m-2n}{20n}\right)^{1/3},\qquad q(r_s)=m/n.
$$

下表使用整柱模型，保留轴与外壁边界，列出不同径向单元数下的结果。每单元用五次多项式和 12 个高斯点。更多分辨率和完整窗口见 [整柱扫描](results/m3/linear_cross_scan.json)。

| $(m,n)$ | $m-2n$ | 1024 单元 | 2048 单元 | 4096 单元 |
|---|---:|---:|---:|---:|
| $(124,62)$ | 0 | 0.064277304 | 0.064277304 | 0.064277304 |
| $(701,350)$ | 1 | 0.064391199 | 0.064391199 | 0.064391199 |
| $(1873,936)$ | 1 | 0.065051886 | 0.065051887 | 0.065051887 |
| $(2261,1130)$ | 1 | 0.065063651 | 0.065063653 | 0.065063653 |
| $(2401,1200)$ | 1 | 0.065062561 | 0.065062565 | 0.065062565 |
| $(4518,2258)$ | 2 | 0.065063411 | 0.065063981 | 0.065063985 |
| $(6779,3388)$ | 3 | 0.065039812 | 0.065063888 | 0.065064046 |

这个抽样给出两个直接检验。第一，$(701,350)$ 已经超过 $m=2n$ 窗口内的峰值。第二，固定 $m-2n=1$ 时，从 $n=1130$ 增加到 $n=1200$，增长率略有下降。因此需要同时跟踪模数和共振面的位置。

## 3. 为什么高模数聚集在平台外

考虑 $n\to\infty$ 且 $m/n\to q(r_s)>2$，其中 $r_s$ 位于柱内并满足 $q'(r_s)\ne0$。对每个有限的整数对，以其实际共振半径 $r_{s,n}$ 为中心，令

$$
x=K(r_{s,n})(r-r_{s,n}),\qquad u(r)=U(x),\qquad
F\longrightarrow-\sigma x,\qquad
\sigma=\frac{\omega q'}{\sqrt{(q/r)^2+1/4}}.
$$

下文未写自变量的平衡系数均取在 $r_s$。共振处 $\alpha=b/B$，$\beta=-r\omega/B$，$A^2=B^2$，$C^2=4r^2\omega^4/B^2$。固定正的 $\lambda$ 时，$PH^2\to\lambda U_x^2$，$PH\to0$。将 $(FU_x-2\omega\alpha U)^2$ 的交叉项分部积分得到 $-2\sigma\omega\alpha U^2$。利用径向平衡可验证

$$
-4\omega^2-r(\omega^2)'+4\omega^2\alpha^2-2\sigma\omega\alpha
=\frac{2r\omega^2 p'}{B^2}.
$$

去掉共同的正因子 $r_{s,n}/K(r_{s,n})$ 后，局地极限为

$$
\int_{-\infty}^{\infty}\left[
(\lambda+\sigma^2 x^2)(U_x^2+U^2)
+\left(
\frac{2r\omega^2p'}{B^2}
+\frac{C^2\Gamma p\lambda}{\Gamma p(\lambda+\sigma^2 x^2)+\lambda B^2}
\right)U^2
\right]dx.
$$

在 $\lambda\to0^+$ 的边际极限，对固定光滑试函数，压缩修正的积分趋零。由 $\int x^2U_x^2 dx\ge\tfrac14\int U^2 dx$，并以趋近该最优常数的试函数向 $x=0$ 压缩，可得局地稳定条件

$$
\frac{\sigma^2}{4}+\frac{2r\omega^2p'}{B^2}\ge0
\quad\Longleftrightarrow\quad
p'+\frac{rb^2}{8}\left(\frac{q'}{q}\right)^2\ge0.
$$

这给出了 Suydam 判据的直接检验。有限增长率需要保留 $\lambda$ 和压缩修正。平台内 $q'=0$ 时，独立共振面和这里的剪切层尺度均不再适用，$m=2n$ 分支用上一节的整柱方程计算。

### 局地包络的数值峰值

局地系数关于 $x$ 为偶函数，最低径向本征函数可取无节点的偶函数。在 $[0,X]$ 上取 $U_x(0)=0$ 和 $U(X)=0$，用与整柱问题相同的正定性检验求每个 $r_s$ 的增长率。对 $0.25001<r_s<0.450154$ 做有界一维极值搜索，并在 $0.2502\le r_s\le0.4102$ 取 161 点检查曲线。详细数据见 [局地谱与收敛性](results/m3/linear_cross_local.json)。

| 截断位置 $X$ | 单元数 | 次数 | 峰值半径 $r_s$ | 峰值 $\gamma\tau_A$ |
|---:|---:|---:|---:|---:|
| 20 | 50 | 3 | 0.28537691 | 0.0650640902 |
| 32 | 80 | 4 | 0.28537622 | 0.0650640954 |
| 40 | 128 | 5 | 0.28537622 | 0.0650640954 |
| 60 | 320 | 5 | 0.28537622 | 0.0650640954 |

数值峰值对应 $q_s\simeq2.00088545$。由共振关系，

$$
\frac{n}{m-2n}=\frac{1}{q_s-2}\simeq1129.37.
$$

这说明了为何表中的 $(2261,1130)$、$(4518,2258)$ 和 $(6779,3388)$ 接近同一局地增长率。形式上可以取 $m-2n=j$、$n$ 为 $j/(q_s-2)$ 的最近整数，让 $j$ 逐渐增大。局部化的试函数可给出逼近该增长率的下界。这一构造没有排除其他整数对超过局地峰值，也没有证明全谱上确界由某个有限模实现。

**与模拟对照时需要保留实际的模数范围。** 例如 $(2261,1130)$ 的径向坐标尺度 $1/K_s$ 约为 $1.26\times10^{-4}a$，有限网格和耗散都会影响这类结构。仅凭平衡剖面无法确定实际运行中各模受到的影响。应在相同的轴向谐波、网格、密度及耗散模型下，比较线性时间窗内各模振幅的对数斜率。

## 4. 复算

在本目录依次执行以下命令，依赖 NumPy 和 SciPy。每个脚本仅写入对应的结果文件。

```bash
python -B m3_linear_cross.py
python -B m3_linear_cross_scan.py
python -B m3_linear_cross_local.py
```

[整柱高阶有限元](m3_linear_cross.py) 保留可压缩和不可压缩两种闭合。[高模数抽样](m3_linear_cross_scan.py) 依次加密径向网格。[局地极限](m3_linear_cross_local.py) 独立计算剪切层本征值。三个脚本共用 [初始平衡](m3_audit.py)。
