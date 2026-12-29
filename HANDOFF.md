# Screw pinch 交换模可用能研究交接

接手时先复算 **Case B 的 `energy/main` 路径**。固定圆壁、逐元绝热且磁冻结的连续三维形变已经使每个轴向周期的势能降低 **187.632656 J**。末态仍有非零剩余力和进一步降能方向。这个数值可作为最大可释放势能的数值下界参考，精确可用能和稳定基态仍未确定。

## 1. 获取代码与复算

公开仓库发布后可使用下方的 HTTPS 地址。若收到的是离线交接包，在包所在目录执行 `git clone ./screw-pinch-rrm.bundle screw-pinch-rrm`，然后从下方的 `cd` 开始。两种方式只需选择一种。

在 macOS 或 Linux 终端运行。采用 Python 3.9–3.12，参考环境为 CPython 3.9.6。无需安装 M3D-C1 或提供模拟文件。

```bash
git clone https://github.com/KX-Fan/screw-pinch-rrm.git
cd screw-pinch-rrm
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B output/rrm_first_step/replay.py
```

首轮固定场重排应降低约 4.913435 J，随后弛豫再降低约 0.272353 J。加上三维起点已经释放的 163.894741 J，累计约 169.080528 J。对圆柱初态直接施加相同重排会升能约 0.856528 J，可用来检查映射方向。

```bash
# 从保存的三维系数重放主分支，并复核选步和末态
python -B output/rrm_first_step/replay.py --all
# 检验两段算法的约束、射线交点、曲率和多个网格上的记录
python -B zero_work_3d/continuous_rrm/test_results.py
python -B zero_work_3d/continuous_rrm/stability/driven/test_results.py
```

请保留 Python 断言。脚本使用相对文件位置，可在仓库根目录直接执行。加密版会构建大型数组，建议逐个运行。若只想看结果，克隆后在浏览器中打开下列 HTML 文件即可，无需 Python 或网络连接。

| 文件 | 用途 |
|---|---|
| [四阶段交互图](output/m3d_c1_talk/viewer.html) | 打开本地文件，按初始半径选面，比较初始圆柱、三维起点及第 14、22 轮 |
| [逐子步数据](output/m3d_c1_talk/data/energy_iterations.csv) | 区分固定场重排、交换探针驱动步骤和随后的弛豫 |
| [初态审计](constant_pitch/results/m3/audit.json) | 核对能量尺度、轴向磁通、Suydam 变号位置和独立径向平衡解 |
| [末态二阶试探](zero_work_3d/continuous_rrm/stability/driven/refinement.csv) | 按网格、试探空间维数检查负曲率方向和有限步能量变化 |

完整重放的最后一行应包含约 187.63265552 J 和 6 个负方向。这里用 23 维零斜率空间。扩大至 53 维后的 17 个负方向见加密表。不同平台的浮点末位可能有差别。

先区分三个操作。**重放**读取已有几何系数和动作，重算能量及约束。**重新搜索**从当前状态选择下一步，可能得到另一条路径。**加密**需要分别检验固定路径的积分误差、搜索空间的截断误差。运行会写入结果的脚本前保存参考数据，建议在单独的克隆中试验。保留 Python 的 `assert` 检查。

## 2. 物理目标与基准

研究周期直柱内交换模不稳定平衡能释放多少磁能与内能之和。优先保留嵌套物质磁面，可沿射线折返，要求压强、密度和磁场连续。固定圆壁无穿透且磁场切壁，壁功为零。排除重联、热混合及手工削平压强。可逆理想运动保持物质区域之间的包含关系。连续重排通过一部分磁通管向外伸、另一部分向内折返实现，不能直接对换两张完整的嵌套面。

以 $a$、$B_*$、$B_*^2/\mu_0$ 归一化长度、场和压强，取 $L_z/a=4\pi$、$\gamma=5/3$、$\rho_0=1$。以 $a=1\,\mathrm m$、$B_*=1\,\mathrm T$、$\mu_0=4\pi\times10^{-7}\,\mathrm{H/m}$ 换算焦耳。程序对全柱体积取平均时乘 $E_*=\pi a^2 L_z B_*^2/\mu_0=\pi\times10^7\,\mathrm J$，其中 $L_z$ 用物理长度。直接对无量纲体积积分时只乘 $a^3 B_*^2/\mu_0$。两种归一化相差 $4\pi^2$。

主算例 B 采用与 M3D-C1 平衡剖面一致的连续初态。以 $r$ 表示初始归一化半径，定义

$$
p_0=0.05(1-r^2)^8,\quad q_0=2+20\max(r-0.25,0)^3,
\quad B_{r0}=0,\quad B_{\theta0}=\frac{rB_{z0}}{2q_0}.
$$

由 $B_{z0}(0)=1$ 和 $\Pi_0'=-B_{\theta0}^2/r$ 求解 $B_{z0}$，其中 $\Pi_0=p_0+(B_{z0}^2+B_{\theta0}^2)/2$。$q_0=2$ 精确闭线平台止于 $r=0.25$，初态 Suydam 不稳定区延伸至 $r\simeq0.45015423$。两者边界不同。按 $\exp[i(m\theta-nz/2)]$ 记模数，$(2,1)$ 是基相位，$(4,2)$ 属于其二次谐波。选择基相位不意味着它在线性阶段增长最快。[初态线性谱](constant_pitch/m3_linear.md)与有限幅度释放回答不同问题。尚无配套的完整模拟能量收支，不能用动能峰值认证理想可用能。

设保向可逆物质映射为 $\chi$，$F=D\chi$ 为笛卡尔变形梯度，$J=\det F>0$。以下关系在初始物质点上求值，

$$
\rho\circ\chi=\rho_0/J,\quad p\circ\chi=p_0/J^\gamma,\quad
\mathbf B\circ\chi=F\mathbf B_0/J.
$$

逐元质量、比熵标签 $p/\rho^\gamma$ 与每个随体面元的磁通保持。逐物质面内的质量、热力学熵和两种磁通因此保持。固定空间位置的量可以改变。仅知道 $J$ 不能确定磁张力。

$$
\frac{W[\chi]}{E_*}=\left\langle
\frac{|F\mathbf B_0|^2}{2J}+\frac{p_0J^{1-\gamma}}{\gamma-1}
\right\rangle_{V_0},\qquad
\mathcal A=W_0-\inf_{\chi} W[\chi].
$$

角括号为初始体积平均。$W_0\simeq17{,}055{,}895.35\,\mathrm J$。累计降能 `release` 取 $W_0-W$，分量变化取末态减初态。变分路径中的步数与动力学时间没有直接对应关系。

## 3. 沿代码追踪一次完整计算

### 三维起点

[初态求解器](constant_pitch/m3_audit.py) 分别沿总压和 $(B_{\theta0}/r)^2$ 积分，两边在 $r=0.25$ 分段。全柱平均压强与平均磁压之比约为 1.0393%。[初始几何优化](constant_pitch/m3_ideal.py) 先拟合单螺旋谱。[加密程序](zero_work_3d/c_refine.py) 从已存的 [60 阶解](constant_pitch/results/m3/peak_candidate.json) 插值并优化至 72 和 84 阶。后续重放锁定 72 阶输入，便于跨网格比较。

从 [72 阶系数](zero_work_3d/results/C/extended_72.json) 和 [几何及角向压缩求解](zero_work_3d/c_chart.py) 开始。以 $x=r_0^2$ 为初始位置坐标，用 $Y=R^2=x+\sum_{k=0}^{72} f_k(x)\cos(ku)$ 表示几何，$u=2\Theta-Z/2$。$R$ 在此处指横截面物理半径，以 $a$ 归一。由 $S=Y_x$ 和校正相位导数 $M=\partial v/\partial u$ 决定压缩，首次重排前 $J=S/M$。核外剪切层可变形，外壁 $Y(1,u)=1$。所有 $(2k,k)$ 仍共用一个独立相位。

### 第 1 至 14 轮，固定场重排与压缩校正

[Grid.restack](zero_work_3d/continuous_rrm/iterate.py) 在 $10^{-5}<x<x_c=1/16$ 移动整条闭合磁通管。令 $b(x)=B_{z0}(\sqrt x)$，$F_b(x)=\int_0^x b(t)dt$，$w=F_b(x)/F_b(x_c)$。校正相位 $v$ 由 $v_u=M$ 得到，$dw\,dv$ 正比于磁通。生成函数 $\mathcal G=w\phi+f(w)H(\phi)$ 给出逆映射

$$
v=\phi+f'(w)H(\phi),\qquad
w_{\rm old}=w+f(w)H'(\phi),\qquad v_{\rm old}=\phi .
$$

两边的面积元均为 $(1+f'H')dw\,d\phi$。混合导数为正保证反演单值。每次先解出 $\phi$，再逆序复合全部动作并用 $F_b^{-1}$ 找回 $x_{\rm src}$。绘制物质磁面时取 $x_{\rm src}$ 的等值线。三维提升保持初始轴向坐标，并与 $\partial_{z_0}+\tfrac14\partial_{\theta_0}$ 对易。固定场重排依赖这个闭线结构，剪切区不能直接套用。

以 $t=B_Z$ 表示当前核内轴向场，重建 $\rho=t/b(x_{\rm src})$、$p=p_0(\sqrt{x_{\rm src}})\rho^\gamma$。固定欧拉磁场的子步只改变热能。随后 [correct.py](zero_work_3d/continuous_rrm/correct.py) 从总压方程和剩余力投影修正几何与压缩，压力始终从绝热标签恢复。[run.py](zero_work_3d/continuous_rrm/run.py) 的 `plans` 保存实际步长，`history` 分开记账。

- `energy` 首步 $H=-0.124\sin\phi$，固定场降能 4.913435 J，弛豫再降 0.272353 J，累计 169.080528 J。同一重排直接作用于圆柱会升能 0.856528 J。这是检查坐标、方向和符号的首个回归用例。
- `smooth` 与 `energy` 从同一三维起点独立出发。前者兼顾梯度和剩余力，后者优先降能。早期参数经过试扫，后期分别从 11 个小步和 14 个整步候选中筛选。有限候选耗尽不能证明最优。

### 后 8 轮，允许磁场变化的负曲率反馈

以 [core.py](zero_work_3d/continuous_rrm/stability/driven/core.py) 的 `make_state` 重建第 12 或 14 轮，在当前物理空间 $0.025<R<0.425$、$|2\Theta-Z/2|<0.74$ 的核内扇区更新，角度按周期取主值。[feedback.py](zero_work_3d/continuous_rrm/stability/driven/feedback.py) 在 24 维生成函数空间内求一阶虚功和路径二阶导数，主路径在零斜率子空间选负曲率方向。[driver.py](zero_work_3d/continuous_rrm/stability/driven/driver.py) 比较正负有限步的实际降能和剩余力，再做校正。

令 $y=R^2$，局部变换保持 $e^{-\kappa y}dy\,dv$，此处 $v$ 表示物理螺旋相位。由对称的两次隐式半步计算 $J_{\rm step}=e^{\kappa(y_1-y)}$。按冻结关系更新 $B_{Z1}=B_Z/J_{\rm step}$ 和绝热量。这里两类子步均可改变欧拉磁场。主路径允许全柱绝对力 RMS 比后八轮起点高至多 5%，这是选步容差，远未达到精确平衡。

## 4. 数值基线和验收

| 路径与总轮次 | 累计降能 / J | 全柱绝对力 RMS | 相对力 RMS |
|---|---:|---:|---:|
| 三维起点 | 163.894741 | 0.0109999 | 3.79987% |
| smooth 12 | 179.457352 | 0.000129089 | 0.06252% |
| smooth/main 20 | 180.314473 | 0.000130979 | 0.06308% |
| energy 14 | 186.544830 | 0.000146075 | 0.04251% |
| energy/main 22 | 187.632656 | 0.000149184 | 0.04315% |

核对 [前段逐轮记录](zero_work_3d/continuous_rrm/history.csv) 与 [后段审计](zero_work_3d/continuous_rrm/stability/driven/audit.csv)。后者 `it` 每个分支重新从零计数。第 22 轮选 `branch=energy, kind=main, N=18, P=840, split=2, it=8, phase=relax`。磁能增加 49.020465 J，内能减少 236.653121 J，净降幅约为初始总势能的 0.0011001%。$J$ 采样范围约为 0.996114 至 1.012212。另一路径 `energy/slope` 可降 188.222083 J，剩余力更高，不能用主路径的诊断量描述它。

力取 $\mathbf f=(\nabla\times\mathbf B)\times\mathbf B-\nabla p$，单位 $B_*^2/(\mu_0a)$。相对值为 $\|\mathbf f\|_2/\|\nabla p\|_2$，受分母影响。始终同时比较绝对力、局部峰值和压强梯度。第 22 轮在 23 和 53 维零斜率子空间内分别检出 6 和 17 个负曲率方向，正反向小步均可直接降能。非平衡背景上的路径曲率不能解释为线性增长率。末态未通过完整平衡或交换稳定性检验。

## 5. 固定场的排序上限

[排序程序](output/rrm_sorting_gap/check.py) 覆盖整个共振核。固定当前欧拉磁场与核外状态，按 $dQ=B_Z\,dV/V_{\rm column}$ 等磁通配对。令 $\sigma=p/B_Z^\gamma$、$C=B_Z^{\gamma-1}/(\gamma-1)$。允许任意配对时，最大的 $\sigma$ 配最小的 $C$。排序余量为

$$
G_{\rm sort}=E_*\left[\int\sigma C\,dQ-\int_0^{Q_c}\sigma^\downarrow(q)C^\uparrow(q)\,dq\right].
$$

三维起点、第 14 和第 22 轮的余量分别为 13.432、7.877、7.568 J。冻结起点场的累计释放上限约 177.327 J，第 14 轮已超过这个值，说明场和几何更新很重要。第 22 轮对应的 195.201 J 仅适用于冻结这一时刻的场并放宽配对限制。光滑可达性、平衡和稳定性均未约束，不能视为全三维可用能上界。详见 [逐网格记录](output/rrm_sorting_gap/results.csv)。

## 6. 理论边界与后续任务

- 当前共振核 $\mathbf B=b(\mathbf e_Z+R\mathbf e_\Theta/4)$ 的单螺旋假设下，完整平衡要求总压和 $b^2$ 仅随半径变化。结合严格单调的冻结标签，当前非圆物质磁面无法在该类中达到精确平衡。原算法保留的轴心小区也仍有局域负方向。
- [项目内部证明](zero_work_3d/proof.md) 第 3 节的恒螺距 Case A 取 $q=0.5$，不能把其能量矛盾直接套给 Case B。第 4 节针对 Case B 的精确三次接合剖面，假设理想映射至少 $C^2$ 且跨平台边缘 $C^4$，推出任何精确平衡在平台外侧任意小邻域均有负二阶势能扰动。推导尚待独立审阅。该假设施加在物质映射上，未排除正则性较低且物理量连续的构型，也未排除光滑化的其他初态。
- 历史分段弱平衡约降 25.346 J，存在界面跳变。另一精细折返极限约降 220.478 J，界面总压失配。这些是不同竞争构型，不能累加，也不满足当前连续稳定基态的目标。

接手后建议先完成以下工作，每次保留输入系数、网格、动作和诊断。

1. **自动产生固定场重排方向。** 在 $dQ=du\,dv$ 的闭线标签坐标上定义 $\{f,g\}=f_u g_v-f_v g_u$。令 $\dot u=-G_v,\ \dot v=G_u$，取满足边界条件的正交投影 $G=P\{\sigma,C\}$，则 $W'/E_*=-\|G\|_2^2$。这是待实现方案。先用中心差分核对符号，再对有限步回溯选步，并监控 $G_{\rm sort}$。一阶投影为零仍需检查二阶及有限幅度方向。
2. **联合优化几何。** 从第 14 和 22 轮分别出发，引入与 $(2,1)$ 线性独立的相位及其耦合旁带，允许沿场伸缩和全柱响应。使用完整 $D\chi$ 推前磁场，重新推导单位磁通的管体积。核外剪切区需独立处理。对平台边缘与轴心单独加密。
3. **验收与判别。** 逐面及逐元守恒、无散和嵌套性与能量同步核查。以归一化守恒误差低于 $10^{-8}$、相对力 RMS 低于 $10^{-5}$ 为研究目标。至少三级网格检查局部力、压强及电流梯度是否集中。在收敛平衡上做闭线交换试探与适用的三维局域稳定性检验。另对光滑接合和弱剪切初态重求径向平衡，分别记录其可用能，避免把改变初态当作同一组冻结量下的改进。


## 7. 重新求解与维护

以下命令均从仓库根目录运行。除代数检查外，求解和绘图脚本会覆盖对应的参考输出。在另一份克隆中运行并与原版本比较。先记录提交号及依赖版本，保留原始系数作为回归基线。

~~~bash
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B constant_pitch/m3_audit.py
python -B constant_pitch/m3_edge_check.py
python -B output/rrm_sorting_gap/check.py
python -B output/m3d_c1_talk/geometry.py
python -B output/m3d_c1_talk/make_viewer.py
~~~

[代数脚本](constant_pitch/m3_edge_check.py) 检查接合处级数系数及历史能量账，无法单独证明整个不存在性命题。[排序脚本](output/rrm_sorting_gap/check.py) 重算三组网格。交互图使用保存的轮廓与能量表，更换路径时还需同步更新 [阶段表](output/m3d_c1_talk/data/energy_summary.csv) 及图中标注。

如要追溯 72 阶解的来源，先用 [m3_ideal.py](constant_pitch/m3_ideal.py) 中的 star_fit 和 high 将双叶谐波扩展至 28 阶，再由 [m3_refine.py](constant_pitch/m3_refine.py) 加密至 60 阶。[m3_prepare.py](constant_pitch/m3_prepare.py) 检查路径、减小正则化参数并输出 peak_candidate.json。[c_refine.py](zero_work_3d/c_refine.py) 继续至 72、84 阶。仓库保留了 18、28、60、72 和 84 阶检查点，便于分段核对。重新优化可能因浮点实现和收敛路径不同而出现差异。

要更改优化过程，可依次阅读 [初始三维形变](zero_work_3d/C.md)、[前段搜索](zero_work_3d/continuous_rrm/README.md) 和 [后段搜索](zero_work_3d/continuous_rrm/stability/driven/README.md)。每份说明中的命令以它所在的目录为工作目录。前段 run.py 的 plans 固定了历史动作，scan.py 和 refine.py 追溯候选筛选。后段 driver.py 重新选步，verify.py 在多网格上重放。更新前段输入后，重新生成依赖它的后段动作，不能混用新旧基线。

[离轴环带试验](zero_work_3d/continuous_rrm/stability/annulus_iter/README.md) 已将局域探针用于不从轴心开始的不稳定区。它采用另一组初态和受限位移，展示算法可迁移性，能量不能直接与本例相加。恒螺距、界面弱解和固定壁界在本仓库主要作为理论对照，完整连续数值主线为 Case B。
