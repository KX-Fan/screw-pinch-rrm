# 固定壁理想映射的稳定性障碍

本附录保留项目原推导中的反证和弱极限部分，沿用其符号和公式编号。以下是针对特定初态的研究推导，尚未经外部同行评审。第 3 节给出恒螺距的能量矛盾，第 4 节要求剪切初态的物质映射跨平台边缘至少为 $C^4$。第 6 节说明为什么存在广义极小态仍不足以确定其磁面。

## 1　变分问题和初态

取 $a,B_*,B_*^2/\mu_0$ 为长度、磁场和压强单位，$\Gamma=5/3$，$\rho_0=1$。令 $X$ 是与恒等映射通过保壁运动相连、保持取向的一一物质映射。以 $F=\nabla_0X$ 表示笛卡尔变形梯度，$J=\det F>0$。令 $d\lambda_0$ 为归一到 1 的初始体积测度。每个有限形变均有

$$
 \rho\circ X=\rho_0/J,\qquad p\circ X=p_0 J^{-\Gamma},\qquad
 \mathbf B\circ X=F\mathbf B_0/J.
$$

因此逐元质量、$p/\rho^\Gamma$ 与每张随体曲面的磁通守恒，初始嵌套环面仍是嵌套环面。密度、压强、磁场强度、磁通管体积和空间中的磁面形状都可变。允许的重排须有理想映射或逼近序列作为依据。取实际轴长 $L_z$，$E_*=\pi a^2 L_z B_*^2/\mu_0$，定义

$$
 w[X]=\frac{W[X]}{E_*}
 =\int\left(\frac{|F\mathbf B_0|^2}{2J}
       +\frac{p_0 J^{1-\Gamma}}{\Gamma-1}\right)d\lambda_0,
 \qquad w_*=\inf_X w[X],\qquad
 \mathcal A=E_*(w_0-w_*).
$$

对 $X$ 后复合任意小的光滑保壁流，初速为 $\xi$。能量的一阶变分为

$$
 \delta w=\int\!\left[\mathbf B\otimes\mathbf B:\nabla\xi
 -(p+|\mathbf B|^2/2)\nabla\cdot\xi\right] d\lambda .
$$

内点紧支撑试探任意，故经典极小点必有 $(\nabla\times\mathbf B)\times\mathbf B=\nabla p$，且沿每条允许路径 $w''(0)\ge0$。其中任一条路径给出负二阶导数，就排除了极小。即使两个必要条件都成立，仍要比较有限幅度的竞争态才能证明全局最小。$\mathcal A$ 是运动学定义的可用能。理想动力学还保总能量，磁能和内能之和的下降可转入动能，不能据此保证系统从静止自行演化到另一个静止状态。

### M3D-C1 脚本对应的初始平衡

采用 [profiles_gen.ipynb 对应的连续平衡方程](../constant_pitch/m3_audit.py)，$a=1$ m，$B_*=1$ T，$L_z/a=4\pi$。记 $x=(r_0/a)^2$，$s=1/16$，$b=B_{z0}$，$\Omega=B_{\theta0}/(\sqrt x\, b)$，$B_{r0}=0$。以下 $(\theta,z)$ 都是初始物质坐标，$z$ 已归一化。

$$
 q_0=2+20(\sqrt x-1/4)_+^3,\quad
 \Omega=1/(2q_0),\quad p_0=0.05(1-x)^8,\quad b(0)=1,
$$
$$
 \Pi_0=p_0+\tfrac12 b^2(1+x\Omega^2),\qquad
 \partial_x\Pi_0=-\tfrac12 b^2\Omega^2 .
$$

## 2　核内整管交换的必要条件

先给出两个算例共用的引理。考虑一段满足 $\Omega=\ell$ 的闭线区。令

$$
 \psi(x)=\int_0^x b(t)dt,\quad
 D=\partial_z+\ell\partial_\theta,\quad
 j=J/b,\quad \sigma=p_0/b^\Gamma,\quad H=\langle|DX|^2\rangle_{\rm line}.
$$

$DX$ 表示沿初始螺旋方向对 $X$ 的笛卡尔分量求导。$H$ 是它在初始闭线参数下的均方值。$j$ 是单位初始磁通的体积因子。以下将拉回的 $p\circ X$ 简写为 $p$。平衡给出 $\mathbf B\cdot\nabla p=0$，因 $p=\sigma j^{-\Gamma}>0$，$j$ 沿线不变。对 M3D-C1 核有 $\ell=1/4$，$v=2\theta-z/2$ 标记闭线，周期为 $8\pi$。$p_0$ 递减且 $b$ 递增，所以 $\sigma_\psi<0$。后一个符号可由 $b^2$ 的初态方程直接核验，见[初态推导](../constant_pitch/m3_audit.py)。

**实际容许的试探。** 在 $(\psi,v)$ 上作靠近两端为恒等的小变形 $f$，提升到物质空间时保持 $z$，令 $\theta$ 增加相位增量的一半。该变形与 $D$ 对易。记 $N=\det Df^{-1}$，$M=H/j$，$L=j^{1-\Gamma}$。将 $X$ 与上述提升预复合后，按新的管位坐标积分得到

$$
 w_c[X\circ f]=
 \int\left[\frac{M}{2}N^2+
 \frac{L}{\Gamma-1}(\sigma\circ f^{-1})N^\Gamma\right]\frac{d\psi\,dv}{2\pi}.
$$

磁通密度按逆面积比 $N$ 变化，逐元绝热给出 $N^\Gamma$。取 $f^{-1}={\rm id}-\epsilon(\eta,\zeta)$，$d=\eta_\psi+\zeta_v$，$e=\eta_\psi\zeta_v-\eta_v\zeta_\psi$，则 $N=1-\epsilon d+\epsilon^2 e$。令 $K=M+\Gamma\sigma L/(\Gamma-1)$。一阶驻定及其旋度给出

$$
 \nabla K=\frac{L}{\Gamma-1}\nabla\sigma,\qquad
 L_v\sigma_\psi=0,\qquad M_\psi=-jp_\psi.
$$

因此 $j,p,H$ 只依赖 $\psi$，尽管末态几何可以是三维的。记 $A=M+\Gamma\sigma L>0$。二阶导数的原始被积式为

$$
 A d^2+2K e+
 \frac{2\Gamma L\sigma_\psi\eta d+L\sigma_{\psi\psi}\eta^2}{\Gamma-1}.
$$

使用 $e=\partial_\psi(\eta\zeta_v)-\partial_v(\eta\zeta_\psi)$，分部积分后得到 $A d^2+2L\sigma_\psi\eta d+L\sigma_\psi (j_\psi/j)\eta^2$。由 $M_\psi=-jp_\psi$ 配方得

$$
 w_c''(0)=\int\left[
 A\left(d+\frac{L\sigma_\psi}{A}\eta\right)^2+
 \frac{L\sigma_\psi H_\psi}{H+\Gamma pj^2}\eta^2
 \right]\frac{d\psi\,dv}{2\pi}.
 \tag{1}
$$

若某开区间 $H_\psi>0$，在其中选非零紧支撑函数 $f_0$，取 $\eta=f_0\cos v$、$\zeta=-(f_0'+L\sigma_\psi f_0/A)\sin v$。正平方项消失，余项严格为负。因此

$$
 \boxed{\text{交换稳定要求}\quad H_\psi\le0\quad\text{当}\quad\sigma_\psi<0.}
 \tag{2}
$$

在有限正则性下，可用光滑试探在一阶导数范数内逼近严格负方向。这个判据直接来自完整平衡上的一族三维允许扰动。它没有假定末态为圆柱，也没有把柱形 Suydam 公式套到三维磁面上。

**首个推论。** 对 M3D-C1 的平台，由绕行同伦 $\langle DX\rangle_{\rm line}=\mathbf e_z$，故 $H\ge1$。若正半径有等号，$DX$ 恒为 $\mathbf e_z$，初态同一线相距 $4\pi$ 的两个不同点在周期柱中重合，违反单射性。故正半径上 $H>1$。直轴且轴上场强恒定时 $H(0)=1$，已与式（2）矛盾。以下还会去掉该磁轴假设。

## 3　恒螺距基准的简短反证

本节单独取 $B_{\theta0}=r_0,\ b=1,\ p_0=2-x,\ L_z/a=4\pi$。此时 $D=\partial_z+\partial_\theta,\ \psi=x,\ v=\theta-z$，相位增量直接提升为极角增量。整柱可用式（2）。假设存在稳定的光滑理想静力平衡。壁面上 $X=(\cos\Theta,\sin\Theta,Z)$，同伦保证 $\Theta-\theta$、$Z-z$ 有周期提升，每条闭线上 $\langle D\Theta\rangle=\langle DZ\rangle=1$。故

$$
 H(1)=\langle(D\Theta)^2+(DZ)^2\rangle\ge2,\qquad H(x)\ge H(1).
$$

又有 $\int_0^1 j\,dx=1$。由凸性与 Hölder 不等式，

$$
 w_M=\int_0^1\frac{H}{2j}dx\ge1,\qquad
 w_T=\frac32\int_0^1(2-x)j^{-2/3}dx
 \ge\frac32\left[\int_0^1(2-x)^{3/5}dx\right]^{5/3}.
$$

最后一个不等式来自将 $(2-x)^{3/5}$ 分解为 $[(2-x)j^{-2/3}]^{3/5}j^{2/5}$。所以

$$
 w_{\rm stable}\ge1+\frac32
 \left[\frac58(2^{8/5}-1)\right]^{5/3}
 =3.23303488245\ldots>3=w_0 .
$$

恒等映射本身可行，初态 $H=1+x$ 还给出严格降能方向，因而 $w_*<3$。矛盾证明该下确界不能由单个光滑理想映射取得。**3.233 是假定已平衡且稳定后推出的必要下界**，不适用于一般试探构型。其他轴长见任意周期的另一条证明。M3D-C1 的 $x=s$ 是可动的内磁面，不能当作刚壁使用。

## 4　M3D-C1 精确剖面的平台边缘定理

**命题。** 对第 1 节的精确分段平衡，设 $X$ 是三维理想微分同胚，至少 $C^2$，并在初始材料面 $x=s$ 的邻域内跨界 $C^4$，$J>0$。若推前场处处静力平衡，则存在一个在平台外侧任意小邻域内支撑的理想扰动，使 $w''(0)<0$。因此在该类映射中不存在局部极小或全局基态。无需磁轴为直线、轴上场强恒定或末态具有连续对称性。

这里 $C^4$ 是对 **物质映射** 的充分正则性假设，并非要求磁场本身 $C^4$。原 $q_0$ 只有 $C^2$，物理演化不保证产生满足此假设的映射。第 4.1 至 4.3 节给出共同的几何部分，第 4.4 至 4.5 节从外侧证明命题。第 5 节在更高正则性下从内侧独立构造负方向。

### 4.1　平衡在接合处强制两条度量行闭合

在外侧 $x>s$，无理绕转面稠密，连续的 $p,J$ 沿线不变就必在每个面上恒定。内侧由第 2 节得到同一结论。记 $\ell=1/4$、$\delta=x-s$，则

$$
 h=\Omega-\ell=-20\,\delta_+^3+O(\delta_+^4),\qquad
 k=\frac{s\ell}{1+s\ell^2}=\frac4{257}.
$$

采用两个对易的常系数切向导数

$$
 \partial_u=D=\partial_z+\ell\partial_\theta,\qquad
 \partial_w=\partial_\theta-kD,\qquad
 D_\Omega=\partial_z+\Omega\partial_\theta
 =(1+kh)\partial_u+h\partial_w .
$$

$u,w$ 各自的周期为 $8\pi$ 和 $257\pi$。它们对应原始极角、轴向的绕数对 $(1,2)$ 和 $(128,-1)$。分别按这两个周期积分是对环面作有限重覆盖，归一均值不变。记

$$
 E=|X_u|^2,\qquad g=X_u\cdot X_w,\qquad G=|X_w|^2,\qquad
 \beta_1=E\,du+g\,dw,\quad \beta_2=g\,du+G\,dw .
$$

令 $d_T$ 表示只在角变量上求外微分。将 $\mathbf B\cdot dX$ 拉回物质坐标，其外微分与磁场方向收缩等于 $dp$。因 $p$ 为面函数，在二维切平面上这个二形式与非零切向量收缩为零，故其切向部分为零。$b/J$ 也是面函数，得

$$
 (1+kh)d_T\beta_1+h\,d_T\beta_2=0 .
 \tag{3}
$$

内侧 $h=0$，故 $d_T\beta_1=0$。对任一光滑角测试函数，将 $d_T$ 分部积分到测试函数上，所余度量的配对关于 $x$ 为 $C^3$。它在内侧恒零，故在外侧是 $o(\delta^3)$。由式（3）除以 $h$ 后取极限，可得接合面上 $d_T\beta_2=0$。因角向导数连续，这个结论逐点成立。

### 4.2　法向平衡强制正交

记 $\nu=b^2$、$d=(1+kh,h)$、$Q_{ij}=\nu d_i d_j$，$i,j$ 在 $u,w$ 中求和。本节用下标 $x$ 表示对原标签 $x$ 求导。将 $\nabla p=(\mathbf B\cdot\nabla)\mathbf B-\nabla(|\mathbf B|^2/2)$ 点乘 $X_x$，使用 $\mathbf B\circ X=(b/J)D_\Omega X$，得

$$
 J^2p_x=Q_{ij}X_{ij}\cdot X_x
 -\tfrac12\partial_x(Q_{ij} X_i\cdot X_j)
 +\frac{J_x}{J}Q_{ij}X_i\cdot X_j .
 \tag{4}
$$

把**初态**的内侧系数用 $\Omega=\ell$ 和原总压方程解析延拓到外侧，记作 $\bar\nu,\bar Q,\bar\Pi_0$。比较方程时 $X,J,p=p_0J^{-\Gamma}$ 始终用同一个真实映射。用 $\bar Q$ 代入式（4）所得残差跨界 $C^2$，内侧恒为零，故外侧为 $o(\delta^2)$。记 $\Delta$ 为真实系数减延拓系数。总压方程给出 $\Delta\Pi_0=O(\delta^4)$，且

$$
 \nu=\frac{2(\Pi_0-p_0)}{1+x\Omega^2},\qquad
 \Delta\nu=-2k\nu_s h+O(\delta^4),\qquad \nu_s=\nu(s).
$$

所以 $\Delta Q_{uu}=O(\delta^4)$、$\Delta Q_{uw}=\nu_s h+O(\delta^4)$、$\Delta Q_{ww}=O(\delta^6)$。这些初态系数在右侧解析，可以逐阶求导。两方程相减，唯一的 $\delta^2$ 项是 $-\nu_s h_x g(s)$ 的首项。由于 $h_x=-60\delta^2+O(\delta^3)$，必有

$$
 \boxed{g(s,u,w)=0.}
$$

这一步利用了初态三阶导数的跳跃。若对 $q_0$ 作光滑插值，比较时的首个非零阶可能改变或完全消失。

### 4.3　接合磁面必为沿轴向平移的柱面

两条度量行闭合且 $g=0$，得到 $E_w=G_u=0$。故界面度量为

$$
 a_1(u)^2du^2+c_1(w)^2dw^2,\qquad a_1=|X_u|>0,\quad c_1=|X_w|>0.
$$

用 $dt=a_1 du$、$dy=c_1dw$ 即成平面度量。环面的通用覆盖为完备欧氏平面，提升后的空间曲面横向坐标有界，曲率有界。以下说明这为何迫使柱面沿 $z$，同时允许横截面非圆、偏心甚至非凸。

在第二基本形式不为零处，因高斯曲率为零，可取正交单位主方向 $e,f$，形算子满足 $Se=0,\ Sf=Kf$，$K\ne0$。将其代入 Codazzi 关系 $(\nabla_e S)f=(\nabla_f S)e$，得 $\nabla_e e=0$、$eK=-AK$，其中 $A=\langle\nabla_f e,f\rangle$。平面度量的曲率为零给出 $eA=-A^2$。沿 $e$ 曲线用弧长 $l$ 参数化，

$$
 A(l)=\frac{A(0)}{1+A(0)l},\qquad
 K(l)=\frac{K(0)}{1+A(0)l}.
$$

该曲线内禀和法向加速度均为零，在空间中是直线。它不能在有限处达到 $K=0$，也不能出现曲率发散，故由完备性可双向无限延伸。横向坐标有界迫使它沿 $z$。平坦点由连续性补齐，平坦开块上的法向恒定并与边缘相接。整个提升面若全平坦将覆盖一个横向无界的平面，亦不可能。于是 $\mathbf e_z$ 处处相切，原嵌入环面为 $\mathcal C\times S^1_z$，$\mathcal C$ 是平面简单闭曲线。

以 $S$ 为 $\mathcal C$ 的逆时针弧长，$\boldsymbol\tau$ 为单位切向，$\mathbf n$ 为外法向，$\partial_S\boldsymbol\tau=-\kappa\mathbf n$。简单闭曲线的切向总转角给出 $\oint\kappa\,dS=2\pi$。$X_u/a_1$ 和 $X_w/c_1$ 在平面度量中平行，$\boldsymbol\tau,\mathbf e_z$ 也平行，故存在常数 $\lambda,\mu$ 使

$$
 S_u=\lambda a_1,\qquad S_w=\mu c_1.
$$

两者都非零。事实上，界面与外壁之间是平面环带乘轴向圆周。把界面上的初始角圈和轴向圈随材料半径连续推到外壁，横向绕数由壁面同伦固定为 1 和 0。因此 $u$ 和 $w$ 方向在 $\mathcal C$ 上分别绕 1 和 128 周。这不要求 $\mathcal C$ 包含几何原点。$x=r_0^2/a^2$ 的体积元含因子 $1/2$，从 $(\theta,z)$ 到 $(u,w)$ 的变换行列式绝对值为 1，故

$$
 X_x\cdot\mathbf n=\frac{J_s}{2a_1c_1}>0 .
 \tag{5}
$$

这里 $J_s=J(s)$。至此还不能假设 $a_1(u)$ 恒定。

### 4.4　界面几何决定一个严格的符号

以下撇号统一表示对 $\psi=\int_0^x b\,dx$ 求导。记 $\psi_s=\psi(s)$，$h_j=j'/j$，$\mathbf t=X_u/a_1$，$T=\mathbf t\cdot X_\psi$。界面上 $\Omega'=0$，$D_\Omega=\partial_u$。式（4）换到磁通坐标为

$$
 j^2p'=X_{uu}\cdot X_\psi-X_u\cdot X_{u\psi}+h_j a_1^2.
$$

利用 $\partial_u\mathbf t=-a_1\lambda^2\kappa\mathbf n$，除以 $a_1^2$ 得

$$
 h_j-\frac{j^2p'}{a_1^2}
 =\partial_u(T/a_1)+2\lambda^2\kappa\,\mathbf n\cdot X_\psi .
$$

在固定 $w$ 下对 $u$ 作周期平均，并用 $X_\psi=X_x/b_s$、式（5），得到

$$
 C_s:=h_j-j^2p'\langle a_1^{-2}\rangle_u
 =\frac{j_s\lambda^2}{c_1(w)}
 \left\langle\frac{\kappa(S)}{a_1(u)}\right\rangle_u .
$$

左端与 $w$ 无关。两侧乘 $c_1^2$ 并对 $w$ 平均。固定任何 $u$，有 $\langle c_1\kappa\rangle_w=\langle c_1\rangle_w\,2\pi/|\mathcal C|$，因为 $dS=\mu c_1dw$ 且走过完整圈数。于是

$$
 C_s=j_s\lambda^2
 \frac{\langle c_1\rangle_w}{\langle c_1^2\rangle_w}
 \langle a_1^{-1}\rangle_u\frac{2\pi}{|\mathcal C|}>0 .
 \tag{6}
$$

正号来自总转角，局部曲率可以变号。再用 $p=\sigma j^{-\Gamma}$ 消去 $h_j$，

$$
 p'\big(1+\Gamma p j^2\langle a_1^{-2}\rangle_u\big)
 =j^{-\Gamma}\sigma'-\Gamma p C_s<0 .
 \tag{7}
$$

因此 $p'_s<0$。这里的压力梯度是在初始标签下对末态压力求导，并未预先规定末态压力仍向外下降。

### 4.5　在外侧造出真实的负方向

这一节不需要求解完整本征谱。我们在材料环带 $\psi_s<\psi<\psi_s+\varepsilon_0$ 内构造一族有限波数的试探，$\varepsilon_0>0$ 可任意小。写成磁通坐标后，

$$
 d\nu_0=\frac{d\psi\,d\theta\,dz}{2\pi(4\pi)},\qquad
 w=\int\left[\frac{|D_\Omega X|^2}{2j}
       +\frac{\sigma j^{1-\Gamma}}{\Gamma-1}\right]d\nu_0 .
$$

这里 $d\lambda_0=d\nu_0/b$，因此在新坐标中参与推前的磁通向量密度恰为 $D_\Omega$。以标签速度 $U=(v,w_1+\Omega t,t)$ 生成的流预复合 $X$，三个分量依次对应 $\psi,\theta,z$。定义

$$
 \mathbf T=D_\Omega X,\quad d_1=v'+\partial_\theta w_1,\quad
 d=d_1+D_\Omega t,\quad R=D_\Omega w_1-\Omega'v .
$$

记 $\alpha=(\mathbf T/j)\cdot dX$。平衡给出 $d\alpha=d\psi\wedge(A\,d\theta+B\,dz)$ 和 $\Omega A+B=-jp'$。由 $d(d\alpha)=0$ 得 $D_\Omega A=0$，故在外侧 $A,B$ 为面函数。能量对流参数的二阶导数为

$$
 \begin{aligned}
 Q[U]=\int\bigg[
 &\frac{|X_\psi D_\Omega v+X_\theta R-\mathbf T d_1|^2}{j}
  +2AvD_\Omega w_1-A\Omega'v^2\\
 &+jp'(h_j v^2+2v d_1)
  +\Gamma jp(h_jv+d_1+D_\Omega t)^2
 \bigg]d\nu_0 .
 \end{aligned}
 \tag{8}
$$

**式（8）的推导。** 在固定的 $X$ 上，标签磁通密度的一阶导为
$L_1=[D_\Omega,U]-D_\Omega\,{\rm div}\,U=(D_\Omega v,R-\Omega d_1,-d_1)$，其中第二项是向量乘散度。它无散，二阶导为 $[L_1,U]-L_1\,{\rm div}\,U$。与 $\alpha$ 配对并分部积分，磁能二阶导为 $|dX(L_1)|^2/j+d\alpha(U,L_1)$ 的积分。展开第二项并利用 $D_\Omega A=D_\Omega(jp')=0$，其积分等于 $2AvD_\Omega w_1-A\Omega'v^2+jp'v(d_1-D_\Omega t)$ 的积分。标签上的绝热压强因子满足 $\dot P=-U\cdot\nabla P-\Gamma P d$，$P(0)=\sigma$。再求导一次，按 $j^{1-\Gamma}/(\Gamma-1)$ 加权并分部积分，得到 $j^{1-\Gamma}(\sigma'v+\Gamma\sigma d)(h_jv+d)$ 的积分。相加即得式（8）。

**试探与极限次序。** 先固定一个实三角多项式 $P_1(\theta,z)$。取偶数 $m$ 大于它的全部极向阶数，$\varphi=m(\theta-\ell z)+\eta_0$，因此载波的轴向模数为 $n=m/2$。取 $V_0$ 光滑紧支撑在 $(1,2)$ 且平方积分为 1，令

$$
 V_\epsilon=\epsilon^{-1/2}V_0((\psi-\psi_s)/\epsilon),\quad
 v=V_\epsilon\cos\varphi,\quad
 d_1=P_1v,\quad
 \partial_\theta w_1=d_1-v',\quad D_\Omega t=-(h_j+P_1)v .
 \tag{9}
$$

所有极向频率非零，第一条角向方程可周期求解。第二条只含有限个频率。对每个固定的 $m,P_1$，外侧 $\Omega$ 严格单调，取 $\epsilon$ 充分小便能避开所有位于开环带内的共振面。恰在界面共振的频率在支撑内也可逆。$t$ 的幅度可随 $\epsilon$ 减小而增大，但每个有限试探都有有限幅度，且可单独缩小流参数。式（8）中的最后一项恰为零。

在支撑上 $\Omega-\ell=O(\epsilon^3)$、$\Omega'=O(\epsilon^2)$。对 $L^2(d\nu_0)$ 范数有

$$
 \|D_\Omega v\|_2=O(m\epsilon^3),\quad
 \|\Omega'v\|_2=O(\epsilon^2),\quad
 \|D_\Omega w_1\|_2=O(\epsilon^2)+O_{P_1}(m^{-1}+\epsilon^3).
$$

最后一项可直接从 $D_\Omega\partial_\theta^{-1}$ 的乘子读出。对 $v'$ 的载波乘子为 $\Omega-\ell$，而 $\|v'\|_2=O(1/\epsilon)$。对 $P_1v$ 的旁带，乘子为 $(\pm m(\Omega-\ell)+k_0\Omega-l_0/2)/(\pm m+k_0)$，其中 $k_0,l_0$ 固定。

对 $\eta_0$ 均匀平均并乘 2，先令 $\epsilon\to0$ 再令偶数 $m\to\infty$，式（8）只剩

$$
 \left\langle\frac{E}{j_s}P_1^2
       +j_s p_s'(h_{j,s}+2P_1)\right\rangle_{\theta,z}.
$$

最后让三角多项式一致逼近 $-j_s^2p_s'/E$，即上式的逐点最小位置。$E=a_1(u)^2$，故 $\langle E^{-1}\rangle_{\theta,z}=\langle a_1^{-2}\rangle_u$。由式（6）、（7），极限为

$$
 \boxed{j_s p_s'\left(h_{j,s}-j_s^2p_s'\langle a_1^{-2}\rangle_u\right)
             =j_s p_s'C_s<0.}
 \tag{10}
$$

严格负号意味着依次选足够好的多项式、足够大的**有限**偶数、足够小且为正的支撑宽度、某个常相位，就能使 $Q<0$。对这一固定试探可在外侧作光滑逼近而不改变符号。扰动是预复合的理想流，保留原全部冻结约束。于是任何满足假设的平衡都有下降方向，命题得证。这个构造没有给出最快增长率，因试探的惯性并未归一。


## 5　第二条检验路径，跨界更光滑时从核内得到矛盾

本节仍用第 4.1 至 4.3 节的几何结果，加上 $X$ 在界面附近跨界 $C^6$ 的充分条件。本节改用 $x$ 导数。我们将证明 $H_x(s^-)>0$，直接违反式（2）。这条论证不需要外层高模数试探。

### 5.1　高一阶匹配

由式（3），$d_T\beta_1=o(\delta^4)$，故 $d_T\beta_2=o(\delta)$。因而两行度量及它们的 $x$ 导数在 $s$ 上均闭合。特别地

$$
 \partial_w\langle g_x\rangle_u=0,\qquad
 \partial_u\langle g_x\rangle_w=0 .
 \tag{11}
$$

再看式（4）。令 $k(x)=x\ell/(1+x\ell^2)$，$k=k(s)$，$k_1=\ell/(1+s\ell^2)^2>0$。利用 $\Delta(\nu\Omega^2)=2\ell\nu_s h/(1+s\ell^2)+O(\delta^4)$ 并积分初态总压方程，取 $\delta>0$ 得

$$
 \Delta\Pi_0=-\frac{\ell\nu_s}{4(1+s\ell^2)}\delta h+O(\delta^5).
$$

按 $\nu=2(\Pi_0-p_0)/(1+x\Omega^2)$ 展开，可得

$$
 \begin{aligned}
 \Delta Q_{uu}
 &=2[k-k(x)]\bar\nu h+\frac{2\Delta\Pi_0}{1+x\ell^2}+O(\delta^5)\\
 &=-\tfrac52 k_1\nu_s\delta h+O(\delta^5),\\
 \Delta Q_{uw}&=\nu_s h+O(\delta^4),\qquad \Delta Q_{ww}=O(\delta^6).
 \end{aligned}
$$

延拓残差此时为 $o(\delta^3)$。令 $h=\alpha_3\delta^3+O(\delta^4)$、$\alpha_3=-20$。用 $g(s)=0$，在式（4）的差中取 $\delta^3$ 项并除以 $\alpha_3\nu_s$。第一项给 $2X_{uw}\cdot X_x$，第二项给 $5k_1 E-4g_x$，最后一项无贡献。于是界面上

$$
 4g_x=5k_1a_1^2+2X_{uw}\cdot X_x
     =5k_1 a_1^2-J_s\lambda\mu\kappa(S).
 \tag{12}
$$

末式使用 $X_{uw}=-\lambda\mu a_1c_1\kappa\,\mathbf n$ 及式（5）。恒等映射给 $E=1+s\ell^2$、$g_x=\ell/E$、$2X_{uw}\cdot X_x=-\ell/E$，正好满足式（12）。[独立代数核验](../constant_pitch/m3_edge_check.py)还直接展开了接合处系数。

### 5.2　闭线参数速度为何必须恒定

对式（12）按 $u$ 平均。由式（11），$\langle\kappa\rangle_u$ 与 $w$ 无关。再对 $w$ 作 $c_1dw$ 加权平均，因横截面走过完整圈数，这一常数是 $\bar\kappa=2\pi/|\mathcal C|$。固定任何 $w$，按 $a_1du$ 加权也得到同一平均。故

$$
 \langle\kappa\rangle_u
 =\frac{\langle a_1\kappa\rangle_u}{\langle a_1\rangle_u}
 =\bar\kappa .
$$

对式（12）分别取 $a_1du$ 与 $du$ 的归一平均，作差后对 $w$ 平均。左侧由式（11）为零，曲率项也抵消。因 $k_1>0$，必须

$$
 \langle a_1^3\rangle_u=\langle a_1^2\rangle_u\langle a_1\rangle_u.
$$

左减右等于 $\tfrac12\langle(a_1(u)-a_1(v))^2(a_1(u)+a_1(v))\rangle_{u,v}$，正函数 $a_1$ 只能为常数。此步排除了沿线参数速度变化产生的切向加速度。

### 5.3　核内负方向

$X_{uu}=-a_1^2\lambda^2\kappa\,\mathbf n$。对核内闭线均方值 $H=\langle|X_u|^2\rangle_u$ 求导，按 $u$ 分部积分并取内侧极限，

$$
 H_x(s^-)=-2\langle X_{uu}\cdot X_x\rangle_u
 =\frac{J_s a_1\lambda^2}{c_1(w)}
   \frac{2\pi}{|\mathcal C|}>0 .
$$

因为 $\psi_x=b>0$，内侧某开环带上 $H_\psi>0$。式（1）的显式整管交换给出 $w''(0)<0$。这个矛盾与第 4 节从外侧得到的结论一致。

## 6　下确界为何仍有物理意义

势能控制沿磁场的变形和压缩，却没有统一控制全部横向梯度。因此一列光滑嵌套磁面可以越来越细，有限步都满足磁冻结，极限未必能由同一类映射表示。由第 4 节也可知，若最小化序列有一个仍属于命题所述类别的非退化极限，且势能连续收敛，就会与负方向矛盾。这个推论没有指定必须形成哪一种奇异结构。

### 在保留能量的闭包中存在广义极小态

把恒螺距的弱极限构造推广到此剖面时，需处理壁上 $p_0=0$。对任一能量有界的理想序列，以 $\rho_0=1$ 和 $t=\eta/(\Gamma-1)$ 有

$$
 \int\rho_i^{1+\eta}d\lambda=\int J_i^{-\eta}d\lambda_0
 \le\left(\int p_0J_i^{1-\Gamma}d\lambda_0\right)^t
 \left(\int p_0^{-t/(1-t)}d\lambda_0\right)^{1-t}.
$$

由于 $p_0\sim(1-x)^8$，只要 $0<\eta<2/27$，右侧就有统一界。于是密度有弱收敛子列，磁场在 $L^2$ 中弱紧。保留压强与二阶磁应力的测度极限

$$
 p_i\,d\lambda\rightharpoonup^*\mathsf P,\qquad
 (\mathbf B_i\otimes\mathbf B_i)d\lambda\rightharpoonup^*\mathsf M .
$$

同时保留初始标签 $a_0$ 与空间位置的联合分布，即 $(X_i,a_0)$ 对 $d\lambda_0$ 和 $F_i\mathbf B_0\,d\lambda_0$ 的两种推前。后一向量测度的全变差由 $\int|\mathbf B_i|d\lambda$ 控制。紧周期柱包括侧壁，故这些测度均能在同一子列上取弱星极限。

取最小化序列，在**由真实理想映射生成的这些联合极限**中，

$$
 w_*=\frac{1}{\Gamma-1}\int d\mathsf P
       +\frac12\int\operatorname{tr}(d\mathsf M).
$$

对任意固定的保壁微分同胚 $Y$ 后复合，能量变为

$$
 \frac{1}{\Gamma-1}\int(\det\nabla Y)^{1-\Gamma}d\mathsf P+
 \frac12\int\frac{(\nabla Y)^T\nabla Y}{\det\nabla Y}:d\mathsf M.
$$

光滑系数使这个表达式对上述收敛连续。每个后复合仍是容许序列，故其极限势能不能低于 $w_*$。对 $Y$ 在恒等处求导给出全域弱力平衡

$$
 \int\nabla\xi:d\mathsf M
 -\int(\nabla\cdot\xi)
 \left(d\mathsf P+\tfrac12\operatorname{tr}(d\mathsf M)\right)=0,
$$

以及对每个固定光滑后复合扰动的二阶非负。这是一条存在性结论，未给出求解整个可达闭包的可计算判据。特别地，$\mathsf M-\bar{\mathbf B}\otimes\bar{\mathbf B}\,d\lambda$ 可含额外磁应力，压力也未必等于平均密度与平均熵代入状态方程所得的值。不能直接给平均场画一张嵌套磁面图并称为原问题的基态。
