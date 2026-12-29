# Screw Pinch RRM

**能量降低了多少，离稳定平衡还有多远？** 本仓库用连续磁通管重排与弛豫（restacking–relaxation method，RRM）研究周期直柱内的交换模。圆壁固定，流体逐元绝热，磁场按理想 MHD 冻结关系更新。主要算例采用带有 $q=2$ 闭合磁力线区和外部磁剪切的 M3D-C1 平衡剖面。

**从 [研究交接文档 HANDOFF.md](HANDOFF.md) 开始。** 文档给出变分问题、两种重排、数值基线、理论假设和下一步实验。主分支在一个轴向周期内累计释放 **187.632656 J**，约占初始势能的 **0.0011001%**。第 22 轮仍有非零剩余力和负曲率方向，稳定基态与精确可用能尚未确定。

## 复算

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

| 研究问题 | 入口 |
|---|---|
| 如何观察初态、三维起点、第 14 和 22 轮的物质磁面？ | [四阶段三维交互图](output/m3d_c1_talk/viewer.html) · [能量表](output/m3d_c1_talk/data/energy_summary.csv) · [逐子步记录](output/m3d_c1_talk/data/energy_iterations.csv) |
| 为什么选择双叶起点？如何验证初态和谱？ | [初态双重求解](constant_pitch/m3_audit.py) · [线性谱](constant_pitch/m3_linear.md) · [三维几何](zero_work_3d/C.md) |
| 如何在固定场下移动闭合磁通管？ | [重排与弛豫](zero_work_3d/continuous_rrm/README.md) · [两条路径与压强切片](zero_work_3d/continuous_rrm/surfaces.html) |
| 如何利用能量曲率选择后八轮方向？ | [算法及审计](zero_work_3d/continuous_rrm/stability/driven/README.md) · [逐步位移图](zero_work_3d/continuous_rrm/stability/driven/feedback.html) |
| 还有多少固定场重排空间？ | [排序余量](output/rrm_sorting_gap/README.md) · [固定壁能量界](zero_work_3d/bounds.md) |
| 可否推广到离轴环带，是否存在稳定性障碍？ | [环带算例](zero_work_3d/continuous_rrm/annulus/README.md) · [稳定性探针](zero_work_3d/continuous_rrm/stability/README.md) · [条件性推导](zero_work_3d/proof.md) |

## 数据与许可

本仓库提供 Case B 连续理想映射的研究代码、几何系数、动作序列、参考结果和离线可视化，另含恒螺距的理论讨论及离轴测试。初始剖面直接写在代码中。公开数据为该变分模型的计算结果，不包含论文原件、私人笔记本、原始模拟输出或本机环境。更改初态后需要重新求解平衡与三维起点。

代码及随附材料按 [MIT 许可证](LICENSE) 开源。使用结果时请注明仓库、提交版本、所选算例和路径。
