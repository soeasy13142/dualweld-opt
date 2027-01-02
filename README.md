# dual-arm-laser-welding

![ABB RobotStudio](https://img.shields.io/badge/ABB-RobotStudio%202026%20%7C%20MultiMove-334155?style=flat-square)
[![CI](https://github.com/soeasy13142/dual-arm-laser-welding/actions/workflows/ci.yml/badge.svg)](https://github.com/soeasy13142/dual-arm-laser-welding/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/License-MIT-475569?style=flat-square)

**简体中文** · [English](README.en.md)

面向复杂空间马鞍焊缝的 **异构双臂 12-DOF 激光焊接轨迹优化与 ABB MultiMove 离线编程系统**（持件臂 `IRB 2600` × 45° 光纤激光焊臂 `IRB 1600`）。纯确定性数值算法自动提取 3D 网格相贯焊缝、求解防缠绕/保平焊/无碰撞 12 轴轨迹并编译为 OmniCore RW 8.3.1 双任务 RAPID，在 RobotStudio 2026 虚拟控制器上实机跑通。

![ABB RobotStudio 2026 双臂协同焊接实机演示](artifacts/vc_verification/hero_case2_multimove.gif)
<sub><b>Case-2 45° 斜交马鞍管实机仿真</b>：左臂空中连续翻转 360°，右臂保持 PA 平焊同步跟焊 · <a href="https://soeasy13142.github.io/dual-arm-laser-welding/artifacts/viz/case2_oblique_saddle45_ours_3d.html">在线交互式 3D 动画（GitHub Pages）</a></sub>

## 核心验证指标

| 验证项 | 实机 / 离线结果 | 证据 |
| :--- | :--- | :--- |
| **真机运动学标定（20 点）** | 双臂位置最大误差 **0.0175 mm**，姿态误差 **≤ 0.0016°** | [`calibration_report.json`](artifacts/vc_verification/calibration_report.json) |
| **4 类工业焊件连续实机** | 1,479 条同步 `MoveL \ID \T` 指令全程 **0 Error / 0 Warning** | [`vc_timing.json`](artifacts/vc_verification/vc_timing.json) |
| **耦合 TOPP-RA 节拍提速** | 相比单阶段 DP 基线真机提速 **15%–30%**，纯焊缝预测净误差 **≤ 5%** | [`ablation_table.md`](artifacts/benchmark/ablation_table.md) |
| **全流程离线回归** | 求交、8 分支解析 IK、连续扫掠碰撞、优化与 RAPID 编译 **53/53 通过** | [`tests/`](tests/) |

## 算法流水线与实机演示

```mermaid
flowchart LR
    STL[".stl / .obj 焊件"] --> Geo["BVH 求交 + Bishop 标架"]
    Geo --> Plan["64 构型全局 DP + C2 平滑\n+ 12-DOF Bi-RRT 避障"]
    Plan --> TOPP["12 轴耦合 TOPP-RA\n节拍规划"]
    TOPP --> RAPID["MultiMove 编译器\nT_ROB1 + T_ROB2 (.mod)"]
    RAPID --> RS["RobotStudio 2026\n虚拟控制器实机验证"]
```

<table>
  <tr>
    <td width="50%" align="center">
      <img src="artifacts/vc_verification/case4_rib_avoidance.gif" width="100%" alt="Case-4 跨 95mm 加强筋双焊缝实机演示" /><br />
      <sub><b>跨 95 mm 加强筋双焊缝</b> · 12 轴 Bi-RRT 跃筋避障 + 连续扫掠碰撞验真</sub>
    </td>
    <td width="50%" align="center">
      <img src="artifacts/vc_verification/rs2026_cell_ui.png" width="100%" alt="RobotStudio 2026 双机工作站主界面" /><br />
      <sub><b>RobotStudio 2026 实机界面</b> · OmniCore 虚拟控制器自动运行与 0 报错日志</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="artifacts/benchmark/fig3_coupled_toppra_bottleneck.png" width="100%" alt="12 轴耦合 TOPP-RA 动力学瓶颈切换" /><br />
      <sub><b>动力学瓶颈归因</b> · 平直段激光恒速主导，马鞍拐点由重载持件臂饱和接管</sub>
    </td>
    <td width="50%" align="center">
      <img src="artifacts/benchmark/fig4_vc_timing_validation.png" width="100%" alt="OmniCore 真机节拍一致性验证" /><br />
      <sub><b>真机节拍对标</b> · 4 类焊件提速 15%–30%，扣除固定段末队列刷新后落入 ±5% 带</sub>
    </td>
  </tr>
</table>

## ABB MultiMove 同步机制与真机踩坑

`T_ROB1` 在任务系翻转工件，`T_ROB2` 挂载于 `ROB_1` 法兰协调工件系 `wobj_part_rob1` 跟焊，通过配对 `\ID` 与 TOPP-RA 输出的精确耗时 `\T` 锁步运行：

```rapid
! T_ROB1（持件臂）与 T_ROB2（激光焊臂）双任务同步节选
WaitSyncTask sync_st_c0_s1, task_list;
SyncMoveOn sync_on_c0_s1, task_list;
MoveL p2_00018\ID:=27, v_c0_s1\T:=0.0315, z_c0_s1, tLaserHead\WObj:=wobj_part_rob1;
SyncMoveOff sync_of_c0_s1;
```

真实联调 RobotStudio 2026 解决的 5 个关键工程问题（完整 8 项复盘见 [`docs/live-vc-debugging-notes.md`](docs/live-vc-debugging-notes.md)）：

| 真机问题 | 定位与解法 |
| :--- | :--- |
| **MultiMove `wobj0` 原点偏移** | 从布局建站时共享原点落在先导入的 `ROB_2` 基座 → 导出增加 `--task-frame rob2_base` 统一变换，将 20 点标定压至 0.017 mm |
| **360° 连续焊拧死激光光纤** | 硬锁 `ROB_2` 6 轴在 `±165°`，给闭合焊缝引入周期样条与绕数项，迫使整周翻转全部分配给带旋转接头的持件臂 |
| **过弯报 `50024` 与重载臂掉速** | 改用 12 轴耦合 TOPP-RA 直接输出 `\T`，并将转弯区限制在 `≤ 0.35×` 最小步长、段末强制 `fine`，1,479 步零报错 |
| **真机比离线慢 10%–17%** | 查控制器 `MOC.cfg` 定位 `0.1935 s` 固定伺服队列刷新与 4 ms 插补取整，扣除段末清空后纯焊缝净误差收至 ±5% |
| **构型翻肘与跨筋扫掠穿模** | 全局 64 构型 DP 锁定连续解（避开腕部奇异）+ 12 轴 Bi-RRT 避障，并用加密扫掠碰撞检测拦截段中擦碰 |

## 离线复现（无需安装 RobotStudio）

仅需 [`uv`](https://docs.astral.sh/uv/)（Python 3.12）：

```bash
uv sync --python 3.12
uv run --python 3.12 pytest                                                                    # 运行全部 53 项离线测试
uv run --python 3.12 dualweld-opt viz --case case2_oblique_saddle45 --method ours --out out/case2_3d.html
uv run --python 3.12 dualweld-opt export-rs --case case2_oblique_saddle45 --batch --no-wz --task-frame rob2_base --out artifacts/rs_export
```

## 仓库导航与许可

| 路径 | 内容 |
| :--- | :--- |
| [`src/dualweld_opt/`](src/dualweld_opt/) | 求交、8 分支解析 IK、连续碰撞、全局 DP / 样条平滑 / Bi-RRT、耦合 TOPP-RA 与 RAPID 编译器 |
| [`artifacts/vc_verification/`](artifacts/vc_verification/) & [`rs_export/`](artifacts/rs_export/) | RobotStudio 2026 标定报告、4 算例动图/原片与可直接加载的 `.mod` 导出包 |
| [`docs/math-formulation.md`](docs/math-formulation.md) | 完整数学推导（Möller 求交、Pieper IK、准周期样条梯度与耦合 TOPP-RA） |
| [`docs/robotstudio-multimove-guide.md`](docs/robotstudio-multimove-guide.md) & [`live-vc-debugging-notes.md`](docs/live-vc-debugging-notes.md) | OmniCore MultiMove 建站标定手册与 8 项真机联调排坑全记录 |

> 基于 [MIT License](LICENSE) 开源 · 求解内核 100% 为确定性数值算法；RobotStudio 桌面端建站与取证阶段配合了官方内置 MCP 辅助联调。
