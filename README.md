<div align="center">

# DualWeld-Opt

**ABB 异构双臂 12-DOF 闭链协同激光焊接轨迹优化与 MultiMove 仿真系统**
`IRB 2600-20/1.65`（持件翻转）× `IRB 1600-10/1.45`（45° 光纤激光焊）· OmniCore RW 8.3.1

**简体中文** | [English](./README.en.md)

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-2ea44f.svg)](https://github.com/soeasy13142/dualweld-opt/releases/tag/v1.0.0)
[![CI](https://github.com/soeasy13142/dualweld-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/soeasy13142/dualweld-opt/actions/workflows/ci.yml)
[![ABB RobotStudio 2026](https://img.shields.io/badge/ABB%20RobotStudio-2026.4.1-E30613)](./docs/robotstudio-multimove-guide.md)
[![OmniCore MultiMove](https://img.shields.io/badge/OmniCore-RW%208.3.1%20MultiMove-0052CC)](./artifacts/rs_export/)
[![Live VC](https://img.shields.io/badge/Live%20VC-0%20Errors%20%7C%201%2C479%20SyncMoves-16A34A)](./artifacts/vc_verification/vc_timing.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

<br />

<img src="./artifacts/vc_verification/hero_case2_multimove.gif" alt="ABB RobotStudio 2026 双臂协同焊接实机演示" width="90%" />

<sub><strong>ABB RobotStudio 2026 实机仿真（Case-2 45° 斜交马鞍管）</strong>：左臂 <code>IRB 2600</code> 空中连续翻转工件 360°，右臂 <code>IRB 1600</code> 保持 PA 平焊姿态同步跟焊（实测整周期 <code>9.640 s</code>，<code>0 Errors</code>）。<br />
<a href="https://soeasy13142.github.io/dualweld-opt/artifacts/viz/case2_oblique_saddle45_ours_3d.html">在线打开交互式 3D 协同动画（GitHub Pages）</a> · <a href="./artifacts/vc_verification/hero_case2_multimove.mp4">下载高清 MP4 原片</a></sub>

</div>

---

## 项目简介

焊接 360° 空间马鞍管或大起伏曲面时，单台 6 轴机器人面对固定工件，熔池法向偏离竖直方向会超过 60°，容易流淌甚至自碰。

本项目做了一套纯确定性算法的**异构双臂 12 轴协同规划与 ABB 离线编程系统**：直接读入 3D `.stl`/`.obj` 焊件自动提取相贯焊缝，规划双臂无碰撞、保平焊（PA 重力偏差 `≤ 10°`）、防光纤线缆缠绕的 12 轴连续轨迹，再用 12 轴耦合 TOPP-RA 计算高速激光焊时间最优节拍，最终编译为 **ABB OmniCore RW 8.3.1 MultiMove** 双任务 RAPID 代码并在 RobotStudio 2026 虚拟控制器上实机跑通。

### 核心实测指标

| 验证项 | 实测结果 | 证据文件 |
| --- | --- | --- |
| **真机运动学标定（20 点 `CalcRobT`）** | `ROB_1` 最大误差 **`0.0175 mm / 0.0012°`**，`ROB_2` 最大误差 **`0.0170 mm / 0.0016°`** | [`calibration_report.json`](./artifacts/vc_verification/calibration_report.json) |
| **4 算例 MultiMove 连续实机跑通** | 累计 **`1,479` 条同步 `MoveL \ID \T`** 指令，全程 **`0 Error / 0 Warning`**，双机时钟一致 | [`vc_timing.json`](./artifacts/vc_verification/vc_timing.json) |
| **真机节拍一致性（120 mm/s 激光焊）** | 4 类焊件实测 `9.71 / 9.64 / 14.38 / 25.04 s`；扣除固定段末队列刷新后纯焊缝净误差 **`+3.3% ~ +5.0%`** | [`fig4_vc_timing_validation.png`](./artifacts/benchmark/fig4_vc_timing_validation.png) |
| **多算法消融对比（5 方法 × 4 焊件）** | 本方案 **4/4 全部无碰撞通过**（单臂/局部 CLIK 为 0/4），相比阶段一 DP 基线真机提速 **`15.0% ~ 30.0%`** | [`ablation_table.md`](./artifacts/benchmark/ablation_table.md) |
| **离线自动化测试** | 几何求交、8 分支解析 IK、连续扫掠碰撞、优化、TOPP-RA 与 RAPID 编译 **`53 / 53 PASSED`**（`-W error`） | [`tests/`](./tests/) |

---

## 机械臂动作演示

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/hero_case2_closeup.gif" alt="Case-2 45度斜交马鞍管对角特写" />
      <br /><sub><strong>1. Case-2 对角近景实录</strong>（<a href="./artifacts/vc_verification/hero_case2_closeup.mp4">MP4</a>）：360° 连续翻管，铜嘴红激光始终锁定马鞍相贯缝</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/case4_rib_avoidance.gif" alt="Case-4 跨95mm加强筋双焊缝实机演示" />
      <br /><sub><strong>2. Case-4 跨 95 mm 加强筋双焊缝实录</strong>（<a href="./artifacts/vc_verification/case4_rib_avoidance.mp4">MP4</a>）：焊完左侧管口后，12 轴 Bi-RRT 绕越橙色高筋切入右侧筋板</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/four_cases_comparison.gif" alt="4类工业焊件同屏对比动图" />
      <br /><sub><strong>3. 四类复杂焊件同屏对比</strong>（<a href="./artifacts/vc_verification/four_cases_comparison.mp4">MP4</a>）：正交管 / 45° 斜交管 / 弯曲歧管 / 加强筋双焊缝</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/hero_case2_weld_closeup.png" alt="45度马鞍缝激光焦点特写" />
      <br /><sub><strong>4. 实机焊缝焦点特写</strong>：140 mm 离焦光束垂直命中 45° 相贯线，零干涉、零穿模</sub>
    </td>
  </tr>
</table>

<details>
<summary>展开查看 Case-2 全周期 2×4 关键帧分镜与对角全局高清图</summary>
<br />
<p align="center">
  <img src="./artifacts/vc_verification/hero_case2_storyboard.png" alt="Case-2 2x4关键帧分镜" width="96%" />
</p>
<p align="center">
  <img src="./artifacts/vc_verification/hero_case2_diagonal.png" alt="Case-2 对角全局高清图" width="84%" />
</p>
</details>

### ABB RobotStudio 2026 真实软件运行截图

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/rs2026_cell_ui.png" alt="RobotStudio 2026 双机仿真工作站主界面" />
      <br /><sub><strong>RobotStudio 2026 工作站主界面</strong>：左侧双机/夹具/焊件树，中间双臂协同焊接实时画面，底部 <code>Controller1</code> 自动运行绿灯与 0 报错日志</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/rs2026_rapid_editor_ui.png" alt="RobotStudio 2026 RAPID 双任务编辑器与零报错检查" />
      <br /><sub><strong>RAPID 双任务代码与语法检查</strong>：左侧 <code>T_ROB1 / T_ROB2</code> 任务树，中间 <code>SyncMoveOn + \ID + \T + wobj_part_rob1</code> 代码，底部双任务检查均为「无错误」</sub>
    </td>
  </tr>
</table>

---

## 程序设计与真机联调问题复盘

### 1. 系统数据流

```mermaid
flowchart LR
    STL["3D .stl/.obj 焊件"] --> Geo["BVH + Möller 求交\nBishop 无翻转标架"]
    Geo --> Plan["Stage I 全局 64 分支 DP\n+ Stage II C2 准周期优化\n+ 12-DOF Bi-RRT 避障"]
    Plan --> TOPP["12 轴耦合 TOPP-RA\n节拍规划与瓶颈归因"]
    TOPP --> RAPID["OmniCore MultiMove 编译器\nT_ROB1 + T_ROB2 (.mod)"]
    RAPID --> RS["RobotStudio 2026\n虚拟控制器实机运行"]
```

### 2. ABB MultiMove 双任务同步写法（实机运行片段）

`T_ROB1` 在共享任务系 `wobj0` 下翻转工件；`T_ROB2` 使用挂接在 `ROB_1` 法兰上的协调工件坐标系 `wobj_part_rob1` 跟焊。双任务用 `WaitSyncTask` 对齐起点后进入 `SyncMoveOn`，每步通过配对 `\ID` 与 TOPP-RA 算出的精确耗时 `\T` 保持毫秒级同步：

```rapid
! ---- T_ROB1（IRB 2600 持件臂，Module1.mod）----
WaitSyncTask sync_st_c0_s1, task_list;
SyncMoveOn sync_on_c0_s1, task_list;
MoveL p1_00018\ID:=27, v_c0_s1\T:=0.0315, z_c0_s1, tGripper\WObj:=wobj0;
...
MoveL p1_00177\ID:=186, v_c0_s1\T:=0.0398, fine, tGripper\WObj:=wobj0;
SyncMoveOff sync_of_c0_s1;

! ---- T_ROB2（IRB 1600 激光焊臂，Module1.mod）----
PERS wobjdata wobj_part_rob1 := [FALSE, FALSE, "ROB_1", [[0,0,0],[1,0,0,0]], [[0,0,0],[1,0,0,0]]];
WaitSyncTask sync_st_c0_s1, task_list;
SyncMoveOn sync_on_c0_s1, task_list;
SetLaserPower TRUE;
MoveL p2_00018\ID:=27, v_c0_s1\T:=0.0315, z_c0_s1, tLaserHead\WObj:=wobj_part_rob1;
...
MoveL p2_00177\ID:=186, v_c0_s1\T:=0.0398, fine, tLaserHead\WObj:=wobj_part_rob1;
SetLaserPower FALSE;
SyncMoveOff sync_of_c0_s1;
```

### 3. 编写程序与真机调试遇到的 8 个典型问题

| 遇到的问题 | 排查与解决办法 | 实测结果 |
| --- | --- | --- |
| **1. MultiMove `wobj0` 坐标系偏移** | RobotStudio「从布局建系统」会把双机共享任务原点放到先导入的 `ROB_2` 基座，直接用世界坐标发给 `T_ROB1` 会跑偏。导出时加 `--task-frame rob2_base` 统一转换，`T_ROB2` 的 `wobj_part_rob1` 坐标保持不变。 | 20 点实机标定最大误差压至 `0.0175 mm / 0.0016°` |
| **2. 360° 连续焊容易把激光头线缆拧死** | 激光头带铠装光纤和保护气管，`ROB_2` 6 轴不能超 `±165°`。规划时把 `ROB_2` J6 硬锁在 `±165°`，给闭合角度加周期样条 + 绕数项 `2πks`，迫使整周 360° 翻转自动分配给带旋转接头的 `ROB_1`。 | 4 算例全程零缠绕，焊完同步退绕回零 |
| **3. 120 mm/s 过弯报 `50024` 且重臂掉速** | 45° 马鞍拐点曲率大，重载 `ROB_1` 加速度先饱和，短步距还会触发 `50024 Corner path failure`。改用 12 轴耦合 TOPP-RA 直接输出每步 `\T`，并把转弯区严格限制在 `≤ 0.35 × 最小步长`、段末强制 `fine`。 | 4 算例 1,479 步零报错，相比保守缩放提速 15%–30% |
| **4. 真机节拍比离线算出来的慢 10%–17%** | 逐段对表并查控制器 `MOC.cfg`，定位到 `-std_servo_queue_time = 0.1935 s`：每次 `SyncMoveOff` 停在 `fine` 都会固定清空伺服队列，加上 `4 ms` 插补周期向上取整。 | 扣除固定段末队列刷新后，纯焊缝段净误差仅 `+3.3% ~ +5.0%` |
| **5. 64 种 ABB 构型中途翻肘与腕部奇异** | 局部逆解在 $q_5 \to 0$ 附近容易切构型分支导致剧烈甩臂。改为先在 64 组 `confdata` 上做全局 DP 锁定连续构型（约束 `|q5| ≥ 5°`），再用 L-BFGS-B 做 $C^2$ 样条平滑。 | 全程零构型跳变，Case-2 Jerk 下降 `32.4%` |
| **6. 跨 95 mm 加强筋空移路点中间擦碰** | 只检离散路点会漏掉段中扫掠穿模。两道焊缝间改用 12 轴 Bi-RRT-Connect 规划避障路径，并在验收环节按 `≤ 1.5° / 3 mm` 加密做连续扫掠碰撞检测。 | Case-4 最小净空 `5.17 mm`，真机跃筋零碰撞 |
| **7. 缺 `WorldZones` 选件编译报错与异常锁死** | 控制器配了 SafeMove 但没勾 `3108-1 WorldZones`，`WZ*` 指令直接报错；另外 `SyncMoveOn` 异常块里不能写 `TRYNEXT`。编译器加 `--no-wz` 选项，双任务 `ERROR` 统一关光 + `StopMove` + `ClearPath` + `Stop \AllMoveTasks`。 | 语法检查 0 报错，异常停机安全可靠 |
| **8. RobotStudio 2026 抓不到 `TPWrite` 日志** | `TPWrite` 只打印在虚拟示教器里，外部接口读不到；3,500 行大文件在线推送也容易超时。在锁步块外加 `Open "HOME:"` 写本地日志文件，大模块直接通过 `Load Module` 加载。 | 零计时抖动，稳定回填 4 算例实测数据 |

---

## 动力学瓶颈与真机验证图表

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/benchmark/fig3_coupled_toppra_bottleneck.png" alt="12轴耦合TOPP-RA相平面与瓶颈切换" />
      <br /><sub><strong>12 轴耦合 TOPP-RA 瓶颈切换</strong>：120 mm/s 下平直段由激光恒速主导（39.4%），马鞍尖峰处重载 <code>ROB_1</code> 饱和接管（60.6%）</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/benchmark/fig4_vc_timing_validation.png" alt="OmniCore真机节拍一致性验证" />
      <br /><sub><strong>OmniCore RW 8.3.1 真机节拍对标</strong>：4 类算例实测提速 15%–30%，扣除固定段末伺服队列后落入 ±5% 验证带</sub>
    </td>
  </tr>
</table>

<details>
<summary>展开查看完整 5 方法 × 4 焊件消融对比表与图 1 / 图 2</summary>
<br />

- 完整 20 组消融数据表见 [`artifacts/benchmark/ablation_table.md`](./artifacts/benchmark/ablation_table.md)
- 4 类焊件真机节拍明细：
  - `Case-1 正交鞍形管`：离线 `8.610 s` → 真机 **`9.708 s`**（净误差 `+3.8%`，较 B3 快 `20.7%`）
  - `Case-2 45° 斜交马鞍管`：离线 `8.399 s` → 真机 **`9.640 s`**（净误差 `+4.2%`，较 B3 快 `19.7%`）
  - `Case-3 汽车弯曲歧管`：离线 `13.101 s` → 真机 **`14.380 s`**（净误差 `+3.3%`，较 B3 快 `30.0%`）
  - `Case-4 加强筋双焊缝`：离线 `21.366 s` → 真机 **`25.044 s`**（净误差 `+5.0%`，较 B3 快 `15.0%`）

<table>
  <tr>
    <td width="50%"><img src="./artifacts/benchmark/fig1_ablation_overview.png" alt="5种方法消融总览" /></td>
    <td width="50%"><img src="./artifacts/benchmark/fig2_stage1_vs_stage2_smoothness.png" alt="阶段一与阶段二平滑性对比" /></td>
  </tr>
</table>

</details>

---

## 快速离线复现（无需安装 RobotStudio）

仅需安装 [`uv`](https://docs.astral.sh/uv/)（Python `3.12`）：

```bash
# 1. 安装依赖并运行全部 53 项离线测试
uv sync --python 3.12
uv run --python 3.12 pytest

# 2. 规划外部任意双件 .stl/.obj 装配体，或生成 Case-2 交互式 3D 动画 HTML
uv run --python 3.12 dualweld-opt viz --case case2_oblique_saddle45 --method ours --out out/case2_3d.html
uv run --python 3.12 dualweld-opt plan --stl part_a.stl part_b.stl --speed 120 --out out/custom_plan

# 3. 导出 ABB OmniCore MultiMove RAPID（含 20 点标定与 4 算例批测）
uv run --python 3.12 dualweld-opt export-rs --case case2_oblique_saddle45 --batch --no-wz --task-frame rob2_base --out artifacts/rs_export
```

---

## 目录导航与延伸文档

| 路径 | 内容说明 |
| --- | --- |
| [`src/dualweld_opt/`](./src/dualweld_opt/) | 核心源码：`geometry/`（求交与标架）、`kinematics/`（8 分支 IK）、`collision/`、`planner/`（DP/优化/Bi-RRT）、`toppra/`、`rapid/` |
| [`configs/cell_default.yaml`](./configs/cell_default.yaml) | `IRB 2600` + `IRB 1600` 运动学、关节/速度/加速度限值、夹具与 45° 激光头参数 |
| [`artifacts/vc_verification/`](./artifacts/vc_verification/) | RobotStudio 2026 真机标定报告、批测日志、4 组 GIF/MP4 演示与高清截图 |
| [`artifacts/rs_export/`](./artifacts/rs_export/) | 可直接加载到 OmniCore 虚拟控制器的单案例 / 批测 / 标定 RAPID `.mod` 与 STL 网格 |
| [`docs/math-formulation.md`](./docs/math-formulation.md) | 完整数学推导（Möller 求交、Pieper 8 分支 IK、准周期样条梯度、耦合 TOPP-RA） |
| [`docs/robotstudio-multimove-guide.md`](./docs/robotstudio-multimove-guide.md) | ABB RobotStudio 2026 + OmniCore RW 8.3.1 建站、标定、加载与实测操作手册 |

> <sub>说明：本项目规划与求解内核 100% 为确定性数值算法（无 LLM 依赖）；在 RobotStudio 2026 桌面端执行 3D 装配、标定与仿真取证时配合了官方内置 MCP 接口实现自动化联调。</sub>

## 许可证

本项目采用 [MIT License](./LICENSE) 开源。
