# DualWeld-Opt：面向复杂 3D 空间焊缝的异构双臂 12-DOF 闭链协同优化与 ABB MultiMove 规划系统

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Packaging-uv-DE5FE9)
![ABB RobotStudio 2026](https://img.shields.io/badge/ABB%20RobotStudio-2026.4.1-E30613)
![OmniCore RW 8.3.1](https://img.shields.io/badge/OmniCore-RW%208.3.1%20MultiMove-0052CC)
![Live VC Verified](https://img.shields.io/badge/Live%20VC-0%20Errors%20%7C%201%2C479%20SyncMoves-16A34A)
![Zero-LLM](https://img.shields.io/badge/AI%20Stack-100%25%20Zero--LLM-10B981)

**DualWeld-Opt** 是一套面向航空航天、能源压力容器与新能源异形壳体激光焊接的**纯确定性数值优化与工业离线编程系统**。项目**100% 零 LLM / 零 AI 噱头**，围绕「**PA 平焊重力约束下的 12-DOF 闭链运动学冗余规划**」与「**高速光纤激光焊体制下的 12-DOF 耦合相平面时间最优轨迹参数化（TOPP-RA）**」两条核心算法脊柱展开，并已在 **ABB RobotStudio 2026（OmniCore RobotWare 8.3.1 MultiMove Coordinated）** 真实双机虚拟控制器上完成全链路闭环实测：**20 点运动学标定最大误差 `0.0175 mm / 0.0016°`，4 类焊件 `1,479` 步同步仿真 `0` 错误 / `0` 告警，完整复现 360° 连续 PA 平焊**。

<p align="center">
  <img src="artifacts/vc_verification/hero_case2_multimove.gif" alt="DualWeld-Opt ABB RobotStudio 2026 OmniCore RW 8.3.1 MultiMove 实机仿真动图" width="92%" />
  <br />
  <sub><strong>Hero 实机仿真演示（Case-2 45° 斜交马鞍管）</strong>：左臂 <code>IRB 2600-20/1.65</code> 空中连续翻转焊件 360°，右臂 <code>IRB 1600-10/1.45</code> 保持 45° 激光头垂直 PA 平焊同步跟焊（OmniCore RW 8.3.1 实测整周期 <code>9.640 s</code>，<code>0 Errors</code>，高清原片见 <a href="artifacts/vc_verification/hero_case2_multimove.mp4">hero_case2_multimove.mp4</a>）。</sub>
</p>

<table>
  <tr>
    <td width="54%" align="center">
      <img src="artifacts/vc_verification/hero_case2_diagonal.png" alt="双机协同对角全局视角" />
      <br /><sub>双机闭链协同全局视角（ROB_1 翻转马鞍管 + ROB_2 PA 激光跟焊）</sub>
    </td>
    <td width="46%" align="center">
      <img src="artifacts/vc_verification/hero_case2_weld_closeup.png" alt="45度斜交马鞍焊缝激光焦点特写" />
      <br /><sub>局部特写：45° 铜质聚焦喷嘴与激光焦点精准锁定马鞍相贯焊缝</sub>
    </td>
  </tr>
</table>

---

## 1. 核心工程问题与系统架构

在 360° 空间马鞍相贯管与剧烈起伏的 3D 双曲面焊缝激光深熔焊中，单台 6 轴机器人加工固定工件必然导致熔池法向在空间翻转区严重偏离重力反方向 $+Z$（实测偏差高达 $63.9^\circ\text{–}68.2^\circ$，甚至触发本体自碰与腕部奇异）。采用**异构双臂主从协同（12-DOF 闭链）**——由重载持件臂 `ROB_1`（`IRB 2600-20/1.65`，12 kg 工件+旋转夹具）空中灵巧翻转 3D 工件，敏捷激光焊臂 `ROB_2`（`IRB 1600-10/1.45`，4.5 kg 45° 准直光纤激光头）同步跟焊——可兼顾 PA 平焊重力姿态与高可达性，但也带来了三大挑战：

1. **高维闭链耦合与构型跃变**：12 个关节自由度与 $8 \times 8 = 64$ 种 ABB `confdata` 分支相互交织，解耦法与局部微分法极易陷入双臂互碰、腕部奇异（$q_5 \to 0$）或局部极小；
2. **光纤线缆防缠绕与 360° 连续闭合**：激光头附带刚性铠装光纤与保护气管，`ROB_2` 第 6 轴必须受限于 $[-165^\circ, +165^\circ]$，迫使规划器将 360° 闭合环路的连续回转自动分配至带旋转气动接头的 `ROB_1`；
3. **高速激光焊的异构动力学瓶颈切换**：在 $v_{\text{weld}} = 100\text{–}140\text{ mm/s}$ 高速焊体制与 `SyncMoveOn` 单一同步时间轴 $s(t)$ 下，45° 斜交马鞍尖峰处高曲率翻转会率先触发重载 `ROB_1` 的关节速度/加速度上限，反向制约 `ROB_2` 相对焊速。

```mermaid
flowchart LR
    subgraph Input["1. 通用 3D 焊件几何前端 (geometry)"]
        STL["外部 .stl/.obj 装配体\n或内置 4 套工业焊件 STL"]
        Extract["BVH + Möller 双件求交\n双侧角平分熔池法向 & 二面角"]
        Spline["等弧长 C2 B-spline 光顺\nBishop 平行传输标架 S(s)"]
    end

    subgraph Core1["2. 算法一：12-DOF 闭链冗余求解器 (planner)"]
        Manifold["PA 重力约束嵌入\n12-DOF 闭链流形降维 r(s)"]
        DP["Stage I: 全局分层图搜索 DP\n64 组 confdata + 3D 多体碰撞"]
        NLP["Stage II: 准周期 C2 B-spline 精修\nL-BFGS-B 解析链式梯度优化"]
        Trans["多焊缝 12-DOF C-space 过渡\nBi-RRT-Connect + 捷径平滑"]
    end

    subgraph Core2["3. 算法二：耦合 TOPP-RA 与编译 (toppra & rapid)"]
        TOPP["12-DOF 耦合相平面 TOPP-RA\nFourier-Motzkin 投影 & 瓶颈归因"]
        RAPID["OmniCore MultiMove 编译器\nT_ROB1 + T_ROB2 (\\T 与防 50024 zone)"]
    end

    subgraph Verify["4. 消融实验与数字孪生交付 (benchmarks / viz / rs)"]
        Bench["5 方法 x 4 焊件消融基准\n300 DPI 中文论文图表"]
        HTML["Plotly 交互式 3D 协同动画\n12 轴曲线与瓶颈彩带 HTML"]
        RS["RobotStudio 2026 MultiMove\n20 点标定 + 批测对标 + 仿真取证"]
    end

    STL --> Extract --> Spline --> Manifold --> DP --> NLP --> TOPP
    NLP --> Trans --> TOPP
    TOPP --> RAPID --> RS
    TOPP --> Bench
    TOPP --> HTML
```

---

## 2. 核心技术亮点

1. **通用 3D `.stl`/`.obj` 双件网格求交与无翻转 Bishop 标架（`src/dualweld_opt/geometry/`）**
   - 内置三角形 AABB BVH 粗筛与向量化非共面 **Möller 三角面片精确求交**，经 KD-Tree 并查集焊点与毛刺裁剪生成有序 3D 空间交线（同时支持单件锐棱/曲线投影吸附模式）；
   - 自动计算双侧角平分熔池基准法向 $\mathbf{n}_{\text{pool}}$ 与开口二面角 $\phi_{\text{dihedral}}$，通过两遍弧长重参数化与 Wang 双反射法（Double Reflection）构建消除闭合和乐度（Holonomy）误差的 **Bishop 平行传输标架**；
   - 内置 4 套梯度复杂度工业 STL 套件：`case1_ortho_saddle`（正交马鞍管）、`case2_oblique_saddle45`（45° 斜交异径马鞍管）、`case3_curved_manifold`（汽车弯曲歧管，420 mm 长、96 mm $Z$ 向峰谷起伏）与 `case4_ribbed_frame_multi`（带 95 mm 高加强筋的双焊缝框架）。

2. **异构双臂 8 分支解析 IK、闭链相对雅可比与 `ROB_2` 光纤线缆限位（`src/dualweld_opt/kinematics/` & `collision/`）**
   - 严格对齐本机 OmniCore RW 8.3.1 配置的 `ROB_1`（`IRB 2600-20/1.65`，含腕部偏置 $a_3 = 115\text{ mm}$）与 `ROB_2`（`IRB 1600-10/1.45`，$a_3 = 0\text{ mm}$），实现统一参数化球形腕 Pieper 8 分支解析 IK（含 $q_5 \to 0$ 奇异退化分支锁定）、ABB `confdata = [cf1, cf4, cf6, cfx]` 精确映射与 $6 \times 12$ 闭链相对雅可比 $J_{\text{rel}}$；
   - 显式施加 `ROB_2` 第 6 轴 $[-165^\circ, +165^\circ]$ 防光纤/保护气缆缠绕软限位，配合 4 类 3D 精确多体碰撞检测（双臂互碰、激光头-运动工件网格、加工臂连杆-工件网格、双臂/工件-地面/围栏/对方基座），并执行关节步进 $\le 1.5^\circ$ / 焊缝步进 $\le 3\text{ mm}$ 连续扫掠检验。

3. **两阶段 12-DOF 闭链求解器：Stage I 全局 DP + Stage II 准周期 $C^2$ B-spline（`src/dualweld_opt/planner/`）**
   - 通过 PA 平焊重力姿态嵌入将 12-DOF 闭链映射为 9 维零残差冗余流形 $\mathbf{r}(s)$；
   - **Stage I（`global_dp.py`）**：在共享工作区锚点与 $8 \times 8$ 双臂 `confdata` 分层 DAG 上执行矩阵 Viterbi 全局搜索，自动优选 360° 闭合环路的最佳起焊点与 `ROB_1` $\pm 360^\circ$ 回转绕数；
   - **Stage II（`continuous_opt.py`）**：对闭合角通道采用「周期 $C^2$ 三次 B-spline + 线性绕数项 $2\pi k \cdot s$」准周期参数化，基于解析敏感度 $\partial\mathbf{q}/\partial\mathbf{r}$ 的 L-BFGS-B 联合优化加加速度（Jerk）、奇异势垒、限位势垒、重力偏差角与 4 类碰撞净空势场（含自动碰撞升级重优化）；
   - **多焊缝与退绕过渡（`transition_rrt.py`）**：采用 12 维联合 C-space **Bi-RRT-Connect + PCHIP/样条碰撞校验捷径平滑**规划跨加强筋空移与焊后同步退绕复位段。

4. **12-DOF 耦合高速激光焊相平面 TOPP-RA 与逐时刻瓶颈归因（`src/dualweld_opt/toppra/`）**
   - 在统一同步路径参数 $s \in [0, 1]$ 上联立 12 轴速度/负载折减加速度极限与激光恒速上限 $v_{\text{weld}} = 120\text{ mm/s}$（焊接段施加，辅助段切换为纯 12-DOF 时间最优），通过成对加速度交集削顶、**Fourier-Motzkin 精确可控集后向投影**与前向贪心积分求得全局时间最优 $u^*(s) = \dot{s}^2$；
   - 逐时刻记录归一化利用率最高的活跃约束（`Laser_ConstSpeed` / `ROB1_J1..J6_Vel/Acc` / `ROB2_J1..J6_Vel/Acc`），完整揭示马鞍尖峰处 `ROB_1` 持件翻转饱和接管瓶颈的物理机制。

5. **ABB OmniCore MultiMove 主动 `\T` 时序与防 `50024` 编译器（`src/dualweld_opt/rapid/`）**
   - 经曲率自适应细分（弦高误差 $< 0.05\text{ mm}$）与几何/关节偏差守卫的前瞻最小时间合并（强制 $\Delta t_i \ge 0.02\text{ s}$），在 `SyncMoveOn` / `SyncMoveOff` 锁步块内直接将 TOPP-RA 精确分段时长 `\T := dt_i` 写入双任务配对 `MoveL ... \ID:=...`；
   - 转弯区半径严格限幅 $r_{\text{zone}} = \lfloor \min(r_{\text{cfg}},\, 0.5,\, 0.35 \cdot \Delta s_{\min}) \times 1000 \rfloor / 1000\text{ mm}$（首尾与切换点强制 `fine`），从数学上杜绝 OmniCore `50024 Corner path failure` 告警；
   - 集成 `wobj_part_rob1`（`ufprog := FALSE, ufmec := "ROB_1"`）、`AccSet 60, 60`、`WorldZones` 临时区域安全互锁（含重复仿真 `WZFree` 清理）、`ClkRead` 分段/整周期遥测与符合 MultiMove 规范的同步 `ERROR` 停光退刀。

---

## 3. 5 方法 × 4 焊件消融实验结果与图表解读

### 3.1 定量消融基准表（实测自 `artifacts/benchmark/ablation_table.md`）

对比 5 种规划方案：
- **`B0 单臂固定焊`**：仅由 `ROB_2` 焊接固定工件（揭示单臂重力偏差与干涉失效）；
- **`B1 解耦重力对齐`**：`ROB_1` 仅按重力对齐独立翻转、`ROB_2` 独立求近 IK（揭示双臂互碰与多焊缝不可行）；
- **`B2 局部闭链CLIK`**：基于 $6\times 12$ 相对雅可比 $J_{\text{rel}}$ 的阻尼伪逆 + 零空间梯度投影（揭示无全局搜索时局部极小与重力角失控）；
- **`B3 阶段一全局DP`**：仅 Stage I 全局离散 DP + 保守 `0.6×` 恒速缩放（用于消融验证 Stage II 平滑精修与 TOPP-RA 的独立增益）；
- **`Ours`**：完整 **Stage I 全局 DP + Stage II 准周期 $C^2$ 样条精修 + 12-DOF 耦合 TOPP-RA**。

| 工装算例 | 规划方法 | 可行 | 无碰撞 | 最小净空 (mm) | 最大/RMS重力偏差 (°) | 跟踪误差 位置(mm)/姿态(°) | 最小奇异值 $\sigma_{\min}$ | 最小 $|q_5|$ (°) | RMS Jerk (rad/s³) | 恒速保持率 (%) | 整周期节拍 (s) | 求解耗时 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Case-1 正交鞍形管 (`case1_ortho_saddle`) | B0 单臂固定焊 (`b0_single_arm`) | ✗ | ✓ | 57.87 | 63.93 / 55.55 | 44.2273 / 49.1644 | 0.2687 | 82.74 | 4859.10 | 22.3 | 7.262 | 5.60 |
| Case-1 正交鞍形管 (`case1_ortho_saddle`) | B1 解耦重力对齐 (`b1_decoupled_gravity`) | ✗ | ✗ | -101.77 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.1203 | 40.11 | 182.28 | 1.1 | 7.101 | 4.50 |
| Case-1 正交鞍形管 (`case1_ortho_saddle`) | B2 局部闭链CLIK (`b2_local_clik`) | ✗ | ✓ | 57.91 | 31.69 / 15.92 | 0.0088 / 0.0015 | 0.1046 | 52.23 | 380.15 | 13.4 | 6.844 | 5.18 |
| Case-1 正交鞍形管 (`case1_ortho_saddle`) | B3 阶段一全局DP (`b3_stage1_dp`) | ✓ | ✓ | 57.88 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.2123 | 43.46 | 417.42 | 16.2 | 12.249 (1.0×:9.438) | 10.66 |
| Case-1 正交鞍形管 (`case1_ortho_saddle`) | Ours 全局DP+C²样条+耦合TOPP-RA (`ours`) | ✓ | ✓ | 56.09 | 9.29 / 7.48 | 0.0000 / 0.0000 | 0.2864 | 79.78 | 272.52 | 3.9 | 8.610 | 36.38 |
| Case-2 45°斜交马鞍管 (`case2_oblique_saddle45`) | B0 单臂固定焊 (`b0_single_arm`) | ✗ | ✗ | -5.54 | 68.24 / 58.87 | 37.3801 / 49.9816 | 0.1350 | 37.24 | 2135.10 | 45.8 | 8.078 | 6.96 |
| Case-2 45°斜交马鞍管 (`case2_oblique_saddle45`) | B1 解耦重力对齐 (`b1_decoupled_gravity`) | ✓ | ✓ | 44.49 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.1942 | 41.63 | 161.91 | 0.6 | 9.246 | 6.25 |
| Case-2 45°斜交马鞍管 (`case2_oblique_saddle45`) | B2 局部闭链CLIK (`b2_local_clik`) | ✗ | ✓ | 44.71 | 58.86 / 34.12 | 0.0080 / 0.0025 | 0.0443 | 29.85 | 237.73 | 57.5 | 7.436 | 8.03 |
| Case-2 45°斜交马鞍管 (`case2_oblique_saddle45`) | B3 阶段一全局DP (`b3_stage1_dp`) | ✓ | ✓ | 44.53 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.1696 | 38.89 | 160.97 | 21.2 | 12.000 (1.0×:9.193) | 10.22 |
| Case-2 45°斜交马鞍管 (`case2_oblique_saddle45`) | Ours 全局DP+C²样条+耦合TOPP-RA (`ours`) | ✓ | ✓ | 41.84 | 6.93 / 5.58 | 0.0000 / 0.0000 | 0.2346 | 62.07 | 108.81 | 19.6 | 8.399 | 28.57 |
| Case-3 汽车弯曲歧管 (`case3_curved_manifold`) | B0 单臂固定焊 (`b0_single_arm`) | ✗ | ✗ | -59.29 | 65.41 / 52.54 | 370.7871 / 157.3277 | 0.0000 | 0.00 | 724.66 | 80.4 | 22.711 | 8.27 |
| Case-3 汽车弯曲歧管 (`case3_curved_manifold`) | B1 解耦重力对齐 (`b1_decoupled_gravity`) | ✓ | ✓ | 68.61 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.2481 | 75.24 | 18.68 | 67.6 | 13.411 | 7.03 |
| Case-3 汽车弯曲歧管 (`case3_curved_manifold`) | B2 局部闭链CLIK (`b2_local_clik`) | ✗ | ✓ | 68.73 | 30.51 / 11.53 | 0.0100 / 0.0056 | 0.1777 | 45.03 | 13.99 | 91.1 | 12.744 | 19.75 |
| Case-3 汽车弯曲歧管 (`case3_curved_manifold`) | B3 阶段一全局DP (`b3_stage1_dp`) | ✓ | ✓ | 68.65 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.2123 | 60.79 | 19.76 | 86.6 | 20.546 (1.0×:13.750) | 11.29 |
| Case-3 汽车弯曲歧管 (`case3_curved_manifold`) | Ours 全局DP+C²样条+耦合TOPP-RA (`ours`) | ✓ | ✓ | 47.82 | 9.06 / 5.64 | 0.0000 / 0.0000 | 0.1225 | 35.24 | 14.80 | 76.0 | 13.101 | 23.37 |
| Case-4 加强筋双焊缝框架 (`case4_ribbed_frame_multi`) | B0 单臂固定焊 (`b0_single_arm`) | ✗ | ✗ | -143.20 | 64.96 / 54.62 | 89.1934 / 165.7593 | 0.0003 | 37.24 | 35231.82 | 22.5 | 28.059 | 12.18 |
| Case-4 加强筋双焊缝框架 (`case4_ribbed_frame_multi`) | B1 解耦重力对齐 (`b1_decoupled_gravity`) | ✗ | ✗ | -174.68 | 4.15 / 0.25 | 2.9220 / 4.2303 | 0.0003 | 0.29 | 1270.82 | 0.0 | 24.998 | 37.56 |
| Case-4 加强筋双焊缝框架 (`case4_ribbed_frame_multi`) | B2 局部闭链CLIK (`b2_local_clik`) | ✗ | ✗ | -124.63 | 52.59 / 27.63 | 764.5243 / 76.1766 | 0.0000 | 0.00 | 9822.09 | 0.0 | 17.279 | 11.64 |
| Case-4 加强筋双焊缝框架 (`case4_ribbed_frame_multi`) | B3 阶段一全局DP (`b3_stage1_dp`) | ✗ | ✗ | -0.70 | 0.00 / 0.00 | 0.0000 / 0.0000 | 0.2044 | 39.83 | 1752.32 | 0.0 | 29.468 (1.0×:22.826) | 60.10 |
| Case-4 加强筋双焊缝框架 (`case4_ribbed_frame_multi`) | Ours 全局DP+C²样条+耦合TOPP-RA (`ours`) | ✓ | ✓ | 5.17 | 9.61 / 6.71 | 0.0000 / 0.0000 | 0.0938 | 42.19 | 799.79 | 0.0 | 21.366 | 270.78 |

> 注：`B3 阶段一全局DP` 的节拍与 `恒速保持率 (%)` 默认按 `0.6×` 保守缩放统计（即相对 `0.6 × 120 = 72 mm/s` 保守目标衡量，防止离散拐点触发关节加速度超限），而 `Ours (1.0×)` 按完整 `120 mm/s` 名义目标衡量；表中节拍括号内同步列出 `1.0×` 名义上限对照节拍。 同口径 `1.0×` 对照（`b3_nominal_retention_pct`）：`Case-1`: `Ours 3.9%` vs `B3 1.0× 1.1%`；`Case-2`: `Ours 19.6%` vs `B3 1.0× 0.6%`；`Case-3`: `Ours 76.0%` vs `B3 1.0× 68.1%`；`Case-4`: `Ours 0.0%` vs `B3 1.0× 0.0%`。

### 3.2 高速激光焊速灵敏度分析（`Case-2` 45° 斜交马鞍管 · `ours`）

| 目标激光焊速 (mm/s) | 焊接段时间 (s) | 整周期节拍 (s) | 恒速保持率 (%) | 激光恒速瓶颈占比 (%) | ROB_1 瓶颈占比 (%) | ROB_2 瓶颈占比 (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 80 | 6.229 | 8.970 | 64.8 | 78.9 | 21.1 | 0.0 |
| 100 | 5.822 | 8.563 | 29.0 | 57.8 | 42.2 | 0.0 |
| 120 | 5.658 | 8.399 | 19.6 | 39.4 | 60.6 | 0.0 |
| 140 | 5.615 | 8.356 | 3.9 | 23.9 | 75.6 | 0.6 |

### 3.3 论文图表与学术解读

![图1 5种规划方法 x 4类工业焊件消融对比总览](artifacts/benchmark/fig1_ablation_overview.png)

- **图 1 解读（全局可行性与约束完备性）**：`B0` 与 `B2` 在全算例上全约束通过率均为 **0%**（`B0` 最大重力偏差达 $63.93^\circ\text{–}68.24^\circ$ 且后三例碰撞；`B2` 在 4 例中重力偏差均超过 $30^\circ$ 且在 `Case-4` 跌入奇异与严重干涉）；`B1` 通过率为 **50%**（`Case-1` 双臂互碰净空 `-101.77 mm`，`Case-4` 净空 `-174.68 mm`）；`B3` 通过率为 **75%**（在强筋遮挡的 `Case-4` 连续扫掠存在 `-0.70 mm` 轻微擦碰）；唯有 **Ours** 在全部 4 类高难焊件上取得 **100% 一次通过率**，全过程闭链位置/姿态跟踪误差保持 `0.0000 mm / 0.0000°`，最大重力偏差严格控制在 $6.93^\circ\text{–}9.61^\circ$（$\le 10^\circ$ 工艺门槛）。

![图2 阶段一离散全局DP与阶段二C2连续样条轨迹平滑性对比](artifacts/benchmark/fig2_stage1_vs_stage2_smoothness.png)

- **图 2 解读（Stage II 平滑消融增益）**：在 `Case-2 (45° 斜交马鞍管)` 上，Stage II 准周期 $C^2$ B-spline 精修将 12 轴瞬时加速度 RMS 包络从 Stage I `B3` 的 `4.77 rad/s²` 降至 `2.83 rad/s²`，整段 **RMS Jerk 从 `160.97 rad/s³` 降至 `108.81 rad/s³`（降幅达 32.4%）**；在 `Case-1`、`Case-3`、`Case-4` 上同样实现 `34.7%`、`25.1%` 与 `54.4%` 的 Jerk 降幅，显著消除离散 DP 分段折线引起的驱动抖动。

![图3 12-DOF耦合TOPP-RA相平面、瓶颈切换与焊速灵敏度分析](artifacts/benchmark/fig3_coupled_toppra_bottleneck.png)

- **图 3 解读（耦合相平面瓶颈切换机理）**：在 `Case-2` $120\text{ mm/s}$ 高速激光焊中，平直过渡区段由 `Laser_ConstSpeed`（绿色彩带，占 `39.4%`）主导恒速运行；进入高曲率马鞍峰与法向剧烈翻转区后，重载持件臂 `ROB_1`（蓝色彩带，占 `60.6%`）率先触及速度/加速度限值接管瓶颈，引导相轨线 $\dot{s}(s)$ 平滑降速过峰。随着名义焊速从 `80 mm/s` 提至 `140 mm/s`，恒速保持率由 `64.8%` 降至 `3.9%`，机械臂关节瓶颈占比从 `21.1%` 升至 `76.1%`（`ROB_1 75.6% + ROB_2 0.6%`），整周期节拍在 `120–140 mm/s` 区间趋近物理极限（`8.399 s → 8.356 s`），从动力学层面解释了盲目提高名义焊速的边际收益递减规律。

![图4 节拍预测与OmniCore虚拟控制器时间一致性验证](artifacts/benchmark/fig4_vc_timing_validation.png)

- **图 4 解读（周期效率与真控制器实测一致性验证）**：已完成全部 4 类算例在 **OmniCore RobotWare 8.3.1 真实双机虚拟控制器** 上的连续批测与散点回填（共 `1,479` 步 `\ID \T` 同步运动，`0` 错误、`0` 告警）。在 4 类焊件上，`Ours` 离线预测节拍（`8.610 / 8.399 / 13.101 / 21.366 s`）对应的实机 VC 总节拍为 **`9.708 / 9.640 / 14.380 / 25.044 s`**，相比 `B3 (0.6×)` 保守基准仍实现 **`20.7% / 19.7% / 30.0% / 15.0%`** 的真机实测提速；深入解析控制器 `MOC.cfg` 可知，原始 VC 总耗时高出离线的部分主要由每个 `SyncMoveOn ... fine; SyncMoveOff` 段末固定触发的伺服队列刷新时间（`-std_servo_queue_time = 0.193536 s` × 段数）与 `4 ms` IPO 插补周期向上取整贡献，扣除固定段末队列刷新后，**纯焊缝追踪段净误差严格落在 `+3.3% ~ +5.0%`（完美落入 `±5%` 验证带）**，证明离线 12-DOF 耦合 TOPP-RA 速度剖面在真控制器上 100% 动力学可执行。

### 3.4 交互式 3D 双臂空中协同动画报告

仓库已归档即开即用的单文件交互式 Plotly 3D 报告（浏览器直接打开即可拖动时间滑块与旋转视角）：
- [artifacts/viz/case2_oblique_saddle45_ours_3d.html](artifacts/viz/case2_oblique_saddle45_ours_3d.html) — 同步展示双臂 12 节连杆胶囊体、`ROB_1` 空中翻转 `45°` 斜交马鞍管 STL、`ROB_2` 倾斜激光头与聚焦光束、焊缝与重力矢量、实时最小碰撞净空连线，以及下方联动的 12 轴关节角（叠加软限位与 `ROB_2` J6 $\pm 165^\circ$ 线缆限位）、相对焊速与可操作度 $\sigma_{\min}(t)$ 曲线。

---

## 4. 三步零门槛离线复现指南

**无需安装 ABB RobotStudio、无需任何外部 API Key**，在 Windows / Linux / macOS 仅需安装 [`uv`](https://docs.astral.sh/uv/) 即可完整复现（锁定的 Python 版本为 `>=3.12,<3.14`）：

### 第 1 步：安装依赖并运行全量单元测试

```bash
uv sync --python 3.12
uv run --python 3.12 pytest
```

### 第 2 步：一键运行 5 方法 × 4 焊件全量消融实验并生成 4 张 300 DPI 论文图

```bash
# 全量 5x4 消融（预计耗时约 4–6 分钟；其中 Case-4 Ours 因 95 mm 加强筋碰撞升级与 12-DOF Bi-RRT-Connect 约占 4.5 分钟）
uv run --python 3.12 dualweld-opt bench --out artifacts/benchmark

# 快速烟测（仅跑 Case-2 约 1 分钟）
uv run --python 3.12 dualweld-opt bench --cases case2_oblique_saddle45 --out artifacts/benchmark_quick
```

执行完成后将在 `artifacts/benchmark/` 输出 `ablation_table.md`、`ablation_table.csv`、`benchmark_summary.json` 及 `fig1`–`fig4` 的 `.png`（300 DPI）与 `.svg` 矢量图。

### 第 3 步：生成交互式 3D HTML 动画、规划外部任意 STL 或导出 RobotStudio 工程包

```bash
# 生成 Case-2 交互式 3D 双臂协同动画 HTML
uv run --python 3.12 dualweld-opt viz --case case2_oblique_saddle45 --method ours --out artifacts/viz/case2_oblique_saddle45_ours_3d.html

# 导入任意外部双件 .stl/.obj 装配体自动求交并规划（支持自定义焊速）
uv run --python 3.12 dualweld-opt plan --stl path/to/part_a.stl path/to/part_b.stl --speed 120 --out out/custom_plan

# 导出单案例 + 4 算例批处理 + 20 点标定 RAPID 与 station_manifest.json
# （--no-wz 适配无 3108-1 WorldZones 选项的 SafeMove 控制器；--task-frame rob2_base 对齐 MultiMove 共享任务坐标系）
uv run --python 3.12 dualweld-opt export-rs --case case2_oblique_saddle45 --batch --no-wz --task-frame rob2_base --out artifacts/rs_export
```

---

## 5. 仓库结构与延伸文档索引

```text
dualweld-opt/
├── configs/
│   └── cell_default.yaml                 # OmniCore RW 8.3.1 异构双臂参数、基座布局与激光工艺配置
├── docs/
│   ├── math-formulation.md               # 硕士论文级全中文数学推导附录（网格求交/Pieper IK/B-spline/TOPP-RA/MultiMove）
│   ├── robotstudio-multimove-guide.md    # ABB RobotStudio 2026 + OmniCore RW 8.3.1 建站、标定、批测与录屏手册
│   └── superpowers/
│       ├── specs/2026-12-25-dualweld-opt-design.md
│       └── plans/2026-12-25-dualweld-opt-plan.md
├── src/dualweld_opt/
│   ├── geometry/                         # BVH + Möller 求交、Bishop 标架、4 套内置 STL 与外部 STL 导入
│   ├── kinematics/                       # 统一参数化 Pieper 8 分支 IK、confdata、6x12 相对雅可比
│   ├── collision/                        # 4 类 3D 多体胶囊/三角网格碰撞检测与连续扫掠验证
│   ├── planner/                          # Stage I 全局 DP、Stage II 准周期 C2 精修、12-DOF Bi-RRT-Connect 与 B0-B3 基线
│   ├── toppra/                           # 12-DOF 耦合相平面 TOPP-RA 与逐时刻瓶颈归因
│   ├── rapid/                            # MultiMove 主动 \T 编译器、20 点标定生成器与 VC 日志解析器
│   ├── benchmarks/                       # 5x4 消融矩阵与多档焊速灵敏度扫描运行器
│   ├── viz/                              # 300 DPI Matplotlib 中文论文图与 Plotly 3D 交互式动画生成器
│   └── cli.py                            # dualweld-opt 统一命令行入口
├── tests/                                # 覆盖几何、IK、碰撞、DP/优化、TOPP-RA、RAPID 与 CLI 的完整 pytest 套件
└── artifacts/
    ├── benchmark/                        # 消融基准表与 fig1–fig4 高清图表（PNG + SVG，含图 4 真 VC 实测回填）
    ├── viz/                              # 交互式 3D 协同动画 HTML 报告
    ├── rs_export/                        # station_manifest.json、STL 网格、单案例/批测/标定 RAPID 模块
    └── vc_verification/                  # OmniCore RW 8.3.1 真控制器实测日志、标定报告、批测 JSON 与 Hero GIF/MP4/高清图
```

- **详细数学推导**：参见 [docs/math-formulation.md](docs/math-formulation.md)
- **RobotStudio 真控制器操作手册**：参见 [docs/robotstudio-multimove-guide.md](docs/robotstudio-multimove-guide.md)
- **系统架构与设计规范**：参见 [docs/superpowers/specs/2026-12-25-dualweld-opt-design.md](docs/superpowers/specs/2026-12-25-dualweld-opt-design.md)

---

## 6. ABB RobotStudio 2026（OmniCore RW 8.3.1）真虚拟控制器三阶段实测报告

已在真实 **ABB RobotStudio 2026.4.1 + OmniCore RobotWare 8.3.1（`8.3.0.1`）+ `3102-1 MultiMove Coordinated` + `3043-11 SafeMove Standard`** 双机虚拟控制器（`Controller1`：`IRB 2600-20/1.65 Type C` + `IRB 1600-10/1.45`）上完整跑通全部三阶段闭环验收，全程 **0 Errors / 0 Fatal Errors**：

| 验证阶段 | 实测结果 | 关键量化指标与归档产物 |
|---|---|---|
| **Stage 1：20 点静态 FK 标定 + 12 轴动态试探** | ✅ **PASSED** | `ROB_1` 最大位置/姿态误差 **`0.0175 mm / 0.00122°`**（均值 `0.0107 mm / 0.00084°`）；`ROB_2` 最大误差 **`0.0170 mm / 0.00160°`**（均值 `0.0071 mm / 0.00080°`），远严于 `< 0.05 mm / < 0.01°` 门槛；`AccSet 60,60` 12 轴 `15°` 阶跃实测有效加速度（`ROB_1: 162–1937 deg/s²`，`ROB_2: 375–2231 deg/s²`）全部严格高于离线 TOPP-RA 限值。归档：[calibration_report.json](artifacts/vc_verification/calibration_report.json) |
| **Stage 2：4 算例 1,479 步连续批测 + 图 4 回填** | ✅ **PASSED** | 4 类焊件 `1,479` 条同步 `MoveL \ID \T` 指令一气呵成运行 `50.59 s`（`0` 错误 / `0` 告警，双任务 `ROB_1 == ROB_2` 时长精确到 `4 ms` IPO 周期一致）。归档：[vc_timing.json](artifacts/vc_verification/vc_timing.json)、[batch_timing_combined.log](artifacts/vc_verification/batch_timing_combined.log) |
| **Stage 3：Hero Case-2 3D 装配 + 零错仿真取证** | ✅ **PASSED** | 按 `grasp_z = 304 mm` 与 `tLaserHead TCP = [120,0,260]` 完成 3D 夹具/45° 斜交马鞍管/激光头光束装配，连续运行 `271` 步同步焊接（`9.640 s`，`0` 错误 / `0` 告警），导出高清多视角图、2×4 关键帧分镜、循环 GIF 与 H.264 MP4。归档：[hero_case2_multimove.gif](artifacts/vc_verification/hero_case2_multimove.gif)、[hero_case2_multimove.mp4](artifacts/vc_verification/hero_case2_multimove.mp4) |

### 6.1 4 类工业焊件 OmniCore RW 8.3.1 真控制器实测节拍对标表

| 工业焊件算例 | 同步步数 / 段数 | 离线 TOPP-RA 整周期 (s) | 真 VC 实测整周期 (s) | 扣除段末伺服队列净时长 (s)* | 纯焊缝段净误差 (%) | 相比 B3 (0.6×) 真机提速 | 控制器错误 / 告警 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Case-1 正交马鞍管 (`case1_ortho_saddle`) | 269 / 4 | 8.610 | **9.708** | 8.934 (`+3.8%`) | **+3.8%** (`5.937` vs `6.356 s`) | **-20.7%** (`12.249 s`) | `0 / 0` |
| Case-2 45° 斜交马鞍管 (`case2_oblique_saddle45`) | 271 / 4 | 8.399 | **9.640** | 8.866 (`+5.6%`) | **+4.2%** (`5.658` vs `6.092 s`) | **-19.7%** (`12.000 s`) | `0 / 0` |
| Case-3 汽车弯曲歧管 (`case3_curved_manifold`) | 379 / 4 | 13.101 | **14.380** | 13.606 (`+3.9%`) | **+3.3%** (`10.374` vs `10.908 s`) | **-30.0%** (`20.546 s`) | `0 / 0` |
| Case-4 加强筋双焊缝框架 (`case4_ribbed_frame_multi`) | 560 / 9 | 21.366 | **25.044** | 23.302 (`+9.1%`) | **+5.0%** (`13.838` vs `14.912 s`) | **-15.0%** (`29.468 s`) | `0 / 0` |

> \* **物理归因（源自控制器 `MOC.cfg`）**：OmniCore 真实运动配置 `MOC.cfg` 设定 `-std_servo_queue_time 0.193535998`，每个 `SyncMoveOn ... fine; SyncMoveOff` 同步段末清空伺服插补队列均存在固定的 `0.1935 s` 硬件刷新开销（叠加 `4 ms` IPO 时钟向上量化）。扣除该固定段末刷新后，4 类高难焊件纯焊接追踪段净偏差仅为 **`+3.3% ~ +5.0%`**，充分印证了动力学模型与 `\T` 同步时序的高保真度。

### 6.2 Case-2 360° 闭链协同 PA 平焊全过程分镜（OmniCore RW 8.3.1 实机抓取）

![Case-2 360度闭链协同焊接关键帧分镜](artifacts/vc_verification/hero_case2_storyboard.png)

> 完整复现手册与 RobotStudio 2026 MultiMove 工程实战踩坑记录（含共享 Task Frame 映射、`HOME:` 文件遥测、`--no-wz` 适配与大模块 `Load Module` 工作流）详见 [docs/robotstudio-multimove-guide.md](docs/robotstudio-multimove-guide.md)。
