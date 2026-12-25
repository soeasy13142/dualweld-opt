# DualWeld-Opt 系统设计文档

> **项目英文名**：`DualWeld-Opt`
> **中文题目**：面向复杂 3D 空间焊缝的异构双臂 12-DOF 闭链协同冗余规划与耦合时间最优轨迹优化系统（基于 ABB MultiMove Coordinated）
> **设计日期**：2026-12-25
> **目标独立仓库路径**：`c:\Users\V_qiz\Downloads\dualweld-opt`（与 `fuckABB` 同级的独立 Git 仓库，设计文档获批后初始化）
> **文档与代码语言约定**：全中文文档、README、实验分析报告与图表标签；英文项目名、包名、标识符与代码注释。
> **核心原则**：**100% 零 LLM / 零 AI 噱头**，纯硬核机器人运动学、计算几何、多目标数值优化、时间最优动力学参数化与 ABB OmniCore MultiMove 工业级真控制器验证。

---

## 1. 意图与背景（Intent & Why）

### 1.1 工业痛点与学术价值
在航空航天、能源压力容器与高端新能源汽车制造中，**空间马鞍相贯管、异形双曲面箱体棱缝、多接管空间管架**等复杂 3D 空间焊缝对高速激光焊接工艺有极严苛的物理约束：
1. **PA 平焊 / 船形焊重力姿态约束**：高速激光深熔焊中，熔池金属在重力与蒸汽反冲作用下易流淌塌陷或飞溅偏斜，高质量焊缝要求瞬时角平分法向（熔池基准法向）在世界坐标系中尽量与重力反方向 $+Z$ 对齐（偏差角 $\theta_{\text{grav}} \le \theta_{\max}$，理想为 $0^\circ$），同时激光焊头保持精确焦距 standoff 与防干涉工作倾角。
2. **单臂固定工件的物理无解性**：对于 360° 空间闭合马鞍相贯线或剧烈翻转的 3D 空间焊缝，单台 6 轴机器人在固定工件上焊接时，必然在侧面/底部严重违背重力姿态（偏差达 $90^\circ\text{–}180^\circ$），且极易触发管壁遮挡干涉与腕部奇异。
3. **双臂主从耦合协同（12-DOF 闭链）的高维规划与高速瓶颈难题**：采用 **ABB MultiMove Coordinated** 让重载持件臂 `ROB_1` 空中灵巧翻转 3D 工件、敏捷激光焊臂 `ROB_2` 同步跟焊，形成 **12 个关节自由度 + 激光头绕光轴对称共 13-DOF** 与 **$8 \times 8 = 64$ 种 ABB `confdata` 构型分支**的强耦合闭链系统：
   $$T_{\text{world}}^{\text{tcp2}}(\mathbf{q}_2) = T_{\text{world}}^{\text{base1}} \cdot T_{\text{base1}}^{\text{flange1}}(\mathbf{q}_1) \cdot T_{\text{flange1}}^{\text{part}} \cdot T_{\text{part}}^{\text{seam}}(s) \cdot R_z(\psi) R_x(\alpha) R_y(\beta)$$
   - 传统解耦法（持件臂仅盲目按重力翻转、加工臂独立求逆解）极易引发**双臂连杆互碰、激光头-管壁自碰、腕部奇异（$J_5 \to 0$）或构型突变**；
   - 在**高速光纤激光焊体制（$v_{\text{weld}} = 100\text{–}140\text{ mm/s}$）**与 ABB `SyncMoveOn` 单一同步时间轴 $s(t)$ 下，在 45° 斜交马鞍尖峰等高曲率区段，携带十余公斤金属焊件的持件臂 `ROB_1` 会真实触发关节速度或负载折减加速度饱和瓶颈，反向限制 `ROB_2` 的相对焊接线速度——单臂速度规划完全失效，必须采用 **12-DOF 耦合相平面 TOPP-RA** 求解全局最优同步速度剖面并主动下发至控制器执行。

### 1.2 项目定位
本项目面向**硕士研究生毕业设计复杂度**与**多机协同 / 机器人运动规划算法 / 智能制造产线集成方向 GitHub 简历核心作品**，坚持**“聚焦 2 个硬核核心算法打透、精悍而深”**：
- 通用 3D `.stl`/`.obj` 空间焊缝几何解析前端；
- **核心算法一**：两阶段 12-DOF 闭链冗余运动分配与全局-局部耦合平滑轨迹优化（Global Graph-DP + Continuous $C^2$ Quasi-Periodic B-Spline Nonlinear Refinement）；
- **核心算法二**：12-DOF 耦合恒焊速与时间最优协同轨迹规划（Coupled MultiMove TOPP-RA），主动编译下发时间/速度同步指令至 ABB OmniCore 双任务 RAPID（`T_ROB1` + `T_ROB2`），并在本机 **RobotStudio 2026** 双机真虚拟控制器中完成零偏差标定与零报错实测。

---

## 2. 目标、非目标与反目标（Goals / Non-Goals / Anti-Goals）

### 2.1 核心目标（Goals）
1. **通用 3D `.stl`/`.obj` 空间焊缝提取与无翻转标架前端**：支持导入任意外部 `.stl`/`.obj` 焊件网格（双件求交自动提取空间交线 + 单件锐棱/曲线投影吸附），自动计算双侧角平分熔池法向、局部二面角、等弧长 $C^2$ B-spline 光顺与 **Bishop 平行传输标架**；同时内置 4 套梯度难度的工业级 3D 空间焊件 STL 测试集。
2. **异构双臂精确运动学与 3D 多体碰撞引擎**：严格对齐本机 OmniCore RW 8.3.1 官方双机参数（`ROB_1: IRB 2600-20/1.65` + `ROB_2: IRB 1600-10/1.45`），实现统一参数化 8 分支解析 IK、ABB `confdata` 精确映射、12-DOF 闭链相对雅可比 $J_{\text{rel}}$ 与 4 类 3D 精确碰撞净空检测；离线 FK 与 RobotStudio VC 静态 20 点 `CalcRobT` 标定位置误差 $< 0.05\text{ mm}$、姿态误差 $< 0.01^\circ$。
3. **核心算法一（两阶段 12-DOF 闭链冗余求解器）**：通过 PA 重力姿态嵌入实现闭链流形降维 → Stage I 全局图搜索 DP 联合优化 64 种 `confdata` 分支与双臂防互碰/避奇异（360° 闭合马鞍缝采用 `ROB_1` 准周期 $\pm 360^\circ$ 连续回转 + `ROB_2` 光纤线缆扭转限位）→ Stage II 连续 $C^2$ B-spline 闭链非线性精修，保证**离线连续闭链相对定位残差 $< 0.05\text{ mm}$、姿态残差 $< 0.05^\circ$**、零碰撞、零腕部奇异与零构型翻转；支持多焊缝场景的 12-DOF C-space 无碰撞同步过渡规划。
4. **核心算法二（12-DOF 耦合恒焊速与时间最优 TOPP-RA + 主动时间指令 MultiMove RAPID 编译）**：在高速激光焊体制（$100\text{–}140\text{ mm/s}$）与真实负载折减加速度限值下，在统一同步时间参数 $s(t)$ 上联立 12 轴速度/加速度硬约束与相对焊速目标，前向-后向相平面积分求得全局时间最优速度剖面及逐时刻瓶颈轴归因；编译为 ABB OmniCore `T_ROB1`/`T_ROB2` 双任务协同 RAPID，**主动下发 TOPP-RA 逐段最优时间/速度指令（`\T` 或分段 `speeddata`）+ 防 `50024` 告警的小圆角 `zonedata` + 统一 `AccSet` 负载折减**，并集成 `WorldZones` 互锁、`ClkRead` 遥测与同步 `ERROR` 处理。
5. **论文级 5 方法消融对比 + 无 RS 零门槛复现**：无 RobotStudio 环境下通过 `uv` 一键运行全部单测、5 组方法 × 4 类 3D 焊件完整消融 Benchmark，输出 300 DPI Matplotlib 中文论文级高清图与 **Plotly 交互式 3D 双臂空中协同动画 HTML 报告**。
6. **RobotStudio 2026 双机 MultiMove 真控制器闭环验收**：在本机 `IRB 2600-20/1.65` + `IRB 1600-10/1.45` OmniCore RW 8.3.1 MultiMove Coordinated 工作站完成静态 20 点双臂标定 + 轻量动态加速度校验、全案例批量 VC 节拍实测对标（展示 `Ours` vs `B3` 真控制器实测节拍差距与 TOPP-RA 可执行性）、英雄难例（45° 斜交马鞍相贯管）零报错全周期运行（`errors = 0, fatal = 0`）与高清 MP4/GIF 取证归档。

### 2.2 明确非目标（Non-Goals）
- **绝不引入任何 LLM、自然语言接口、Agent 或 Prompt 工程**；
- 不实现实时 EGM 4ms 底层伺服控制、实拍视觉焊缝跟踪或激光熔池有限元热仿真；
- 不开发外部伺服附加轴（第 7/8 轴变位机，避免额外安装未预装的 `IRBP` Add-In）；
- 不引入 ROS 2 / MoveIt / OpenCASCADE（CadQuery）等重型编译依赖，保持纯 Python (`uv`) 在 Windows/Linux/macOS 零编译一键安装；
- 不在 Python 内核中直接抢占 RobotStudio 的 Windows Named Pipe，也不编写脆弱的 GUI 点击外挂绕过 UI Diff 审批。

### 2.3 反目标（Anti-Goals）
- **拒绝“写死解析曲线的玩具 Demo”**：必须具备真正的 3D 网格求交/特征提取管线与任意外部 `.stl`/`.obj` 导入能力，并在 45° 斜交异径马鞍相贯管等高难 3D 焊件上跑出压倒性定量优势；
- **拒绝“假耦合”与“无瓶颈的空转 TOPP-RA”**：双臂必须在闭链运动学、3D 互碰、统一时间轴 $s(t)$ TOPP-RA 与 `SyncMoveOn` 四个层面严格耦合，且在高速激光焊与真实负载加速度限值下真实触发 `ROB_1`/`ROB_2` 耦合瓶颈切换；
- **拒绝“不可复现的纸面实验”**：所有对比基线、消融数据与图表均由仓库内确定性 CLI 一键复现，且真实节拍与零报错结果经本机 OmniCore MultiMove 虚拟控制器实测对齐。

---

## 3. 本机环境与已核实 ABB 官方参数（Verified Constraints & Facts）

### 3.1 异构双臂官方参数与负载折减动力学边界
本机 `RobotControl_8.3.1` 已原生预装 `mrss`（MultiMove Coordinated）、`mrsi`（MultiMove Independent）、`wz`（World Zones）、`safemove`，且 `Robots_2.3.1` 已预装 `irb1_2600`、`irb2_1600` 完整多机模型与配置：

| 参数 | `ROB_1`（重载持件臂）：`IRB 2600-20/1.65` | `ROB_2`（敏捷激光焊臂）：`IRB 1600-10/1.45` |
| --- | --- | --- |
| 负载 / 臂展 | 20 kg / 1650 mm（装夹 12 kg 工件+旋转气动夹具） | 10 kg / 1450 mm（装夹 4.5 kg 光纤激光头） |
| 名义连杆参数 (mm) | $d_1=445, a_1=150, a_2=700, a_3=115, d_4=795, d_6=85$ | $d_1=486.5, a_1=150, a_2=700, a_3=0, d_4=600, d_6=65$ |
| J1 限位 / 最高速 / 工艺加限 | $[-180^\circ, +180^\circ]$ / $175^\circ/\text{s}$ / $180^\circ/\text{s}^2$ | $[-180^\circ, +180^\circ]$ / $180^\circ/\text{s}$ / $260^\circ/\text{s}^2$ |
| J2 限位 / 最高速 / 工艺加限 | $[-95^\circ, +155^\circ]$ / $175^\circ/\text{s}$ / $160^\circ/\text{s}^2$ | $[-90^\circ, +150^\circ]$ / $180^\circ/\text{s}$ / $240^\circ/\text{s}^2$ |
| J3 限位 / 最高速 / 工艺加限 | $[-180^\circ, +75^\circ]$ / $175^\circ/\text{s}$ / $180^\circ/\text{s}^2$ | $[-245^\circ, +65^\circ]$ / $185^\circ/\text{s}$ / $260^\circ/\text{s}^2$ |
| J4 限位 / 最高速 / 工艺加限 | $[-400^\circ, +400^\circ]$ / $360^\circ/\text{s}$ / $320^\circ/\text{s}^2$ | $[-200^\circ, +200^\circ]$ / $385^\circ/\text{s}$ / $450^\circ/\text{s}^2$ |
| J5 限位 / 最高速 / 工艺加限 | $[-120^\circ, +120^\circ]$ / $360^\circ/\text{s}$ / $320^\circ/\text{s}^2$ | $[-115^\circ, +115^\circ]$ / $400^\circ/\text{s}$ / $450^\circ/\text{s}^2$ |
| J6 限位 / 最高速 / 工艺加限 | $[-400^\circ, +400^\circ]$（支持 360° 连续回转）/ $500^\circ/\text{s}$ / $400^\circ/\text{s}^2$ | **$[-165^\circ, +165^\circ]$**（激光光纤/保护气缆防缠绕软限，硬件 $\pm 400^\circ$）/ $460^\circ/\text{s}$ / $520^\circ/\text{s}^2$ |

> **参数说明**：
> - 关节软限位与最高轴速直接核自本机 `EXT_2600_1.65_20_TYPEC_1.cfg`、`EXT_1600_1.45_10_2.cfg` 与 ABB 规格书。
> - **负载折减工艺加速度限值**（由于 ABB 加密内部 `SEC_*.cfg` 惯量与 `ACC_DATA`）：上表为面向 12 kg 持件负载防颤振的显式工艺加速度上限，并在 RAPID 中通过统一 `AccSet` + 主动 `\T`/分段速度指令同步施加；阶段 1 建站标定时同步运行轻量动态阶跃试探（确认 VC 不触发节流），保证 TOPP-RA 与 OmniCore VC 动力学边界严格一致。
> - **[设计决策 — 工程定案] `ROB_2` 光纤线缆扭转限位**：工业激光焊接头带有刚性铠装光纤与保护气管，故将 `ROB_2` J6 工艺工作范围收紧为 $[-165^\circ, +165^\circ]$，自然驱动规划器将 360° 旋转分配给带旋转气动接头的持件臂 `ROB_1`。

### 3.2 工作站相对基座布局（默认双机标称配置）
- 世界坐标系原点位于双机中点地面：
  - `ROB_1`（持件臂 `IRB 2600-20/1.65`）基座：$T_{\text{world}}^{\text{base1}} = \text{Trans}(0, -850, 0)\text{ mm}$，面向 $+Y$（$\text{Rz}(+90^\circ)$）；
  - `ROB_2`（激光焊臂 `IRB 1600-10/1.45`）基座：$T_{\text{world}}^{\text{base2}} = \text{Trans}(0, +850, 0)\text{ mm}$，面向 $-Y$（$\text{Rz}(-90^\circ)$）；
  - 双机基座中心距 $D_{\text{base}} = 1700\text{ mm}$（支持 YAML/JSON 配置），在中央共享灵巧工作区 $X \in [-450, +450],\, Y \in [-350, +350],\, Z \in [550, 1250]\text{ mm}$ 内形成高可操作度重叠核，且底座互不侵入。

### 3.3 RobotStudio 2026 MCP 协作边界与 Python 环境
- **建站与审批**：原生 MCP 不含新建 MultiMove 空站工具，首次由用户在 RobotStudio 2026 桌面端创建 `IRB 2600-20/1.65` + `IRB 1600-10/1.45`（勾选 OmniCore RW `8.3.1` + `MultiMove Coordinated` + `World Zones`）空站后，由外部 MCP Host 驱动官方 `robotstudio` MCP 接管 3D 模型导入、同步与仿真；写入双任务 RAPID 时尊重 UI Diff 审批与 `Apply All` (`Ctrl+Shift+S`) 流程。
- **[设计决策 — 工程定案] IPC 零耦合边界**：`dualweld-opt` 保持 100% 纯 Python 解耦，绝不直连 `RobotStudio.Mcp.Transport` Named Pipe（避免与 IDE 宿主争抢连接），而是输出标准 `station_manifest.json` + `.stl` 资产 + `T_ROB1/Module1.mod` & `T_ROB2/Module1.mod`，并提供日志解析 CLI 消费 VC 导出的 `ClkRead`/EventLog 文本。
- **Python 环境**：统一采用 `uv` 锁定 `requires-python = ">=3.12,<3.14"`（避开本机全局 Python 3.15.3 无预编译 wheel 陷阱）。

---

## 4. 方案对比与选型结论（Approaches Considered）

| 维度 | **方案 1：`DualWeld-Opt`（已选定）** | 方案 2：`DualKin-MPC` | 方案 3：`MultiSeam-Sync` |
| --- | --- | --- | --- |
| **核心方法论** | **全局图搜索 DP + 连续 $C^2$ 准周期非线性精修 + 12-DOF 耦合 TOPP-RA 主动时间下发** | 相对雅可比 + CBF-QP 实时微分运动学 + 基座/抓取协同寻优 | 多焊缝热变形对称跳焊调度 + 近似刚体动力学时间-能耗帕累托前沿 |
| **理论优势** | 全局避局部极小、严格保证 64 构型连续无翻转、高速激光焊体制下 TOPP-RA 真实触发瓶颈切换并与 VC 节拍直接对标 | 凸 QP + CBF 推导优雅，偏在线实时控制风格 | 融合焊接热变形工艺调度与能耗分析 |
| **主要权衡** | 离线两阶段优化（非 1ms 在线伺服），高度匹配工业 OLP 与 ABB MultiMove 真机范式 | 360° 强翻转马鞍焊缝上局部增量 QP 易触及关节限位或局部极小，需复杂多初值重启 | 战线分散至三条，且 ABB 加密连杆惯量张量导致力矩/能耗无法在 VC 端零误差对标 |

**选定理由**：用户选定**方案 1（`DualWeld-Opt`）** + **异构双臂（`IRB 2600-20/1.65` + `IRB 1600-10/1.45`）** + **高速激光焊工艺体制（$100\text{–}140\text{ mm/s}$）与主动时间指令下发**，将全部科研与工程火力聚焦打透两条核心算法脊柱。

---

## 5. 核心系统架构与数学设计（System & Algorithmic Design）

### 5.1 总体数据流架构

```mermaid
flowchart LR
    subgraph Input["1. 通用 3D 焊件几何前端 (geometry)"]
        STL["外部 .stl/.obj 装配体<br/>或内置 4 套工业 3D 焊件 STL"]
        Extract["双件网格求交 / 锐棱提取<br/>双侧角平分熔池法向 & 二面角"]
        Spline["等弧长 C2 B-spline 光顺<br/>Bishop 平行传输标架 S(s)"]
    end

    subgraph Core1["2. 核心算法一：12-DOF 闭链冗余求解器 (planner)"]
        Manifold["PA 重力约束嵌入<br/>12-DOF → 冗余流形 r(s)"]
        DP["Stage I: 全局分层图搜索 DP<br/>64组 confdata + 准周期 2pi 回转 + 3D 互碰"]
        NLP["Stage II: 连续 C2 准周期 B-spline 非线性精修<br/>最小化 Jerk / 奇异势垒 / 碰撞势场 / 重力角"]
        Trans["多焊缝 12-DOF C-space 无碰撞过渡<br/>(Bi-RRT-Connect + 捷径平滑)"]
    end

    subgraph Core2["3. 核心算法二：12-DOF 耦合时间参数化与编译 (toppra & rapid)"]
        TOPP["12-DOF 耦合相平面 TOPP-RA<br/>高速激光焊 120mm/s + 负载加限 + 瓶颈轴归因"]
        RAPID["OmniCore MultiMove 主动时序编译器<br/>T_ROB1 + T_ROB2 (SyncMoveOn / \T / zonedata / WZ)"]
    end

    subgraph Verify["4. 论文级验证与数字孪生交付 (benchmarks / viz / rs)"]
        Bench["5方法 × 4焊件 消融 Benchmark<br/>300 DPI Matplotlib 中文论文图"]
        HTML["Plotly 交互式 3D 双臂空中协同动画<br/>+ 12轴曲线 & 瓶颈热力带 HTML"]
        RS["RobotStudio 2026 MultiMove 双机 VC<br/>20点标定 + 批测节拍对标 + 英雄难例录屏"]
    end

    STL --> Extract --> Spline --> Manifold --> DP --> NLP --> TOPP
    NLP --> Trans --> TOPP
    TOPP --> RAPID --> RS
    TOPP --> Bench
    TOPP --> HTML
```

---

### 5.2 模块一：通用 3D `.stl`/`.obj` 复杂焊件与空间焊缝解析前端（`geometry`）

#### 5.2.1 外部 `.stl`/`.obj` 导入与双模式焊缝提取
1. **双件网格精确求交模式（Primary — 面向马鞍相贯管、加强板搭接等装配体）**：
   - 输入 `part_a.stl` 与 `part_b.stl`，基于三角网格 BVH 空间加速求解面片-面片相交线段集，通过拓扑邻接图拼接为有序 3D 空间闭合/开放交线点列；
   - 在每个交点处分别取两侧邻域平滑外法向 $\mathbf{n}_A, \mathbf{n}_B$，自动计算：
     - **熔池角平分基准法向**：$\mathbf{n}_{\text{pool}} = \frac{\mathbf{n}_A + \mathbf{n}_B}{\|\mathbf{n}_A + \mathbf{n}_B\|}$；
     - **局部二面角**：$\phi_{\text{dihedral}} = \arccos(\mathbf{n}_A \cdot \mathbf{n}_B)$，自适应约束激光焊头工作倾角安全范围，防止光学保护锥在锐角侧刮擦管壁。
2. **单件网格折痕/曲线投影模式（Secondary — 面向双曲面箱体棱边或给定引导线）**：
   - 输入单件 `.stl`/`.obj` + 二面角锐棱阈值或种子控制折线 JSON，按网格特征边提取或最近点投影吸附至网格表面并插值双侧表面法向。

#### 5.2.2 等弧长 $C^2$ 样条光顺与 Bishop 平行传输标架
- 对提取焊缝进行等弧长重采样与周期/开放 $C^2$ 三次 B-spline 拟合，计算切向 $\mathbf{t}(s)$ 与曲率 $\kappa(s)$；
- 采用 **Bishop 平行传输标架**与正交化平滑熔池法向 $\tilde{\mathbf{n}}_{\text{pool}}(s) = \text{normalize}\big(\mathbf{n}_{\text{pool}}(s) - (\mathbf{n}_{\text{pool}}(s)\cdot \mathbf{t}(s))\mathbf{t}(s)\big)$、副法向 $\mathbf{b}(s) = \tilde{\mathbf{n}}_{\text{pool}}(s) \times \mathbf{t}(s)$，构建全程无拐点翻转的局部焊缝标架 $\{S(s)\}$。

#### 5.2.3 内置 4 套梯度复杂度工业级 3D 空间焊件 STL 套件
内置高精度网格生成器导出标准 `.stl`（Python 几何前端与外部导入走同一代码路径，且同源导入 RobotStudio）：
1. **`Case-1: OrthoSaddle`（正交空间马鞍相贯管）**：主管 $R_1 = 90\text{ mm}$、支管 $R_2 = 55\text{ mm}$，$90^\circ$ 正交 360° 闭合空间马鞍焊缝。
2. **`Case-2: ObliqueSaddle45`（45° 斜交异径厚壁马鞍相贯管 — 英雄杀手级展示件）**：主管 $R_1 = 95\text{ mm}$、支管 $R_2 = 58\text{ mm}$，$45^\circ$ 斜交；兼具极尖锐高曲率鞍峰、剧烈熔池法向翻转与锐角侧窄隙防碰撞挑战，在 $120\text{ mm/s}$ 高速激光焊下真实触发 `ROB_1` 翻转轴速/加速度饱和瓶颈。
3. **`Case-3: CurvedManifold`（双曲面异形箱体 3D 空间棱边折返焊缝）**：汽车/新能源壳体级 3D 起伏法兰与双曲面壳壁（长 420 mm、$Z$ 轴起伏 85 mm、含大曲率空间折角）。
4. **`Case-4: RibbedFrameMulti`（带高加强筋遮挡的多段空间管架双焊缝）**：同一刚体焊件含 2 条不同空间朝向的 3D 焊缝（主支相贯马鞍缝 + 侧加强板空间曲线角焊缝），中间隔有高加强筋，检验多焊缝连续焊接 + 12-DOF C-space 无碰撞同步过渡。

---

### 5.3 模块二：异构双臂 12-DOF 闭链运动学、相对雅可比与 3D 碰撞核（`kinematics` & `collision`）

1. **统一参数化 6-DOF 解析逆解与 ABB `confdata`**：
   - 针对带一般偏置 $a_3$ 的球形腕 6 轴机械臂，实现严格解析 Pieper 8 分支 IK，精确计算 ABB `confdata = [cf1, cf4, cf6, cfx]` 与满足 J4/J6 多圈软限位的连续周期展开解；
   - 标定 `ROB_1` 旋转气动夹爪 `tGripper`（装夹工件法兰偏置，含工件总负载 12 kg）与 `ROB_2` 45° 倾斜准直光纤激光焊头 `tLaserHead`（含焦距保护锥 standoff 140 mm，激光焦点为精确 TCP，质量 4.5 kg）。
2. **闭链相对雅可比 $J_{\text{rel}}(\mathbf{q}_1, \mathbf{q}_2)$ 与奇异度**：
   - 显式构造 $J_{\text{rel}} \in \mathbb{R}^{6 \times 12}$（用于 `B2: Local-CLIK-Nullspace` 基线对比与闭链梯度分析）；
   - 独立监控两臂归一化几何雅可比最小奇异值 $\sigma_{\min}(J_1), \sigma_{\min}(J_2)$、Yoshikawa 可操作度及腕部奇异裕度 $|q_{5,1}|, |q_{5,2}| \ge 5^\circ$。
3. **4 类 3D 精确多体碰撞检测**：
   - 双臂 12 节连杆胶囊体 + 夹爪 + 激光焊头外壳/保护锥 + 随 `ROB_1` 实时变换的完整 3D 工件 STL 网格 + 双底座/地面/围栏；
   - 精确校验 4 类最小净空：① 双臂互碰；② 激光头实体 ↔ 运动工件 STL（焦点 standoff 光学间隙与 12 mm 焊点局部容差球外全部实体零穿透）；③ 加工臂连杆 ↔ 运动工件 STL；④ 双臂 ↔ 环境障碍；
   - 连续扫掠验证步长保证最大单轴步进 $\le 1.5^\circ$ 或相对焊缝步进 $\le 3\text{ mm}$。

---

### 5.4 模块三：核心算法一 — 两阶段 12-DOF 闭链冗余求解器（`planner`）

#### 5.4.1 PA 平焊重力约束嵌入与闭链任务流形降维
给定局部焊缝标架 $\{S(s)\} = [\mathbf{t}(s), \mathbf{b}(s), \mathbf{n}_{\text{pool}}(s)]$：
- **工件世界位姿 $T_{\text{world}}^{\text{part}}(s)$**：由共享区焊点位置 $(x_w, y_w, z_w)$、世界偏航角 $\phi_{\text{yaw}}$ 及可控重力微偏角 $(\gamma_x, \gamma_y)$（$\sqrt{\gamma_x^2+\gamma_y^2} \le 10^\circ$，优先 $0^\circ$ 严格 PA 平焊）唯一确定，解析得到 `ROB_1` 法兰目标位姿；
- **激光头世界位姿 $T_{\text{world}}^{\text{tcp2}}(s)$**：由焊缝标架经工作倾角/行走角 $(\alpha_{\text{work}}, \beta_{\text{travel}})$ 与绕光轴自转角 $\psi_{\text{torch}}$ 唯一确定；
- 任意冗余向量 $\mathbf{r}(s) = [x_w, y_w, z_w, \phi_{\text{yaw}}, \psi_{\text{torch}}, \alpha_{\text{work}}, \beta_{\text{travel}}, \gamma_x, \gamma_y]^T$ 通过解析 IK 映射天生满足闭链几何闭合方程（零闭合残差）。

#### 5.4.2 [设计决策 — 工程定案] 360° 闭合马鞍焊缝的准周期 $SE(3)$ 拓扑闭合
针对 `Case-1`、`Case-2` 这类 360° 闭合空间马鞍焊缝，在 PA 平焊重力约束下，45° 锐角管裆物理上阻止激光头自由反拧 360°，同时 `ROB_2` 光纤线缆受限于 $[-165^\circ, +165^\circ]$；因此采用工业最真实的**准周期 $SE(3)$ 连续无停弧闭合策略**：
- **起点-终点位姿与 8 分支构型拓扑一致（模 $2\pi$）**：允许 `ROB_1`（借助 `IRB 2600` 的 $[-400^\circ, +400^\circ]$ J4/J6 行程与旋转气动接头）在 360° 连续焊接过程中平滑吸收净 $\pm 360^\circ$ 回转量（如 J6 从约 $-180^\circ$ 连续转至 $+180^\circ$，一气呵成零起收弧接缝缺陷），`ROB_2` 保持线缆无缠绕闭合，焊毕安全退刀后执行一次同步退绕复位（Post-Weld Unwind）；
- **Stage II 准周期 B-Spline 参数化**：在连续优化中，对需要跨越 $2\pi k$ 绕数的角度通道分解为「**周期 $C^2$ B-spline + 线性绕数项 $2\pi k \cdot s$**」，既保证起止处 $SE(3)$ 位置/切矢/曲率与双臂关节速度完全连续，又严格满足多圈连续回转拓扑。

#### 5.4.3 Stage I（全局分层图搜索 DP）与 Stage II（连续 12-DOF 非线性精修）
- **Stage I（Global Graph-DP）**：沿焊缝采样 $N = 60\text{–}90$ 个截面，在冗余空间 + 双臂 $8 \times 8$ 组 `confdata` 分层 DAG 上，最小化节点代价（碰撞净空势垒 + 双臂奇异值倒数 + 12 轴限位余量 + 倾角惩罚）与边转移代价（12 轴加权平方位移 + 强制惩罚双臂 `confdata` 切换与 $q_5$ 过零翻腕），求得全局无翻转初值轨迹（闭合焊缝优化选择最佳起焊截面与准周期边界条件）；
- **Stage II（Continuous Nonlinear Refinement）**：锁定 Stage I 全局最优双臂 `confdata` 分支，以低维 $C^2$ B-spline 控制点矩阵 $\mathbf{C} \in \mathbb{R}^{M \times d_r}$（$M \approx 12\text{–}20$，角度通道带 $2\pi k \cdot s$ 准周期项）在密集采样点（$N_{\text{fine}} = 180\text{–}240$）上用 L-BFGS-B / Trust-Region 优化器最小化综合光顺与安全泛函：
  $$J(\mathbf{C}) = \frac{1}{N_{\text{fine}}}\sum_{j=1}^{N_{\text{fine}}} \Big[ w_{\text{jerk}}\|\mathbf{q}'''(s_j)\|_W^2 + w_{\text{acc}}\|\mathbf{q}''(s_j)\|_W^2 + w_{\text{vel}}\|\mathbf{q}'(s_j)\|_W^2 + w_{\text{sing}}\Phi_{\text{sing}}(\mathbf{q}_j) + w_{\text{col}}\Phi_{\text{clear}}(d_{\min,j}) + w_{\text{lim}}\Phi_{\text{lim}}(\mathbf{q}_j) + w_{\text{grav}}(\gamma_{x,j}^2 + \gamma_{y,j}^2) \Big]$$
  - **离线连续闭链硬门槛**：相对位置残差 $< 0.05\text{ mm}$、姿态残差 $< 0.05^\circ$、零碰撞、零越限、零腕部奇异。
- **多焊缝 12-DOF 无碰撞同步过渡（`Case-4`）**：采用 12 维联合 C-space **Bi-RRT-Connect + 碰撞校验样条捷径平滑**连接退刀/切入构型，并同样用于 360° 焊后退绕复位段。

---

### 5.5 模块四：核心算法二 — 12-DOF 耦合高速激光焊 TOPP-RA 与主动时序 MultiMove RAPID 编译（`toppra` & `rapid`）

#### 5.5.1 12-DOF 耦合相平面 TOPP-RA（高速激光焊体制 $v_{\text{weld}} = 100\text{–}140\text{ mm/s}$）
在统一同步路径参数 $s \in [0, 1]$ 上引入平方伪速度 $u(s) = \dot{s}^2(s) \ge 0$ 与 $\ddot{s} = \frac{1}{2}u'(s)$：
1. **12 轴速度上限与高速激光焊目标上限**：
   $$u_{\text{vel}}(s) = \min_{k=1..12} \left( \frac{\dot{q}_{k,\max}}{|q_k'(s)| + \varepsilon} \right)^2, \quad u_{\text{proc}}(s) = \left( \frac{v_{\text{weld,target}}}{\|\mathbf{p}'_{\text{seam}}(s)\|} \right)^2, \quad u_{\max}(s) = \min(u_{\text{vel}}, u_{\text{proc}})$$
   默认焊接目标相对焊速 $v_{\text{weld,target}} = 120\text{ mm/s}$（可在 `100–140 mm/s` 参数化扫描做灵敏度实验）；进退刀、多焊缝空移与焊后退绕段撤除 $u_{\text{proc}}$，执行纯 12-DOF 时间最优 TOPP-RA。
2. **12 轴负载折减加速度相平面锥**：
   对每根轴 $k = 1..12$，由表 3.1 负载折减加速度上限 $-\ddot{q}_{k,\max} \le q_k'(s)\ddot{s} + q_k''(s)u \le +\ddot{q}_{k,\max}$ 求得同步可行加速度交集 $[a_{\min}(s, u), a_{\max}(s, u)]$。
3. **前向-后向数值积分与逐时刻瓶颈归因**：
   - 先削去 $a_{\min} > a_{\max}$ 的不可行超速包络，再执行前向最大加速积分与后向最大减速积分，求得全局最优 $u^*(s)$、精确时间映射 $t(s)$ 与总节拍 $T_{\text{est}}$；
   - 实时记录每时刻活跃瓶颈来源（`Laser_ConstSpeed`、`ROB1_J1..J6_Vel/Acc`、`ROB2_J1..J6_Vel/Acc`），在 `Case-2 (ObliqueSaddle45)` 马鞍尖峰处清晰呈现「高速激光恒速 → `ROB_1` 持件翻转轴速/加限接管瓶颈 → 平滑降速过峰 → 恢复恒速」的完整耦合相平面机理。

#### 5.5.2 ABB OmniCore MultiMove 主动时序 RAPID 编译与 `zonedata` 策略
- **主动下发 TOPP-RA 最优时间/速度指令**：
  - 按曲率与弧长自适应重采样同步路点（保证离线弦高误差 $< 0.05\text{ mm}$ 且最小段长满足 OmniCore 前瞻要求），在 `SyncMoveOn` / `SyncMoveOff` 锁步块内，由编译器**直接将 TOPP-RA 计算出的最优分段执行时长 `\T := dt_i`（或等效分段同步 `speeddata`）写入配对的 `MoveL ... \ID:=...` 指令**，并在程序头通过统一 `AccSet` 施加与表 3.1 一致的负载折减加速度；
  - 由此在 OmniCore 虚拟控制器上：`Ours` 与 `B3`（采用保守固定常速/未优化节拍）将跑出**真实可测的 VC 节拍差距**，且图 4 的离线-实测一致性直接证明 TOPP-RA 速度剖面在真实 ABB 控制器上 **100% 动力学可执行、无控制器隐式节流**。
- **[设计决策 — 工程定案] `< 0.05 mm` 精度门槛与动态 `zonedata` 边界分离**：
  - `< 0.05 mm / < 0.05°` 严格验证于**离线连续闭链轨迹 + 静态 20 点 VC `CalcRobT` 标定**；
  - 在 `SyncMoveOn` 动态高速运行中，为兼顾速度平滑连续并杜绝 OmniCore `50024 Corner path failure` 告警，同步运动段使用自定义小半径平滑转弯区（`zonedata` 半径严格限定在 $0.3\text{–}0.5\text{ mm}$ 且 $\le 0.35 \times \Delta s_{\min}$，仅起止点与切换点使用 `fine`）。
- **完整双任务工业结构与双编译模式**：
  - `T_ROB1/Module1.mod` + `T_ROB2/Module1.mod` 严格配对 `syncident`、`task_list`、`\ID`、移动工件 `wobj`（具体 `ufprog`/`ufmec` 经建站首次 `rapid_check_module_syntax` 零错误核准锁定）、双臂 `WorldZones` 安全互锁、`ClkRead` 分段/总周期遥测与同步 `ERROR` 停光退刀；
  - 支持**单案例展示模式**与**批处理测时模式（Batch Timing Harness）**（1 次 UI Diff 审批测出全案例 + 基线真实 VC 节拍）。

---

### 5.6 模块五：论文级对比实验、可视化与 RobotStudio 2026 双机验收（`benchmarks` & `viz` & `rs_bridge`）

#### 5.6.1 5 组方法 × 4 类 3D 焊件消融实验矩阵
1. **`B0: SingleArm-FixedPart`**：单臂 `ROB_2` 加工固定 3D 焊件（量化展示重力角违背 $90^\circ\text{–}180^\circ$ 与不可达/干涉）；
2. **`B1: Decoupled-GravityOnly`**：传统解耦主从法（`ROB_1` 盲转满足重力，`ROB_2` 独立求近 IK——量化揭示双臂互碰、腕部奇异与构型跳变）；
3. **`B2: Local-CLIK-Nullspace`**：相对雅可比阻尼伪逆 + 局部零空间梯度投影（无全局 DP 初值——揭示 45° 斜交马鞍缝局部极小与越限缺陷）；
4. **`B3: Stage1-GlobalDP-Only`**：仅 Stage I 全局 DP（无 Stage II 连续精修，配保守常速速度规划——用于离线与 VC 双端消融对比 Stage II 光顺度及 TOPP-RA 节拍优势）；
5. **`Ours: DualWeld-Opt`**：完整 Stage I 全局 DP + Stage II 连续准周期 $C^2$ 非线性精修 + 12-DOF 耦合 TOPP-RA 主动时序规划。

#### 5.6.2 可视化与论文级图表（纯 Python 离线零 RS 即可生成）
1. **Plotly 单文件交互式 3D 双臂空中协同动画 HTML 报告**：时间滑块驱动双臂连杆胶囊体 + 空中翻转 3D 焊件 STL + 焊缝/重力矢量箭头 + 动态最小净空连线，下方联动 12 轴关节角（叠加软限位与 `ROB_2` 线缆限位红线）、12 轴速度与瓶颈彩带、相对焊速及 $\sigma_{\min}(t)$ 曲线。
2. **Matplotlib 300 DPI 中文论文高清图（PNG + SVG）**：
   - 图 1：5 方法 × 4 焊件重力偏差角、碰撞净空、最小奇异值与成功率综合消融对比图；
   - 图 2：Stage I（离散 DP）vs Stage II（连续精修）12 轴加速度与 Jerk 光顺度消融曲线；
   - 图 3：`Case-2 (ObliqueSaddle45)` $120\text{ mm/s}$ 高速激光焊 12-DOF 耦合 TOPP-RA 相平面 $(s, \dot{s})$ 包络与双臂瓶颈轴切换归因图（附 $v_{\text{weld}} \in \{80, 100, 120, 140\}\text{ mm/s}$ 速度灵敏度曲线）；
   - 图 4：离线 TOPP-RA 预估节拍 vs RobotStudio OmniCore MultiMove VC 实测节拍一致性散点与 `Ours` vs `B3` 真控制器实测节拍对比柱状图。

#### 5.6.3 RobotStudio 2026 双机 MultiMove 实测验收协议（仅需 2–3 次人工审批）
1. **阶段 1 — 双机静态 20 点零偏差标定 + 轻量动态加速度校验**：确认双臂 FK 误差 $< 0.05\text{ mm}$ / $< 0.01^\circ$，验证表 3.1 负载折减加速度在 VC 上无隐式节流；
2. **阶段 2 — 全案例批量 VC 节拍实测（1 次 UI Diff 审批）**：运行批处理双任务测时模块，采集 4 类焊件下 `Ours` 与 `B3` 的真实 OmniCore VC `ClkRead` 节拍数据，回填生成图 4；
3. **阶段 3 — 英雄难例高保真 3D 协同焊接与录屏（1 次 UI Diff 审批）**：在 RobotStudio 中将 `Case-2 (ObliqueSaddle45)` 3D 马鞍相贯管 STL 刚性挂接至 `ROB_1` 夹具、激光焊头挂接至 `ROB_2` 法兰，配围栏与双控柜，执行全周期零报错仿真（`errors = 0, fatal = 0`），归档多角度截图、高清 MP4 视频与 GitHub README 嵌入式 GIF。

---

## 6. 留给实施阶段自主决定的工程细节（What's Left to the Builder）

1. **碰撞检测底层实现**：优先采用 `trimesh` + NumPy 向量化胶囊体-胶囊体解析距离 & BVH 三角面片距离查询（验证 Windows Python 3.12 零编译安装可靠性），保证 `uv sync` 全平台零报错。
2. **Stage I 离散采样密度与 Stage II 超参数**：采样网格粒度、各代价权重、控制点数 $M$ 及 L-BFGS-B / Trust-Region 停止容差在单测与 4 焊件 Benchmark 上调优，平衡单案例计算速度与最优性。
3. **OmniCore RW 8.3.1 MultiMove `wobj` 精确语法与 `\T` / `speeddata` 映射细节**：实施阶段在双机 VC 首次接入时以 `rapid_check_module_syntax` 与 VC 零报错实测结果为准固化 RAPID 编译模板（如 `ufprog := FALSE` + `ufmec := "ROB_1"` 及 `\T` 与 `zonedata` 精确配比）。
4. **Python 包与 CLI 结构**：标准 `src/dualweld_opt/`、`tests/`、`benchmarks/`、`artifacts/` 与 `uv` + `pytest` 工程结构，提供清晰 CLI 子命令（`plan` / `bench` / `viz` / `export-rs` / `parse-vc-log`）。
