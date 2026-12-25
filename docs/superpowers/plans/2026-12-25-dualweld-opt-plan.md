# DualWeld-Opt 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在独立新仓库 `c:\Users\V_qiz\Downloads\dualweld-opt` 中构建 100% 零 LLM 的研究生毕设级异构双臂（`IRB 2600-20/1.65` + `IRB 1600-10/1.45`）12-DOF 闭链协同高速激光焊接优化系统，覆盖通用 3D `.stl`/`.obj` 焊缝提取、两阶段全局 DP + 准周期连续非线性精修、12-DOF 耦合相平面 TOPP-RA、ABB OmniCore MultiMove 主动时序双任务 RAPID 编译、5 方法 × 4 焊件消融实验与 RobotStudio 2026 真控制器零报错验证。

**Architecture:** 采用解耦模块化纯 Python 架构（`geometry` → `kinematics` → `collision` → `planner` → `toppra` → `rapid` → `benchmarks`/`viz`/`cli`）。离线物理内核以严格对齐 ABB RobotWare 8.3.1 的异构双臂解析 8 分支运动学与 4 类 3D 网格/胶囊体碰撞为基座，通过 PA 重力嵌入降维 + 全局分层图搜索 DP + 准周期 $C^2$ B-spline 非线性精修求解 12-DOF 闭链轨迹，再由 12-DOF 耦合相平面 TOPP-RA 求解高速激光焊最优时间剖面并主动编译为 `T_ROB1`/`T_ROB2` 同步 RAPID；与 RobotStudio 2026 保持零 IPC 耦合，通过导出 `station_manifest.json`/`.stl`/`.mod` 由外部 MCP Host 驱动官方 `robotstudio` MCP 完成真控制器标定与验收。

**Tech Stack:** Python `>=3.12,<3.14` (`uv`), `numpy`, `scipy`, `trimesh`, `pydantic`, `pyyaml`, `plotly`, `matplotlib`, `pytest`（全部选用 Windows/Linux/macOS 零 C++ 编译预编译 wheel）；ABB RobotStudio 2026.4.1 + OmniCore RobotWare 8.3.1（`mrss` MultiMove Coordinated + `wz` World Zones）。

**Spec:** [2026-12-25-dualweld-opt-design.md](file:///C:/Users/V_qiz/.gemini/antigravity/brain/45224245-fad0-4db4-aeeb-b6a1f47078a1/2026-12-25-dualweld-opt-design.md)（Task 1 将其同步归档至 `c:\Users\V_qiz\Downloads\dualweld-opt\docs\superpowers\specs\2026-12-25-dualweld-opt-design.md`）

## Global Constraints

- **零 LLM 原则**：严禁引入任何 LLM SDK、自然语言接口、Agent 或 Prompt 依赖。
- **独立仓库与 Python 版本**：新建独立 Git 仓库于 `c:\Users\V_qiz\Downloads\dualweld-opt`；全部命令统一使用 `uv run --python 3.12 ...`，`pyproject.toml` 声明 `requires-python = ">=3.12,<3.14"`，禁止依赖本机系统 Python 3.15.3 或 OpenCASCADE/ROS2/需本地 C++ 编译的扩展。
- **语言规范**：全部 Markdown 文档、README、论文图表坐标/图例使用规范中文；项目名（`DualWeld-Opt`）、包名（`dualweld_opt`）、类/函数/文件标识符与代码注释统一使用规范英文。
- **双臂官方参数与工艺约束**：
  - `ROB_1`（`IRB 2600-20/1.65`）：$d_1=445, a_1=150, a_2=700, a_3=115, d_4=795, d_6=85\text{ mm}$；限位 `[-180,180], [-95,155], [-180,75], [-400,400], [-120,120], [-400,400]` deg；最高速 `[175,175,175,360,360,500]` deg/s；负载折减加限 `[180,160,180,320,320,400]` deg/s²；基座 `Trans(0, -850, 0)` + `Rz(+90°)`。
  - `ROB_2`（`IRB 1600-10/1.45`）：$d_1=486.5, a_1=150, a_2=700, a_3=0, d_4=600, d_6=65\text{ mm}$；限位 `[-180,180], [-90,150], [-245,65], [-200,200], [-115,115], [-165,165]` deg（J6 激光光纤防缠绕软限）；最高速 `[180,180,185,385,400,460]` deg/s；加限 `[260,240,260,450,450,520]` deg/s²；基座 `Trans(0, +850, 0)` + `Rz(-90°)`。
  - 高速光纤激光焊体制：默认目标相对焊速 $v_{\text{weld,target}} = 120\text{ mm/s}$（支持 `80–140 mm/s` 扫描）；PA 平焊重力微偏角 $|\gamma| \le 10^\circ$（优先 $0^\circ$）；腕部奇异安全门槛 $|q_5| \ge 5^\circ$；离线连续闭链跟踪残差 $< 0.05\text{ mm}$ / $< 0.05^\circ$；`SyncMoveOn` 动态转弯区 `zonedata` 严格限定在 $0.3\text{–}0.5\text{ mm}$ 且 $\le 0.35 \times \Delta s_{\min}$。
- **IPC 零耦合与审批边界**：Python 代码绝不直连 `RobotStudio.Mcp.Transport` Named Pipe；严禁擅自启动 RobotStudio 桌面进程或修改全局 MCP 配置，Task 10 的 RobotStudio 操作须先征得用户确认并由用户完成 UI Diff 审批与 `Apply All`。

## Review Focus

以下 5 类高危边界条件与失效模式极易在真实工程使用中击穿系统，已全部在对应 Task 中落地显式单元测试钉死：

1. **外部 `.stl`/`.obj` 存在反转面法向、近 180° 共面交线（$\mathbf{n}_A + \mathbf{n}_B \approx \mathbf{0}$）或多连通分支交线**：`extract_seam_from_dual_mesh` 必须一致修复法向、对共面退化做稳定回退（绝不产出 `NaN`），并对多分支交线按弧长排序或显式拆分返回。（钉死于 **Task 2**）
2. **Pieper 8 分支 IK 在精确腕部奇异点（$q_5 = 0$）除零/产生 `NaN` 及 J4/J6 跨 $\pm 180^\circ$ 跳变**：`solve_ik_8branch` 须在 $q_5 = 0$ 时稳定返回奇异退化解而非 `NaN`，且 `unwrap_joint_solution` 须严格区分 `ROB_1`（$\pm 400^\circ$）与 `ROB_2`（J6 光纤软限 $\pm 165^\circ$）的合法多圈展开。（钉死于 **Task 3**）
3. **360° 闭合马鞍焊缝准周期绕数失配，或粗采样节点无碰但两路点之间发生穿透**：Stage II 必须验证 $s=0$ 与 $s=1$ 满足精确 $SE(3)$ 闭合且 `ROB_1` 绕数连续，且 `verify_trajectory_clearance` 必须按连续扫掠步长（$\Delta q_{\max} \le 1.5^\circ$ / $\Delta s \le 3\text{ mm}$）检出节点间隐藏碰撞。（钉死于 **Task 4 & Task 5**）
4. **极端高曲率尖峰处 TOPP-RA 出现加速度可行区间空集（$a_{\min}(s,u) > a_{\max}(s,u)$）导致负平方速度 `NaN` 或隐式超限**：`solve_coupled_toppra` 必须先做零加速度/可行域上包络削顶，确保所有输出点 100% 满足全部 12 轴速度与加速度限值，并准确标注瓶颈机器人与轴号。（钉死于 **Task 7**）
5. **`SyncMoveOn` 双任务 `\ID` 错位、指令数不匹配、重复零长路点或超大 `zonedata` 触发 OmniCore `50024 Corner path failure`**：`compile_multimove_rapid` 必须强校验双任务同步段数与 `\ID` 一一对应、自动合并/剔除 $< 0.2\text{ mm}$ 退化重复点，并强制钳制 `zonedata` 半径 $\le \min(0.5\text{ mm},\, 0.35 \Delta s_{\min})$。（钉死于 **Task 8**）

---

## File Structure Map

| 模块路径 | 单一职责 | 所属 Task |
| --- | --- | --- |
| `pyproject.toml`, `.gitignore`, `configs/cell_default.yaml` | `uv` 工程定义、双机标称布局与工艺配置 | Task 1 |
| `src/dualweld_opt/models.py`, `config.py` | 强类型 Pydantic/NumPy 数据契约与 ABB 官方双机参数加载 | Task 1 |
| `src/dualweld_opt/geometry/{weldments,seam_extract,spline_frame}.py` | 4 套工业 3D 焊件 STL 生成、通用外部 STL/OBJ 焊缝提取、$C^2$ B-spline 与 Bishop 标架 | Task 2 |
| `src/dualweld_opt/kinematics/{robot6dof,closed_chain}.py` | 参数化 8 分支解析 IK、`confdata`、几何雅可比、12-DOF 相对雅可比与 PA 重力流形映射 | Task 3 |
| `src/dualweld_opt/collision/{primitives,scene}.py` | 向量化胶囊体/三角网格距离与 4 类双臂多体连续扫掠碰撞校验 | Task 4 |
| `src/dualweld_opt/planner/{global_dp,continuous_opt}.py` | Core 1 Stage I 全局分层图 DP + Stage II 准周期 $C^2$ B-spline 非线性精修 | Task 5 |
| `src/dualweld_opt/planner/{transition_rrt,baselines}.py` | 12-DOF C-space Bi-RRT-Connect 多焊缝/退绕过渡 + 4 组消融基线 (`B0`–`B3`) | Task 6 |
| `src/dualweld_opt/toppra/coupled_toppra.py` | Core 2 12-DOF 耦合高速激光焊相平面 TOPP-RA 与瓶颈轴归因 | Task 7 |
| `src/dualweld_opt/rapid/{emitter,vc_calibration}.py` | OmniCore MultiMove 主动时序双任务编译器、20 点标定/动态试探生成器与 VC 日志解析 | Task 8 |
| `src/dualweld_opt/{benchmarks/runner,viz/plotly_3d,viz/paper_plots,cli}.py` | 5×4 消融 Benchmark、Plotly 3D 动画 HTML、Matplotlib 中文论文图与统一 CLI | Task 9 |
| `README.md`, `docs/{math-formulation,robotstudio-multimove-guide}.md`, `artifacts/` | RobotStudio 2026 双机实测验收、视频/GIF 取证与硕士毕设级全中文文档 | Task 10 |

---

### Task 1: Project Scaffolding, Dual-Arm Robot Specs & Core Data Models

**Files:**
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\.gitignore`
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\pyproject.toml`
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\configs\cell_default.yaml`
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\docs\superpowers\specs\2026-12-25-dualweld-opt-design.md`（从审批后的设计文档拷贝归档）
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\docs\superpowers\plans\2026-12-25-dualweld-opt-plan.md`（本实施计划归档）
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\src\dualweld_opt\__init__.py`
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\src\dualweld_opt\models.py`
- Create: `c:\Users\V_qiz\Downloads\dualweld-opt\src\dualweld_opt\config.py`
- Test: `c:\Users\V_qiz\Downloads\dualweld-opt\tests\test_config_models.py`

**Interfaces:**
- Consumes: 设计文档第 3 节官方双机参数与布局表。
- Produces:
  - `RobotSpec` (`name`, `dh_mm: dict[str, float]`, `joint_lower_deg: tuple[float,...]`, `joint_upper_deg: tuple[float,...]`, `vel_limit_deg_s: tuple[float,...]`, `acc_limit_deg_s2: tuple[float,...]`, `link_radii_mm: tuple[float,...]`)
  - `ToolSpec` (`name`, `tcp_pos_mm`, `tcp_quat_wxyz`, `mass_kg`, `cog_mm`, `standoff_mm`, `collision_capsules`)
  - `BasePose` (`pos_mm: tuple[float, float, float]`, `rz_deg: float`)
  - `ProcessSpec` (`weld_speed_mm_s: float = 120.0`, `max_gravity_dev_deg: float = 10.0`, `min_q5_deg: float = 5.0`, `tip_exclusion_radius_mm: float = 12.0`, `zone_radius_mm: float = 0.4`)
  - `CellConfig` (`rob1: RobotSpec`, `rob2: RobotSpec`, `base1: BasePose`, `base2: BasePose`, `gripper: ToolSpec`, `laser_head: ToolSpec`, `process: ProcessSpec`, `acc_set_pct: tuple[int, int]`)
  - `load_cell_config(path: Path | None = None) -> CellConfig`
  - `SeamSample`, `SeamCurve`, `DualArmState`, `DualTrajectory`, `ToppResult`, `CollisionReport`, `BenchmarkMetrics`（供后续各任务共享的标准强类型数据契约）

- [ ] **Step 1: 初始化独立 Git 仓库、`pyproject.toml`、默认配置并归档设计文档与实施计划**

在 `c:\Users\V_qiz\Downloads\dualweld-opt` 执行 `git init`；编写 `.gitignore`（忽略 `.venv/`、`__pycache__/`、`.pytest_cache/`、`*.rsuser`、临时 VC 目录）；编写 `pyproject.toml`（`requires-python = ">=3.12,<3.14"`，运行时依赖 `numpy`, `scipy`, `trimesh`, `pydantic>=2.7`, `pyyaml`, `plotly`, `matplotlib`，开发依赖 `pytest>=8.3`，入口 `dualweld-opt = "dualweld_opt.cli:main"`）；编写 `configs/cell_default.yaml` 固定表 3.1/3.2 全部官方参数；拷贝 spec 与本 plan 到 `docs/superpowers/`。

- [ ] **Step 2: Write the failing test**

在 `tests/test_config_models.py` 编写以下测试：

```python
from dualweld_opt.config import load_cell_config


def test_default_cell_config_matches_abb_official_specs():
    cfg = load_cell_config()
    assert cfg.rob1.name == "IRB_2600_20_165"
    assert cfg.rob1.dh_mm == {
        "d1": 445.0, "a1": 150.0, "a2": 700.0, "a3": 115.0, "d4": 795.0, "d6": 85.0
    }
    assert cfg.rob1.joint_lower_deg == (-180.0, -95.0, -180.0, -400.0, -120.0, -400.0)
    assert cfg.rob1.joint_upper_deg == (180.0, 155.0, 75.0, 400.0, 120.0, 400.0)
    assert cfg.rob1.vel_limit_deg_s == (175.0, 175.0, 175.0, 360.0, 360.0, 500.0)
    assert cfg.rob2.name == "IRB_1600_10_145"
    assert cfg.rob2.dh_mm == {
        "d1": 486.5, "a1": 150.0, "a2": 700.0, "a3": 0.0, "d4": 600.0, "d6": 65.0
    }
    assert cfg.rob2.joint_lower_deg[5] == -165.0
    assert cfg.rob2.joint_upper_deg[5] == 165.0
    assert cfg.base1.pos_mm == (0.0, -850.0, 0.0)
    assert cfg.base2.pos_mm == (0.0, 850.0, 0.0)
    assert 100.0 <= cfg.process.weld_speed_mm_s <= 140.0
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run --python 3.12 pytest tests/test_config_models.py -v`（在 `c:\Users\V_qiz\Downloads\dualweld-opt` 下）
Expected: FAIL with `ModuleNotFoundError: No module named 'dualweld_opt'`（并同步确认 `uv` 依赖在 Windows Python 3.12 零编译安装成功）。

- [ ] **Step 4: Implement `models.py` and `config.py`**

在 `src/dualweld_opt/models.py` 使用 Pydantic v2 + `ConfigDict(arbitrary_types_allowed=True)` 定义全部共享契约模型与单位/限位校验器（校验 `lower < upper`、`zone_radius_mm <= 0.5`、非零质量与合法四元数）；在 `src/dualweld_opt/config.py` 实现 `load_cell_config(path: Path | None = None) -> CellConfig`。

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run --python 3.12 pytest tests/test_config_models.py -v`
Expected: PASS（全部断言通过）。

- [ ] **Step 6: Commit**

```bash
git add .gitignore pyproject.toml configs/ docs/ src/ tests/
git commit -m "chore: scaffold DualWeld-Opt repo with ABB dual-arm specs and core models"
```

---

### Task 2: General 3D `.stl`/`.obj` Weldment Generator, Dual-Mesh Seam Extraction & $C^2$ Bishop Frame Frontend

**Files:**
- Create: `src/dualweld_opt/geometry/__init__.py`
- Create: `src/dualweld_opt/geometry/weldments.py`
- Create: `src/dualweld_opt/geometry/seam_extract.py`
- Create: `src/dualweld_opt/geometry/spline_frame.py`
- Test: `tests/test_geometry.py`

**Interfaces:**
- Consumes: `SeamSample`, `SeamCurve` from `dualweld_opt.models`.
- Produces:
  - `WeldmentAsset` (`case_id: str`, `mesh_combined: trimesh.Trimesh`, `part_meshes: list[trimesh.Trimesh]`, `part_names: list[str]`, `grasp_transform: np.ndarray`, `seam_specs: list[dict]`)
  - `build_builtin_weldment(case_id: str) -> WeldmentAsset`（支持 `"case1_ortho_saddle"`, `"case2_oblique_saddle45"`, `"case3_curved_manifold"`, `"case4_ribbed_frame_multi"`，并可导出标准 `.stl` 文件）
  - `export_weldment_stls(asset: WeldmentAsset, out_dir: Path) -> dict[str, Path]`
  - `extract_seam_from_dual_mesh(mesh_a: trimesh.Trimesh, mesh_b: trimesh.Trimesh, *, closed_hint: bool | None = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]`（返回有序 `(points_mm, pool_normals, dihedral_rad)` 列表，按弧长降序排列各连通分量）
  - `extract_seam_from_single_mesh(mesh: trimesh.Trimesh, *, guide_polyline: np.ndarray | None = None, sharp_angle_deg: float = 35.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]`
  - `build_seam_curve(points_mm: np.ndarray, pool_normals: np.ndarray, dihedral_rad: np.ndarray, *, closed: bool, num_samples: int = 120, seam_id: str = "seam_0") -> SeamCurve`（等弧长 $C^2$ 三次 B-spline 光顺 + Bishop 平行传输无翻转局部标架 $\{S(s)\}$ + 曲率 $\kappa(s)$）
  - `load_external_weldment(stl_paths: list[Path], guide_json: Path | None = None) -> tuple[trimesh.Trimesh, list[SeamCurve]]`

- [ ] **Step 1: Write the failing tests (including Review Focus #1)**

在 `tests/test_geometry.py` 编写测试覆盖：
1. `test_builtin_4_weldments_export_and_reload_stl`：构建 4 套内置焊件导出 `.stl` 后再作为外部文件重新加载，验证 `Case-1`/`Case-2` 闭合马鞍交线长度误差 `< 1.5%`（对比理论相贯线周长）、`Case-2` 45° 斜交最大曲率显著高于 `Case-1`、`Case-3` $Z$ 轴起伏 $\ge 80\text{ mm}$、`Case-4` 准确提取 2 条独立空间焊缝；
2. `test_bishop_frame_orthonormality_and_no_flip`：验证 `build_seam_curve` 输出的全部标架满足 $R^T R = I$、$\det(R) = +1$、相邻帧旋转增量平滑（最大相邻副法向点积 $> 0.95$，无 180° Frenet 拐点突变）及闭合曲线起止平滑连续；
3. `test_review_focus_1_flipped_normals_coplanar_and_disjoint_loops`（**Review Focus #1**）：构造故意翻转面法向的外部 STL、近 180° 共面相交（$\mathbf{n}_A \approx -\mathbf{n}_B$）的板件以及产生 2 条不相交闭合环的双管穿通网格，断言输出无任何 `NaN`、法向全部规范化指向外侧、且 2 条连通环被按弧长有序分离返回而非错误连线。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_geometry.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `weldments.py`, `seam_extract.py`, and `spline_frame.py`**

核心实现要点：
- `seam_extract.py`：进入求交前调用 `trimesh.repair.fix_normals` 保证一致外法向；使用纯 NumPy/SciPy BVH（AABB 粗筛 + 精确 Möller 三角形-三角形交线算法，不依赖易失效的外部布尔引擎）提取交线段并按空间容差建拓扑图拆分为有序连通环；对 $\mathbf{n}_A + \mathbf{n}_B$ 范数 $< 10^{-3}$ 的共面退化点使用切向与单侧外法向叉积稳定回退。
- `spline_frame.py`：使用 `scipy.interpolate.make_interp_spline`（闭合时 `bc_type="periodic"`）按累积弧长参数化，再通过迭代弧长重采样确保等弧长分布；Bishop 标架以首点正交化 $\tilde{\mathbf{n}}_{\text{pool}}(0)$ 初始化并沿离散切矢最小旋转传递，再温和投影至平滑后的双侧熔池法向。
- `weldments.py`：用高密度网格构建 4 套带真实壁厚/法兰/加强筋的工业级 3D 焊件（主管/支管/双曲面箱体/带高加强筋管架），并固定合理的 `grasp_transform`（工件在 `ROB_1` 夹爪中的安装矩阵）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_geometry.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/geometry/ tests/test_geometry.py
git commit -m "feat(geometry): add 3D STL seam extraction, C2 Bishop framing, and 4 weldment cases"
```

---

### Task 3: Heterogeneous 6-DOF Analytical 8-Branch IK, ABB `confdata`, 12-DOF Closed-Chain Kinematics & Relative Jacobian

**Files:**
- Create: `src/dualweld_opt/kinematics/__init__.py`
- Create: `src/dualweld_opt/kinematics/robot6dof.py`
- Create: `src/dualweld_opt/kinematics/closed_chain.py`
- Test: `tests/test_kinematics.py`

**Interfaces:**
- Consumes: `RobotSpec`, `ToolSpec`, `BasePose`, `CellConfig`, `SeamSample` from `dualweld_opt.models` & `config.py`.
- Produces:
  - `ABBConfData` (`cf1: int`, `cf4: int`, `cf6: int`, `cfx: int`)
  - `IKSolution` (`q_rad: np.ndarray`, `conf: ABBConfData`, `branch_id: int`, `in_limits: bool`, `min_sigma: float`, `abs_q5_deg: float`)
  - `RobotKinematics(spec: RobotSpec, base: BasePose | None = None)`：
    - `fk_flange(q_rad: np.ndarray) -> np.ndarray`（世界/基坐标系下 $4\times 4$ 变换）
    - `fk_tcp(q_rad: np.ndarray, tool: ToolSpec) -> np.ndarray`
    - `fk_link_frames(q_rad: np.ndarray) -> list[np.ndarray]`（供碰撞核与 3D 可视化使用的 7 个关节/法兰坐标系）
    - `solve_ik_8branch(target_tcp: np.ndarray, tool: ToolSpec, *, ref_q: np.ndarray | None = None) -> list[IKSolution]`
    - `compute_confdata(q_rad: np.ndarray, branch_id: int) -> ABBConfData`
    - `unwrap_joint_solution(q_rad: np.ndarray, ref_q: np.ndarray) -> np.ndarray | None`
    - `jacobian_geometric(q_rad: np.ndarray, tool: ToolSpec, *, char_length_m: float = 1.0) -> np.ndarray`（归一化 $6\times 6$）
    - `manipulability_metrics(q_rad: np.ndarray, tool: ToolSpec) -> tuple[float, float, float]`（`min_sigma, yoshikawa_w, abs_q5_deg`）
  - `DualArmClosedChain(cfg: CellConfig)`：
    - `redundancy_to_world_targets(sample: SeamSample, grasp_transform: np.ndarray, r_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]`（输入 9 维冗余向量 `[xw, yw, zw, phi_yaw, psi_torch, alpha_work, beta_travel, gamma_x, gamma_y]`，精确解析返回 `(T_world_part, T_world_flange1, T_world_tcp2)`）
    - `relative_pose_error(q1_rad: np.ndarray, q2_rad: np.ndarray, sample: SeamSample, grasp_transform: np.ndarray, r_vec: np.ndarray) -> tuple[float, float]`（返回闭链相对位置残差 mm 与姿态残差 deg）
    - `relative_jacobian(q1_rad: np.ndarray, q2_rad: np.ndarray) -> np.ndarray`（$6\times 12$ 闭链相对雅可比 $J_{\text{rel}}$）
    - `gravity_deviation_deg(q1_rad: np.ndarray, sample: SeamSample, grasp_transform: np.ndarray) -> float`

- [ ] **Step 1: Write the failing tests (including Review Focus #2)**

在 `tests/test_kinematics.py` 编写测试覆盖：
1. `test_zero_pose_fk_matches_abb_convention`：验证 `IRB 2600-20/1.65` 零位 `q=0` 时法兰位于 `[150+795+85, 0, 445+700+115] = [1030, 0, 1260]` mm 且法兰 $+Z$ 朝 $+X$；验证 `IRB 1600-10/1.45` 零位位于 `[150+600+65, 0, 486.5+700] = [815, 0, 1186.5]` mm；
2. `test_pieper_8branch_fk_ik_roundtrip_both_robots`：在两台异构机器人合法工作空间内各随机抽 50 组关节角，验证 `solve_ik_8branch` 返回的全部有效解代回 `fk_tcp` 位置误差 $< 10^{-4}\text{ mm}$、姿态误差 $< 10^{-4}\text{ deg}$，且原关节角精确命中其中某分支；
3. `test_jacobian_and_relative_jacobian_against_finite_diff`：以中心有限差分校验单臂 $6\times 6$ 雅可比及 12-DOF 相对雅可比 $J_{\text{rel}} \in \mathbb{R}^{6\times 12}$，相对误差 $< 10^{-5}$；
4. `test_closed_chain_manifold_zero_residual_and_exact_gravity`：验证当 `gamma_x = gamma_y = 0` 时，`redundancy_to_world_targets` 解出的 `ROB_1` 姿态使熔池法向精确对齐世界 $+Z$（`gravity_deviation_deg < 1e-6`），且双臂 IK 闭合残差 `< 1e-3 mm`；
5. `test_review_focus_2_wrist_singularity_and_umbilical_unwrap`（**Review Focus #2**）：构造精确腕部奇异位姿（$q_5 = 0$），断言 `solve_ik_8branch` 无 `NaN`/异常且 `abs_q5_deg < 1e-3`；构造跨越 $\pm 180^\circ$ 的连续旋转序列，断言 `ROB_1` 可平滑展开至 $\pm 360^\circ$ 而 `ROB_2` 严格拒绝超过 $\pm 165^\circ$ 光纤限位的展开。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_kinematics.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `robot6dof.py` and `closed_chain.py`**

核心实现要点：
- `robot6dof.py`：按 ABB 标准零点定义（J1 绕 $+Z$、J2/J3 绕 $+Y$ 顺时针前倾、J4 绕 $+X$、J5 绕 $+Y$、J6 绕 $+X$，支持校准符号/零偏覆写表以便 Task 10 与 VC 20 点实测一键零误差对齐）推导解析 Pieper 8 分支 IK（利用有效上臂长 $L_{34} = \sqrt{a_3^2 + d_4^2}$ 与偏置角 $\phi_{34} = \text{atan2}(a_3, d_4)$ 统一兼容 `IRB 2600` 的 $a_3=115$ 与 `IRB 1600` 的 $a_3=0$）；在 $|\sin q_5| < 10^{-7}$ 奇异时按 `ref_q[3]`（无参考时取 $0$）锁定 $q_4$ 解析求 $q_6$；按 ABB 手册定义 `cf1 = floor(q1 / 90°)`、`cf4 = floor(q4 / 90°)`、`cf6 = floor(q6 / 90°)` 及 `cfx` 构型索引。
- `closed_chain.py`：显式构造由局部焊缝标架 $\{S(s)\}$ 到世界坐标系的旋转 $R_{\text{world}}^{\text{part}}(s) = R_z(\phi_{\text{yaw}}) R_x(\gamma_x) R_y(\gamma_y) R_{\text{part}}^{\text{seam}}(s)^T$（确保 $\gamma_x=\gamma_y=0$ 时 $\mathbf{n}_{\text{pool}}$ 精确映射到 $+Z$）并推导世界/焊缝标架下的 $J_{\text{rel}} = [-\text{Ad}_{T_{\text{tcp2}}^{\text{world}}} J_1^{\text{part}},\, J_2^{\text{tcp2}}]$。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_kinematics.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/kinematics/ tests/test_kinematics.py
git commit -m "feat(kinematics): implement heterogeneous 6-DOF 8-branch IK, ABB confdata, and 12-DOF closed chain"
```

---

### Task 4: 4-Class 3D Multi-Body Collision & Continuous Sweep Clearance Engine

**Files:**
- Create: `src/dualweld_opt/collision/__init__.py`
- Create: `src/dualweld_opt/collision/primitives.py`
- Create: `src/dualweld_opt/collision/scene.py`
- Test: `tests/test_collision.py`

**Interfaces:**
- Consumes: `CellConfig`, `CollisionReport` from `dualweld_opt.models`; `DualArmClosedChain` from `dualweld_opt.kinematics.closed_chain`; `WeldmentAsset` from `dualweld_opt.geometry.weldments`.
- Produces:
  - `Capsule` (`p0: np.ndarray`, `p1: np.ndarray`, `radius_mm: float`, `name: str`)
  - `capsule_capsule_distance_batch(caps_a: list[Capsule], caps_b: list[Capsule]) -> np.ndarray`（向量化解析最短表面距离矩阵，穿透返回负值）
  - `capsule_mesh_distance(capsule: Capsule, mesh_vertices: np.ndarray, mesh_faces: np.ndarray, *, exclude_center: np.ndarray | None = None, exclude_radius_mm: float = 0.0) -> float`
  - `DualArmCollisionChecker(cfg: CellConfig, closed_chain: DualArmClosedChain, weldment: WeldmentAsset)`：
    - `check_state(q1_rad: np.ndarray, q2_rad: np.ndarray, *, active_weld_pt_part: np.ndarray | None = None) -> CollisionReport`（返回 `is_collision: bool`, `min_clearance_mm: float`, `pair_name: str`, `closest_pts_world: tuple[np.ndarray, np.ndarray]`, `per_class_clearance_mm: dict[str, float]` 涵盖 `arm_arm`, `torch_part`, `arm2_part`, `env` 四类）
    - `verify_trajectory_clearance(q_traj_rad: np.ndarray, active_weld_pts_part: np.ndarray | None = None, *, max_joint_step_deg: float = 1.5, max_seam_step_mm: float = 3.0) -> CollisionReport`（自动在相邻路点间做密集连续插值扫掠）

- [ ] **Step 1: Write the failing tests (including Review Focus #3 sweep check)**

在 `tests/test_collision.py` 编写测试覆盖：
1. `test_capsule_capsule_exact_distance_and_penetration`：校验平行、异面交叉与穿透胶囊体的解析距离精度 `< 1e-6 mm`；
2. `test_torch_tip_exclusion_sphere_avoids_false_positive_at_weld_point`：当激光头焦点精准落于焊缝点且外壳留有 140 mm standoff 时，`torch_part` 净空 $> 30\text{ mm}$；当倾斜使激光头保护锥撞击 45° 锐角支管壁时，准确检测 `is_collision == True` 且 `pair_name` 归属 `torch_part`；
3. `test_arm_arm_and_env_collision_detection`：构造双臂交叉相撞构型及下探撞地构型，验证 `arm_arm` 与 `env` 两类碰撞准确报出且返回有效 `closest_pts_world`；
4. `test_review_focus_3_swept_interpolation_catches_mid_segment_collision`（**Review Focus #3**）：构造首尾两状态均无碰撞（净空 $> 40\text{ mm}$）、但中间线性插值路径穿过工件/对侧连杆的 2 点轨迹，断言单点检查虽通过但 `verify_trajectory_clearance` 必报 `is_collision == True`。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_collision.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `primitives.py` and `scene.py`**

核心实现要点：
- `primitives.py`：向量化线段-线段最短距离（Ericson 算法）；胶囊体-三角网格距离先用采样线段点 + `scipy.spatial.cKDTree`（或三角面片 AABB 粗筛 + 精确线段-三角形最小距离）实现毫秒级查询，在计算 `torch_part` 时按 `exclude_center` 与 `exclude_radius_mm = 12.0` 过滤焊点局部面片，并将工件网格预先在工件局部坐标系建立缓存，查询时将胶囊体反变换至工件局部坐标系（避免每步重复变换数千个网格顶点，速度提升 20×！）。
- `scene.py`：按 `fk_link_frames` 动态生成双臂 12 节胶囊体 + 夹爪 + 激光头（外壳+保护锥）胶囊体包络，并与固定双底座/地面/围栏胶囊体/平面联合检查。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_collision.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/collision/ tests/test_collision.py
git commit -m "feat(collision): add vectorized 4-class 3D multi-body collision and sweep checker"
```

---

### Task 5: Core Algorithm 1 — Stage I Global Graph-DP & Stage II Quasi-Periodic $C^2$ B-Spline 12-DOF Refinement

**Files:**
- Create: `src/dualweld_opt/planner/__init__.py`
- Create: `src/dualweld_opt/planner/global_dp.py`
- Create: `src/dualweld_opt/planner/continuous_opt.py`
- Test: `tests/test_planner_dp_and_opt.py`

**Interfaces:**
- Consumes: `CellConfig`, `SeamCurve`, `DualTrajectory` from `dualweld_opt.models`; `DualArmClosedChain` from `dualweld_opt.kinematics.closed_chain`; `DualArmCollisionChecker` from `dualweld_opt.collision.scene`.
- Produces:
  - `DPPlannerConfig`（采样截面数、共享区候选网格、$\phi_{\text{yaw}} / \psi_{\text{torch}} / \alpha_{\text{work}}$ 离散粒度与代价权重）
  - `GlobalDPResult` (`s_grid`, `r_traj`, `q_traj_rad`, `conf1`, `conf2`, `branch1_id`, `branch2_id`, `winding_k1: int`, `start_index: int`, `cost: float`, `feasible: bool`)
  - `solve_global_dp(seam: SeamCurve, grasp_transform: np.ndarray, closed_chain: DualArmClosedChain, checker: DualArmCollisionChecker, *, config: DPPlannerConfig | None = None) -> GlobalDPResult`
  - `ContinuousOptConfig` (`num_ctrl_pts: int = 16`, `num_eval_pts: int = 180`, `max_iter: int = 120`, 权重与安全阈值)
  - `refine_trajectory_continuous(seam: SeamCurve, grasp_transform: np.ndarray, dp_result: GlobalDPResult, closed_chain: DualArmClosedChain, checker: DualArmCollisionChecker, *, config: ContinuousOptConfig | None = None) -> DualTrajectory`（返回密集 12-DOF 连续精修轨迹及完整质检指标：最大闭链位置/姿态残差、最小碰撞净空、最小奇异值、最小 $|q_5|$、最大重力偏差角与 RMS 加速度/Jerk）

- [ ] **Step 1: Write the failing tests (including Review Focus #3 closure & sweep)**

在 `tests/test_planner_dp_and_opt.py` 编写测试覆盖：
1. `test_stage1_global_dp_solves_ortho_and_oblique45_saddle`：在 `Case-1` 和 `Case-2 (ObliqueSaddle45)` 上运行 `solve_global_dp`，断言 `feasible is True`、零碰撞、双臂全程无 `confdata` 切换、$\min |q_{5,1}|, |q_{5,2}| \ge 5^\circ$、且 `ROB_2` J6 严格位于 $[-165^\circ, +165^\circ]$；
2. `test_stage2_continuous_refinement_reduces_jerk_and_holds_closed_chain_gate`：以 Stage I 解热启动 `refine_trajectory_continuous`，断言 Stage II 相对 Stage I 的 12 轴路径 RMS 曲率/Jerk 显著下降（$\ge 25\%$），离线连续闭链相对位置残差 $< 0.05\text{ mm}$、姿态残差 $< 0.05^\circ$、最大重力偏差角 $\le 10^\circ$，且通过 `verify_trajectory_clearance` 连续扫掠零碰撞验收；
3. `test_review_focus_3_quasi_periodic_closure_and_rob1_winding`（**Review Focus #3**）：针对 360° 闭合马鞍缝 `Case-2`，验证精修轨迹首尾（$s=0$ 与 $s=1$）在世界与焊缝 $SE(3)$ 中精确闭合（位置差 $< 0.05\text{ mm}$、姿态差 $< 0.05^\circ$），`ROB_1` 多圈角度增量平滑吸收 $\pm 360^\circ$（允许 `abs(q1[-1, 5] - q1[0, 5])` 接近 $2\pi$ 或整体无跳变且不越 $\pm 400^\circ$），而 `ROB_2` 闭合回原角无缠绕。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_planner_dp_and_opt.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `global_dp.py` and `continuous_opt.py`**

核心实现要点：
- `global_dp.py`：先在共享区中心选定最佳起焊截面（闭合缝按双臂高可操作度截面切开并允许 `ROB_1` 初始 J6 偏置至接近 $-180^\circ$ 为 360° 连续旋转留出充足余量），构建分层 DAG 对所有合法无碰撞 64 分支节点执行向量化矩阵 Viterbi DP（对每层候选节点按成本剪枝保留 Top-$K$ 状态，保证单焊件 Stage I 在 2–6 秒内完成）。
- `continuous_opt.py`：锁定 Stage I 的 `(branch1_id, branch2_id)`，将 $\mathbf{r}(s)$ 分解为普通/周期 $C^2$ 三次 B-spline 加上 $S^1$ 通道的线性绕数项 $2\pi k \cdot s$，通过 `scipy.optimize.minimize(..., method="L-BFGS-B")` 最小化加权 Jerk/加速度/奇异势垒/碰撞势垒/限位势垒/重力角代价；优化后强制对输出轨迹执行 `verify_trajectory_clearance` 与闭链残差检查，若存在局部净空偏紧则自动抬升碰撞势垒权重做一次轻量二次精修。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_planner_dp_and_opt.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/planner/global_dp.py src/dualweld_opt/planner/continuous_opt.py src/dualweld_opt/planner/__init__.py tests/test_planner_dp_and_opt.py
git commit -m "feat(planner): implement Stage I 12-DOF global DP and Stage II quasi-periodic C2 spline refinement"
```

---

### Task 6: 12-DOF C-Space Bi-RRT-Connect Transition/Unwind Planner & Ablation Baselines (`B0`–`B3`)

**Files:**
- Create: `src/dualweld_opt/planner/transition_rrt.py`
- Create: `src/dualweld_opt/planner/baselines.py`
- Test: `tests/test_transition_and_baselines.py`

**Interfaces:**
- Consumes: `CellConfig`, `SeamCurve`, `DualTrajectory` from `dualweld_opt.models`; `DualArmClosedChain`, `DualArmCollisionChecker`, `solve_global_dp`, `refine_trajectory_continuous`.
- Produces:
  - `plan_12dof_transition(q_start: np.ndarray, q_goal: np.ndarray, closed_chain: DualArmClosedChain, checker: DualArmCollisionChecker, *, seed: int = 42, max_iters: int = 1500) -> np.ndarray`（返回经碰撞校验样条捷径平滑后的无碰撞 12-DOF 过渡轨迹，用于 `Case-4` 跨加强筋换焊缝及 360° 焊后安全退绕复位）
  - `plan_weldment_full_cycle(weldment: WeldmentAsset, seams: list[SeamCurve], closed_chain: DualArmClosedChain, checker: DualArmCollisionChecker, *, method: str = "ours", seed: int = 42) -> list[DualTrajectory]`（统一调度 `method in {"b0_single_arm", "b1_decoupled_gravity", "b2_local_clik", "b3_stage1_dp", "ours"}` 返回带段类型标签 `weld / approach / retract / transition / unwind` 的完整工艺段列表）

- [ ] **Step 1: Write the failing tests**

在 `tests/test_transition_and_baselines.py` 编写测试覆盖：
1. `test_12dof_bi_rrt_connect_finds_collision_free_transition_around_rib`：在 `Case-4 (RibbedFrameMulti)` 两焊缝撤离/切入构型之间（直线插值撞加强筋）运行 `plan_12dof_transition`，断言返回路径首尾匹配且 `verify_trajectory_clearance` 零碰撞；同时验证 360° 焊后退绕段成功将 `ROB_1` J6 安全退回初始区间；
2. `test_all_5_methods_run_and_show_expected_ablation_hierarchy_on_oblique45`：在 `Case-2 (ObliqueSaddle45)` 上运行全部 5 种方法，断言 `B0` 重力最大偏差角 $> 60^\circ$（物理无法满足 PA 平焊）、`Ours` 完整通过率 100% 且零碰撞/零奇异，且 `Ours` 在重力角、碰撞净空、奇异裕度与平滑度综合指标上严格优于 `B0`/`B1`/`B2`/`B3`。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_transition_and_baselines.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `transition_rrt.py` and `baselines.py`**

核心实现要点：
- `transition_rrt.py`：12 维联合关节空间 Bi-RRT-Connect（固定种子确定性采样，严格遵守 12 轴软限位与 `ROB_2` 光纤限位，扩展步校验 `verify_trajectory_clearance`）+ 贪心随机捷径剪枝 + 三次样条加密重验。
- `baselines.py`：忠实实现 4 组学术基线（严禁放水造假基线）：
  - `B0 (SingleArm-FixedPart)`：固定工件于工作区最佳静置位姿，由 `ROB_2` 独立寻优跟踪焊缝，如实统计重力偏差角与不可达/碰撞比例；
  - `B1 (Decoupled-GravityOnly)`：`ROB_1` 仅按最小自身旋转满足熔池朝 $+Z$ 翻转，`ROB_2` 再独立逐点取最近 IK，如实记录双臂互碰/奇异/构型翻转；
  - `B2 (Local-CLIK-Nullspace)`：采用相对雅可比 $J_{\text{rel}}$ 阻尼最小二乘伪逆 + 零空间投影梯度 $(I - J_{\text{rel}}^+ J_{\text{rel}})\nabla H(\mathbf{q})$（综合奇异与限位梯度）沿焊缝数值积分；
  - `B3 (Stage1-GlobalDP-Only)`：直接复用 `solve_global_dp` 离散轨迹，跳过 Stage II 精修并在后续 TOPP-RA 阶段使用保守固定降速基线。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_transition_and_baselines.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/planner/transition_rrt.py src/dualweld_opt/planner/baselines.py tests/test_transition_and_baselines.py
git commit -m "feat(planner): add 12-DOF Bi-RRT-Connect transitions and B0-B3 ablation baselines"
```

---

### Task 7: Core Algorithm 2 — 12-DOF Coupled High-Speed Laser TOPP-RA & Bottleneck Attribution

**Files:**
- Create: `src/dualweld_opt/toppra/__init__.py`
- Create: `src/dualweld_opt/toppra/coupled_toppra.py`
- Test: `tests/test_coupled_toppra.py`

**Interfaces:**
- Consumes: `CellConfig`, `DualTrajectory`, `ToppResult` from `dualweld_opt.models`.
- Produces:
  - `solve_coupled_toppra(traj: DualTrajectory, cfg: CellConfig, *, weld_speed_mm_s: float | None = None, conservative_scale: float = 1.0) -> ToppResult`（返回 `s_grid`, `t_grid`, `s_dot`, `s_ddot`, `q_vel_rad_s`, `q_acc_rad_s2`, `rel_tcp_speed_mm_s`, `bottleneck_labels: list[str]`, `const_speed_retention_pct: float`, `total_time_s: float`）
  - `solve_full_cycle_toppra(segments: list[DualTrajectory], cfg: CellConfig, *, weld_speed_mm_s: float | None = None, conservative_scale: float = 1.0) -> list[ToppResult]`（焊接段施加 `weld_speed_mm_s`，空移/进退刀/退绕段自动释放工艺速上限执行纯时间最优 TOPP-RA）

- [ ] **Step 1: Write the failing tests (including Review Focus #4)**

在 `tests/test_coupled_toppra.py` 编写测试覆盖：
1. `test_coupled_toppra_respects_all_12_vel_and_acc_bounds`：对 `Case-2 (ObliqueSaddle45)` 在 $120\text{ mm/s}$ 高速激光焊下运行 `solve_coupled_toppra`，断言全部 12 轴速度 $\le 1.005 \times \dot{q}_{\max}$、加速度 $\le 1.02 \times \ddot{q}_{\max}$、相对焊速 $\le 1.005 \times 120\text{ mm/s}$、时间严格单调递增；
2. `test_oblique45_high_speed_triggers_real_rob1_bottleneck_switching`：验证在 $120\text{–}140\text{ mm/s}$ 下，`Case-2` 鞍峰高曲率段 `bottleneck_labels` 真实出现非平凡的 `ROB1_J*` 瓶颈接管（而不是全段退化为 `100% Laser_ConstSpeed`），且相对保守常速基线（`B3`）总节拍显著缩短；
3. `test_review_focus_4_empty_acc_interval_handled_without_nan`（**Review Focus #4**）：人工构造含极端尖锐二阶导峰值 $q''(s)$ 的测试路径使高速处 $a_{\min}(s, u_{\text{vel}}) > a_{\max}(s, u_{\text{vel}})$，断言求解器动态削低可行速度上包络，输出零 `NaN`、零负平方速度，且每点真实满足全部 12 轴加速度硬边界。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_coupled_toppra.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `coupled_toppra.py`**

核心实现要点：
- 在 $s \in [0, 1]$ 细网格上使用样条精确求导 $\mathbf{q}'(s), \mathbf{q}''(s)$ 与 $\|\mathbf{p}'_{\text{seam}}(s)\|$；
- 对每个离散点先求解最大可行无冲突上包络 $u_{\text{feas}}(s_i) = \sup \{ u \in [0, u_{\max}(s_i)] \mid a_{\min}(s_i, u) \le a_{\max}(s_i, u) \}$（闭式二分/分段线性解析求根，彻底消除 Review Focus #4 风险）；
- 执行前向最大加速积分（带半步梯形/二阶精确相平面约束检验，边界 $u(0)=0$）与后向最大减速积分（边界 $u(1)=0$），随后积分 $t(s) = \int \frac{2}{\sqrt{u_i}+\sqrt{u_{i+1}}} ds$，并按归一化裕度最小项输出逐点 `bottleneck_labels`（`Laser_ConstSpeed` / `ROB1_J1..6_Vel/Acc` / `ROB2_J1..6_Vel/Acc`）。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_coupled_toppra.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/toppra/ tests/test_coupled_toppra.py
git commit -m "feat(toppra): implement 12-DOF coupled high-speed laser TOPP-RA with bottleneck attribution"
```

---

### Task 8: ABB OmniCore MultiMove Coordinated Active-Timing RAPID Compiler, Calibration Harness & VC Log Parser

**Files:**
- Create: `src/dualweld_opt/rapid/__init__.py`
- Create: `src/dualweld_opt/rapid/emitter.py`
- Create: `src/dualweld_opt/rapid/vc_calibration.py`
- Test: `tests/test_rapid_and_vc.py`

**Interfaces:**
- Consumes: `CellConfig`, `DualTrajectory`, `ToppResult` from `dualweld_opt.models`; `DualArmClosedChain`.
- Produces:
  - `RapidBundle` (`rob1_module: str`, `rob2_module: str`, `sync_count: int`, `segment_manifest: list[dict]`)
  - `compile_multimove_rapid(segments: list[DualTrajectory], topp_results: list[ToppResult], cfg: CellConfig, *, case_id: str, timing_mode: str = "time_t") -> RapidBundle`（支持 `timing_mode="time_t"` 主动下发 `\T := dt_i` 或 `"speeddata"` 分段速度；自动自适应重采样同步路点、钳制 `zonedata`、写入 `AccSet`、`WorldZones` 互锁、`ClkRead` 遥测与同步 `ERROR` 处理器）
  - `compile_batch_timing_rapid(case_bundles: dict[str, tuple[list[DualTrajectory], list[ToppResult]]], cfg: CellConfig) -> RapidBundle`（将多案例+基线打包为 1 份 MultiMove 双任务测时程序，实现 1 次人工审批测出全量真实 VC 节拍）
  - `generate_fk_calibration_rapid(cfg: CellConfig, *, num_points: int = 20, seed: int = 7) -> tuple[RapidBundle, dict]`（生成 20 点静态 `CalcRobT` 双臂标定 + 轻量动态加速度阶跃试探程序）
  - `export_station_manifest(weldment: WeldmentAsset, cfg: CellConfig, out_dir: Path) -> Path`（输出标准 `station_manifest.json` 供外部 MCP Host 消费）
  - `parse_vc_timing_log(log_text: str) -> dict[str, dict[str, float]]`（解析 OmniCore OutputWindow/EventLog 中的 `DUALWELD_TIMING` 标记行）

- [ ] **Step 1: Write the failing tests (including Review Focus #5)**

在 `tests/test_rapid_and_vc.py` 编写测试覆盖：
1. `test_single_case_and_batch_rapid_sync_integrity`：编译 `Case-2` 单案例与 4 焊件批处理双任务模块，断言 `T_ROB1` 与 `T_ROB2` 均包含配对的 `SyncMoveOn` / `SyncMoveOff`、`task_list`、`AccSet`、`WorldZones`（`WZBoxDef`/`WZLimSup`）、`ClkRead` 与 `ERROR` 处理器，且两个模块中的 `\ID:=<n>` 序列**100% 逐一相等**；
2. `test_review_focus_5_duplicate_point_filtering_and_zone_clamping`（**Review Focus #5**）：向编译器注入含 $< 0.2\text{ mm}$ 重复路点和超小段长（$0.8\text{ mm}$）的轨迹，断言退化重复点被自动过滤合并、输出自定义 `zonedata` 半径严格满足 $\le \min(0.5\text{ mm},\, 0.35 \Delta s_{\min})$、绝不出现零/负 `\T` 时长，且若强行构造失配任务数据必抛出明确 `ValueError`；
3. `test_calibration_generator_and_vc_log_parser`：校验 20 点标定模块结构完整，并喂入模拟 OmniCore `DUALWELD_TIMING` 与 `DUALWELD_CAL` 输出日志，验证 `parse_vc_timing_log` 准确提取各案例与各工艺段真实节拍。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_rapid_and_vc.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `emitter.py` and `vc_calibration.py`**

核心实现要点：
- `emitter.py`：在 `SyncMoveOn` 内，由 `T_ROB1` 与 `T_ROB2` 以同步采样索引列表共享严格递增的整数 `\ID`，每段计算精确 `dt_i = max(t_{i+1} - t_i, 0.02)` 秒并写入 `\T:=dt_i`（保证符合 ABB 最小指令时间步与前瞻要求），起止/工艺切换点使用 `fine`，连续高速段按局部最小段长自适应生成自定义小半径 `zonedata`（`<= min(0.5, 0.35 * min_seg_mm)`）；同时支持按配置切换 `wobj` 同步模板（移动 `wobj_part_rob1` `ufprog:=FALSE, ufmec:="ROB_1"` 或经 VC 实测核准的同步坐标模板），内置语法预检器防止括号/分号/超长行或 ID 失配。
- `vc_calibration.py`：生成带结构化 `TPWrite "DUALWELD_TIMING|..."` 与 `TPWrite "DUALWELD_CAL|..."` 标记的例程及对应解析正则，确保 Task 10 真控制器实测数据无手工抄录误差。

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run --python 3.12 pytest tests/test_rapid_and_vc.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/rapid/ tests/test_rapid_and_vc.py
git commit -m "feat(rapid): add active-timing OmniCore MultiMove compiler, calibration harness, and VC log parser"
```

---

### Task 9: 5×4 Ablation Benchmark Suite, Plotly 3D Interactive HTML Animation, Matplotlib Paper Plots & CLI

**Files:**
- Create: `src/dualweld_opt/benchmarks/__init__.py`
- Create: `src/dualweld_opt/benchmarks/runner.py`
- Create: `src/dualweld_opt/viz/__init__.py`
- Create: `src/dualweld_opt/viz/plotly_3d.py`
- Create: `src/dualweld_opt/viz/paper_plots.py`
- Create: `src/dualweld_opt/cli.py`
- Test: `tests/test_benchmarks_viz_cli.py`

**Interfaces:**
- Consumes: `geometry`, `kinematics`, `collision`, `planner`, `toppra`, `rapid` 全部上游公开接口。
- Produces:
  - `run_ablation_benchmark(cfg: CellConfig, out_dir: Path, *, cases: list[str] | None = None, methods: list[str] | None = None, speed_sweep_mm_s: list[float] = [80.0, 100.0, 120.0, 140.0]) -> dict`（输出 `benchmark_summary.json`、`ablation_table.csv`、`ablation_table.md` 中文论文表格与速度灵敏度数据）
  - `export_interactive_3d_html(weldment: WeldmentAsset, segments: list[DualTrajectory], topp_results: list[ToppResult], closed_chain: DualArmClosedChain, checker: DualArmCollisionChecker, out_html: Path) -> Path`（单文件自包含交互式 3D 双臂空中协同动画 + 12 轴曲线/瓶颈彩带/奇异度联动 HTML）
  - `generate_paper_figures(benchmark_json: Path, out_dir: Path, *, vc_timing_json: Path | None = None) -> list[Path]`（输出 300 DPI 中文论文高清图 1–4 的 `.png` 与 `.svg`；图 4 支持接入真实 VC 节拍 JSON，离线无 VC 时自动标注并输出预测对比图）
  - `cli.py`：`dualweld-opt plan / bench / viz / export-rs / parse-vc-log` 五个清晰子命令。

- [ ] **Step 1: Write the failing tests**

在 `tests/test_benchmarks_viz_cli.py` 编写测试覆盖：
1. `test_benchmark_runner_and_paper_plots_end_to_end`：在临时目录运行子集 Benchmark（至少覆盖 `Case-2` 与 5 种方法 + 速度扫描），验证 `benchmark_summary.json`、`ablation_table.md` 以及 4 张 300 DPI PNG/SVG 论文图全部生成且非空；
2. `test_plotly_interactive_3d_html_generation`：为 `Case-2` 生成单文件交互 HTML，验证文件包含 3D 动画帧滑块、双臂/焊件轨迹数据与中文诊断子图标题；
3. `test_cli_entry_points`：通过子进程运行 `uv run --python 3.12 dualweld-opt --help` 与 `plan --case case2_oblique_saddle45 --out <tmp>`，断言退出码为 0 并生成预期 RAPID/JSON/HTML 产物。

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --python 3.12 pytest tests/test_benchmarks_viz_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `runner.py`, `plotly_3d.py`, `paper_plots.py`, and `cli.py`**

核心实现要点：
- `paper_plots.py`：自动检测 Windows/Linux 常见中文字体（`Microsoft YaHei` / `SimHei` / `Noto Sans CJK SC`）并配置 `axes.unicode_minus = False`，统一采用学术顶刊配色（色盲友好、无杂乱边框、清晰数值标注与单位），同时导出 300 DPI PNG 与矢量 SVG；
- `plotly_3d.py`：在单 HTML 中集成 3D 双臂骨架/焊件网格动画帧（降采样至 60–90 帧保持流畅与单文件体积 $< 8\text{ MB}$）与下方 2×2 同步诊断子图（12 轴关节角 + `ROB_2` 线缆红线、相对焊速与 TOPP-RA 瓶颈归因彩带、双臂 $\sigma_{\min}$ & $|q_5|$、4 类碰撞净空曲线）。

- [ ] **Step 4: Run full offline test suite & generate full 5×4 Benchmark**

Run:
```powershell
uv run --python 3.12 pytest -v
uv run --python 3.12 dualweld-opt bench --out artifacts/benchmark
uv run --python 3.12 dualweld-opt viz --case case2_oblique_saddle45 --out artifacts/viz
```
Expected: 全量单元测试 100% PASS，完整 5 方法 × 4 焊件消融结果、论文图 1–3 与 `Case-2` 交互式 3D HTML 报告全部落盘且数据呈现清晰的学术消融梯度。

- [ ] **Step 5: Commit**

```bash
git add src/dualweld_opt/benchmarks/ src/dualweld_opt/viz/ src/dualweld_opt/cli.py tests/test_benchmarks_viz_cli.py
git commit -m "feat(bench-viz-cli): add 5x4 ablation benchmark, Plotly 3D animation, paper plots, and CLI"
```

---

### Task 10: RobotStudio 2026 Live MultiMove VC Verification, Hero Video Capture & Thesis-Grade Documentation

**Files:**
- Create: `docs/math-formulation.md`（全中文硕士论文级数学公式推导：闭链流形、Pieper 8 分支、准周期 B-spline、12-DOF 相平面 TOPP-RA）
- Create: `docs/robotstudio-multimove-guide.md`（OmniCore RW 8.3.1 MultiMove Coordinated 双机建站、20 点标定、批测与录屏复现指南）
- Create: `README.md`（GitHub 简历主页：项目亮点、核心架构图、双臂空中协同焊接 GIF、5×4 消融表、论文图表展示与 3 条命令零门槛复现）
- Archive: `artifacts/rapid/`（经 VC 零错误校验的 `T_ROB1`/`T_ROB2` 模块）、`artifacts/vc_verification/`（20 点标定报告、VC 批测日志、图 4 实测一致图、多视角高清截图、MP4 视频与 GitHub GIF）

**Interfaces:**
- Consumes: Task 8 导出的 `station_manifest.json`、标定/批测/英雄案例 `T_ROB1`/`T_ROB2` RAPID 与 `.stl` 资产；本机外部 MCP Host 所连接的 ABB RobotStudio 2026 官方 `robotstudio` MCP。
- Produces: 真实 OmniCore MultiMove VC 零偏差标定记录、真实 4 焊件 `Ours` vs `B3` 节拍一致性图 4、英雄难例零报错仿真取证与完整 GitHub 展示仓库。

- [ ] **Step 1: 征得用户确认并建立 `IRB 2600-20/1.65` + `IRB 1600-10/1.45` MultiMove Coordinated 虚拟工作站**

向用户明确说明需在 RobotStudio 2026 桌面端创建 `IRB 2600-20/1.65` + `IRB 1600-10/1.45`（OmniCore RW `8.3.1` + `MultiMove Coordinated` + `World Zones`）空站并开启 MCP；确认就绪后由官方 `robotstudio` MCP 接管基座定位（`(0, -850, 0)` 与 `(0, +850, 0)`）与 3D 焊件/夹具/激光头/围栏导入。

- [ ] **Step 2: 阶段 1 — 执行 20 点静态双臂 FK 标定 + 动态加速度校验**

通过 `rapid_check_module_syntax` 校验双任务标定代码（0 错误），经用户确认 UI Diff + `Apply All` 运行标定；解析 `DUALWELD_CAL` 日志，核实双臂 FK 误差 $< 0.05\text{ mm}$ / $< 0.01^\circ$（若发现零点符号/偏置细微差异，立即校准 `config.py` 并重跑 `pytest` 与离线 Benchmark 锁死零偏差）。

- [ ] **Step 3: 阶段 2 — 执行 4 焊件批处理 VC 节拍实测（1 次人工审批）并生成最终图 4**

下发 `compile_batch_timing_rapid` 生成的双任务批测程序，经 1 次 UI Diff 确认 + `Apply All` 运行；用 `dualweld-opt parse-vc-log` 解析全部案例 `Ours` 与 `B3` 真实 VC 节拍并重绘最终 300 DPI 图 4（离线预估 vs VC 实测一致性散点图 + `Ours` vs `B3` 真机节拍对比图）。

- [ ] **Step 4: 阶段 3 — 英雄难例 `Case-2 (ObliqueSaddle45)` 全周期 3D 协同焊接零报错仿真与录屏（1 次人工审批）**

将 `Case-2` 高精 3D 马鞍相贯管挂接至 `ROB_1` 夹具、激光焊头挂接至 `ROB_2` 法兰，校验并通过 1 次审批运行完整 360° 空中协同高速激光焊 + 退绕复位；核实虚拟控制器 `errors = 0, fatal errors = 0`，采集多视角截图、合成 1080p/720p MP4 与 GitHub README 嵌入式 GIF 归档至 `artifacts/vc_verification/`。

- [ ] **Step 5: 撰写硕士毕设级全中文文档（`README.md`、`docs/math-formulation.md`、`docs/robotstudio-multimove-guide.md`）并终验**

运行全量回归验收：
```powershell
uv run --python 3.12 pytest -v
git status
```
Expected: 全部单测 100% PASS，`git status` 干净无 `.rsuser`/缓存/VC 运行时垃圾文件，所有 README 链接与图片路径有效。

- [ ] **Step 6: Final Commit**

```bash
git add README.md docs/ artifacts/
git commit -m "docs: add thesis math formulation, RS MultiMove verification artifacts, and portfolio README"
```

---

## Self-Review Check Summary

1. **Spec 覆盖完整性**：设计文档第 1–6 节全部硬性指标（零 LLM、异构双臂官方参数与 `ROB_2` $\pm 165^\circ$ 线缆限位、外部 `.stl`/`.obj` 双模式提取 + 4 内置焊件、Bishop 标架、PA 重力流形降维、Stage I 全局 DP + Stage II 准周期 $C^2$ B-spline、12-DOF Bi-RRT-Connect、高速激光焊 120 mm/s 耦合 TOPP-RA 与瓶颈归因、主动 `\T`/`speeddata` + 防 `50024` 小圆角 `zonedata` 编译、5×4 消融 + Plotly 3D HTML + 4 张中文论文图、RobotStudio 2026 三阶段真控制器实测）均 100% 映射至 Task 1–10，无任何遗漏。
2. **接口一致性核对**：全部跨任务符号（`CellConfig`, `load_cell_config`, `WeldmentAsset`, `SeamCurve`, `DualArmClosedChain`, `DualArmCollisionChecker`, `verify_trajectory_clearance`, `solve_global_dp`, `refine_trajectory_continuous`, `plan_12dof_transition`, `solve_coupled_toppra`, `compile_multimove_rapid`, `compile_batch_timing_rapid`, `parse_vc_timing_log`）前后命名与签名完全统一。
3. **Review Focus 钉死**：5 大隐蔽机器人学失效模式全部转化为显式具名单元测试并绑定至各自负责 Task。
