# ABB RobotStudio 2026 + OmniCore RW 8.3.1 MultiMove 建站、标定与验收手册

> 本手册面向 `DualWeld-Opt` 的真控制器（Virtual Controller）闭环验证，详细记录从桌面端双机空站搭建、Official MCP RAPID 下发审批避坑，到三阶段真控制器标定、4 算例批测回填与 `Case-2` 零报错仿真录屏的全套操作规程。

---

## 1. 本机软件与系统选项前提

在执行本手册流程前，请确认本机已满足以下已核实环境条件：

| 组件 / 选项 | 要求版本 / 代号 | 备注 |
|---|---|---|
| **RobotStudio** | `ABB RobotStudio 2026.4.1`（`26.4.11940.1`，Premium，`.NET 10`） | 桌面端已启用内置 MCP 服务 |
| **控制器系统** | `OmniCore RobotWare 8.3.1`（`8.3.0.1`） | 安装于本机 `%LOCALAPPDATA%\ABB\RobotWare` |
| **必选系统选项** | `3102-1 MultiMove Coordinated` + `3114-1 Multitasking`（`3108-1 World Zones` 可选） | 支撑 `SyncMoveOn` 与协调移动 `wobj`；若控制器使用 `3043-11 SafeMove` 且未勾选 `3108-1`，导出时加 `--no-wz` 即可 |
| **持件臂 `ROB_1`** | `IRB 2600-20/1.65 Type C` | 装夹 `tGripper`（12 kg 工件+旋转夹具，TCP `[0, 0, 140] mm`） |
| **焊枪臂 `ROB_2`** | `IRB 1600-10/1.45` | 装夹 `tLaserHead`（4.5 kg 45° 光纤激光头，TCP `[120, 0, 260] mm`） |
| **Python 离线链** | `uv` + Python `>=3.12,<3.14` | 避开系统全局 Python 3.15.3；`DualWeld-Opt` 保持与 Named Pipe 零耦合 |

> **为什么需要桌面端手动建空站？**
> RobotStudio 2026 内置官方 MCP（`RobotStudio.Mcp.Bridge.exe`，通过 Named Pipe `RobotStudio.Mcp.Transport` 通信）不包含「新建双机 MultiMove 空站 / 创建虚拟控制器」工具。因此首次建站需由人工在桌面端完成双机空站与控制器初始化，随后即可由 MCP Host 接管 3D 资产导入、RAPID 下发与仿真运行。

---

## 2. 桌面端新建双机空站与基座布局

### 2.1 生成最新离线交付包

在工作站构建前，先在 `dualweld-opt` 仓库根目录导出完整的清单、STL 网格、20 点标定程序、单案例程序与 4 算例批测程序：

```bash
# 若虚拟控制器未启用 3108-1 World Zones 且 MultiMove 共享任务坐标系位于 ROB_2 基座（From Layout 实测）：
uv run --python 3.12 dualweld-opt export-rs --case case2_oblique_saddle45 --batch --no-wz --task-frame rob2_base --out artifacts/rs_export
```

导出结果核对（参考 [station_manifest.json](../artifacts/rs_export/station_manifest.json)）：
- `artifacts/rs_export/calibration/T_ROB{1,2}/Module1.mod` + `calibration_ref.json`（20 点静态标定 + 串行动态探测）
- `artifacts/rs_export/batch_timing/T_ROB{1,2}/Module1.mod` + `batch_manifest.json`（4 算例共 `1479` 个同步点位）
- `artifacts/rs_export/rapid/T_ROB{1,2}/Module1.mod`（`Case-2` 英雄难例 `271` 个同步点位）
- `artifacts/rs_export/meshes/main_pipe.stl` & `branch_pipe.stl`

### 2.2 桌面端建站与坐标配置步骤

1. 打开 **ABB RobotStudio 2026**，选择 **空工作站（Empty Station）**。
2. 从 ABB 模型库分别导入两台机械臂并确认模型型号：
   - 机械臂 1（重命名为 `ROB_1`）：`IRB 2600-20/1.65`
   - 机械臂 2（重命名为 `ROB_2`）：`IRB 1600-10/1.45`
3. 在站内设置两台机械臂的**世界坐标系基座位置与朝向**（与 [configs/cell_default.yaml](../configs/cell_default.yaml) 严格一致，双机间距 `1700 mm`，相向对视共享中央灵巧区）：

| 机械单元 | 对应 RAPID 任务 | 世界位置 `(X, Y, Z)` (mm) | 世界姿态 `(Rx, Ry, Rz)` (°) |
|---|---|---|---|
| `ROB_1` (`IRB 2600-20/1.65`) | `T_ROB1` | `(0.0, -850.0, 0.0)` | `(0.0, 0.0, +90.0)` |
| `ROB_2` (`IRB 1600-10/1.45`) | `T_ROB2` | `(0.0, +850.0, 0.0)` | `(0.0, 0.0, -90.0)` |

4. 创建虚拟控制器系统：**控制器 → 从布局创建系统（From Layout）**，选择 **OmniCore RobotWare 8.3.1**，在系统选项（System Options）中务必勾选：
   - **`MultiMove Coordinated`**（`mrss`）
   - **`World Zones`**（`wz`）
   确认运动任务映射为 `T_ROB1 -> ROB_1`、`T_ROB2 -> ROB_2`，等待虚拟控制器启动至绿色 `Running` 状态。
5. 开启内置 MCP：进入 **文件 → 选项 → MCP**，勾选 **启用 MCP**，确认状态栏不再显示 `Disabled` 或 `McpServerBlocked`。

---

## 3. Official MCP 审批要点与 RAPID 安全/避坑规范

在使用外部 MCP Host 通过 `robotstudio` MCP 写入或运行双任务 RAPID 前，务必遵守以下四条硬规程：

1. **写前先读与语法预检（`rapid_check_module_syntax`）**
   - 每次覆盖编辑器模块前，先通过 `rapid_get_module_text` 确认目标任务名（`T_ROB1` / `T_ROB2`）及模块名（`Module1`），并先调用 `rapid_check_module_syntax` 核验零语法错误（尤其首次接入确认 `PERS wobjdata wobj_part_rob1 := [FALSE, FALSE, "ROB_1", [[0,0,0],[1,0,0,0]], [[0,0,0],[1,0,0,0]]];` 在 OmniCore RW 8.3.1 中通过校验）。
2. **UI Diff 3 分钟审批与强制 `Apply All (Ctrl+Shift+S)`**
   - 调用 `rapid_set_open_module_text` 时，RobotStudio 会弹出 **RAPID UI Diff 审批窗口**（等待人工点击确认；超时 **3 分钟** 将引发 MCP 调用失败）。
   - **关键陷阱**：点击确认 Diff 后**仅更新 RAPID 编辑器缓冲区，并未提交至 OmniCore 虚拟控制器**！必须在 RobotStudio 顶部功能区点击 **RAPID → 应用 → 全部应用（Apply All / `Ctrl+Shift+S`）**，并再次调用 `rapid_get_module_text` 确认控制器侧代码与目标一致后，方可重置程序指针（PP to Main）并启动仿真。
3. **`WorldZones` 临时区域重复运行清理机制**
   - 若在 `main()` 中直接声明 `WZLimSup \Stat`（静态世界区域），第二次点击仿真运行会触发区域重定义冲突报错。
   - `DualWeld-Opt` 编译器统一在 `SetupWorldZones()` 中使用 `VAR wztemporary wz_shared;` + `WZBoxDef \Outside, vol_shared, pWzLow, pWzHigh;` + `WZLimSup \Temp, wz_shared, vol_shared;`，并在入口与 `main()` 结束处通过 `bWZActive` 状态标志配合 `WZFree wz_shared;` 自动释放临时区域，保证 VC 可无限次重复运行（注：若需产线级永久硬互锁，可将 `wzstationary / WZLimSup \Stat` 版本绑定至 OmniCore `POWER_ON` 事件）。
   - 两组基座局部安全包围盒已自动由世界围栏 `[-1600, 1600] × [-1800, 1800] × [0, 2200] mm` 换算为 `pWzLow := [-950.0, -1600.0, 0.0]` 与 `pWzHigh := [2650.0, 1600.0, 2200.0]`。
4. **MultiMove `ERROR` 处理禁用 `TRYNEXT`**
   - 双任务 `SyncMoveOn` 异常中断时禁止在 `main()` 或子程序的 `ERROR` 块中使用 `TRYNEXT`。编译器已在双任务 `ERROR` 块中强制生成 `SetLaserPower FALSE`（仅 `T_ROB2`）+ `StopMove;` + `ClearPath;` + `Stop \AllMoveTasks;`，确保任一臂触发异常时同步停光与清路径安全停机。
5. **实测避坑总结（OmniCore RW 8.3.1 真机经验）**
   - **共享任务坐标系（Shared Task Frame）**：使用 RobotStudio「从布局创建系统」生成 MultiMove 控制器时，`T_ROB1` 与 `T_ROB2` 共享同一套 `wobj0` 任务坐标系，其原点默认落在站内首个导入机械臂的基座上（实测 `IRB 1600` 先导入时，共享 `wobj0` 位于 `ROB_2` 基座 `(0, +850, 0), Rz = -90°`）。导出时通过 `--task-frame rob2_base` 将 `T_ROB1` 的 `wobj0` 目标点精准映射至共享任务系，而 `T_ROB2` 在 `wobj_part_rob1`（附着于 `ROB_1` 法兰）下的目标点天然与任务系无关；
   - **`HOME:` 文件遥测替代 `TPWrite` 抓取**：RobotStudio 2026 中 `TPWrite` 仅输出至 Virtual FlexPendant，不会出现在 MCP `outputwindow_list_messages` 或事件日志中。`DualWeld-Opt` 标定与焊接模块已内置 `WriteLog` 双写机制，在 `TPWrite` 的同时同步落盘至 `Controller1/HOME/dualweld_{cal,timing}_rob{1,2}.log`（均位于 `SyncMoveOn..SyncMoveOff` 锁步块之外，零时序抖动）；
   - **大模块加载策略**：对于 `3,500+` 行（`~360 KB`）的 4 算例批测模块，推荐在 RobotStudio RAPID 树中右键 `Module1 -> Load Module` 直接从磁盘加载后按 `Ctrl+Shift+S`（Apply All），10 秒即可完成且可彻底规避 MCP UI Diff 3 分钟超时。

---

## 4. 三阶段真控制器实测验收流程

### 阶段 1：20 点静态 `CalcRobT` 零偏差标定 + 串行动态加速度试探

1. **下发标定模块**（1 次 UI Diff 审批 + `Apply All`）：
   - 将 [calibration/T_ROB1/Module1.mod](../artifacts/rs_export/calibration/T_ROB1/Module1.mod) 与 [calibration/T_ROB2/Module1.mod](../artifacts/rs_export/calibration/T_ROB2/Module1.mod) 分别加载至 `T_ROB1` 与 `T_ROB2`。
2. **执行与安全逻辑**：
   - `RunFkCalibration()` 对 20 组随机内部无奇异关节角执行 `CalcRobT(jCal_i, tool\WObj:=wobj0)`，向 OutputWindow 打印 `DUALWELD_CAL|ROB1/ROB2|idx|POS/ORI|...`；
   - `RunDynAccProbe()` 施加 `AccSet 60, 60;`，两臂先移至各自外摆安全停泊位 `jDynBase = [90, -30, -15, 0, 45, 0]`（`ROB_1` 摆向 $-X$、`ROB_2` 摆向 $+X$），随后通过 `WaitSyncTask sync_dyn_r1_beg / sync_dyn_r1_end / sync_dyn_r2_end` **严格串行**完成各自 `J1..J6` $+15^\circ$ 阶跃（`v1000`），输出 `DUALWELD_DYN|ROB1/ROB2|J1..J6|<sec>`，确保动态测试全程零互碰。
3. **日志解析与精度核验**：
   将输出日志保存为 `out/vc_cal_log.txt`，运行：
   ```bash
   uv run --python 3.12 dualweld-opt parse-vc-log --cal --log out/vc_cal_log.txt --out out/vc_cal_parsed.json
   ```
   与 [calibration_ref.json](../artifacts/rs_export/calibration/calibration_ref.json) 逐点比对，验收门槛为：**位置误差 $< 0.05\text{ mm}$、姿态误差 $< 0.01^\circ$**，且动态步进运行不触发控制器动力学降频告警。

### 阶段 2：单次审批 4 焊件批测程序 + 回填图 4

1. **下发批测模块**（仅需 1 次 UI Diff 审批 + `Apply All`）：
   - 将 [batch_timing/T_ROB1/Module1.mod](../artifacts/rs_export/batch_timing/T_ROB1/Module1.mod) 与 [batch_timing/T_ROB2/Module1.mod](../artifacts/rs_export/batch_timing/T_ROB2/Module1.mod) 加载至双任务。
   - 程序内依次串联 `RunCase_case1_ortho_saddle`、`RunCase_case2_oblique_saddle45`、`RunCase_case3_curved_manifold` 与 `RunCase_case4_ribbed_frame_multi`（共 `1479` 个 `\ID` 同步运动段），每段均由 `ClkRead` 精确采集真实仿真时间并输出 `DUALWELD_TIMING|<case_id>|<seg_idx|TOTAL>|<type>|<sec>`。
2. **全周期运行与日志回填**：
   重置 PP 至 `main` 并运行至结束，将 OutputWindow 文本保存为 `out/vc_batch_timing.txt`，执行：
   ```bash
   uv run --python 3.12 dualweld-opt parse-vc-log --log out/vc_batch_timing.txt --out artifacts/benchmark/vc_timing.json
   uv run --python 3.12 dualweld-opt bench --vc-timing artifacts/benchmark/vc_timing.json --out artifacts/benchmark
   ```
   脚本将自动读取 `vc_timing.json` 中的实测 `total_s`，重新绘制并覆盖 [fig4_vc_timing_validation.png](../artifacts/benchmark/fig4_vc_timing_validation.png)（散点落入 `±5%` 误差带即证明 TOPP-RA 速度剖面在真实 OmniCore 控制器上 100% 动力学可执行）。
   > **校准口径提示**：`DUALWELD_TIMING|...|TOTAL|cycle`（`clkCase`）覆盖段间 `MoveAbsJ`、`WaitSyncTask`、`SyncMoveOn/Off` 与 `TPWrite` 通信开销，因此在与图 4 对标时会略高于 `sum(clkSeg)` 及离线预测的 `ToppResult.total_time_s` 之和。

### 阶段 3：`Case-2` 45° 斜交马鞍管 3D 挂接与全周期 0 error / 0 fatal 仿真录屏

1. **3D 几何体与工具挂接**：
   - 将 [main_pipe.stl](../artifacts/rs_export/meshes/main_pipe.stl) 与 [branch_pipe.stl](../artifacts/rs_export/meshes/branch_pipe.stl) 导入 RobotStudio，组合后按 [station_manifest.json](../artifacts/rs_export/station_manifest.json) 中 `grasp_transform_4x4`（即相对 `ROB_1` 法兰系 `tool0` 平移 `(0, 0, +304.0) mm`）刚性附加（Attach）至 `ROB_1` 夹具 `tGripper`；
   - 将 45° 倾斜光纤激光焊头几何体附加至 `ROB_2` 法兰，核对 TCP 工具数据 `tLaserHead` 与配置一致。
2. **下发英雄难例程序并全周期运行**（1 次 UI Diff 审批 + `Apply All`）：
   - 加载 [rapid/T_ROB1/Module1.mod](../artifacts/rs_export/rapid/T_ROB1/Module1.mod) 与 [rapid/T_ROB2/Module1.mod](../artifacts/rs_export/rapid/T_ROB2/Module1.mod)（含 `approach -> weld -> retract -> unwind` 四段共 `271` 个 `\ID` 同步指令，其中焊接段 `160` 步，`zonedata = 0.400 mm`）；
   - 启动全周期仿真，核查 EventLog 确认：**`errors = 0`、`fatal errors = 0`**、无 `50024 Corner path failure` 告警，且 `Case-2` 360° 焊接过程中 `ROB_1` 平滑完成连续回转、退绕段安全复位。
3. **多媒体取证归档与实测结果（已完成验收）**：
   - 全部三阶段真控制器实测产物已归档至 `artifacts/vc_verification/`：
     - Stage 1 标定报告：[calibration_report.json](../artifacts/vc_verification/calibration_report.json)（`ROB_1` 最大 `0.0175 mm / 0.00122°`，`ROB_2` 最大 `0.0170 mm / 0.00160°`，12 轴动态试探全通过）；
     - Stage 2 批测日志与图 4 回填：[vc_timing.json](../artifacts/vc_verification/vc_timing.json)（`9.708 / 9.640 / 14.380 / 25.044 s`，`1,479` 步 `0` 错误 / `0` 告警；由 `MOC.cfg: -std_servo_queue_time 0.193536 s` 解释每段末 `fine` 队列刷新开销，扣除后纯焊缝净误差 `+3.3% ~ +5.0%`）；
     - Stage 3 Hero Case-2 多媒体取证：[hero_case2_multimove.gif](../artifacts/vc_verification/hero_case2_multimove.gif)、[hero_case2_multimove.mp4](../artifacts/vc_verification/hero_case2_multimove.mp4)、[hero_case2_diagonal.png](../artifacts/vc_verification/hero_case2_diagonal.png)、[hero_case2_weld_closeup.png](../artifacts/vc_verification/hero_case2_weld_closeup.png) 与 [hero_case2_storyboard.png](../artifacts/vc_verification/hero_case2_storyboard.png)。
