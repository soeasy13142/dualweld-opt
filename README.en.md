<div align="center">

# DualWeld-Opt

**Heterogeneous Dual-Arm 12-DOF Closed-Chain Laser Welding Planning & ABB MultiMove Simulation**
`IRB 2600-20/1.65` (Workpiece Carrier) × `IRB 1600-10/1.45` (45° Fiber Laser Head) · OmniCore RW 8.3.1

[简体中文](./README.md) | **English**

[![Release: v1.0.0](https://img.shields.io/badge/Release-v1.0.0-2ea44f.svg)](https://github.com/soeasy13142/dualweld-opt/releases/tag/v1.0.0)
[![CI](https://github.com/soeasy13142/dualweld-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/soeasy13142/dualweld-opt/actions/workflows/ci.yml)
[![ABB RobotStudio 2026](https://img.shields.io/badge/ABB%20RobotStudio-2026.4.1-E30613)](./docs/robotstudio-multimove-guide.md)
[![OmniCore MultiMove](https://img.shields.io/badge/OmniCore-RW%208.3.1%20MultiMove-0052CC)](./artifacts/rs_export/)
[![Live VC](https://img.shields.io/badge/Live%20VC-0%20Errors%20%7C%201%2C479%20SyncMoves-16A34A)](./artifacts/vc_verification/vc_timing.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)

<br />

<img src="./artifacts/vc_verification/hero_case2_multimove.gif" alt="ABB RobotStudio 2026 Dual-Arm MultiMove Live Simulation" width="90%" />

<sub><strong>Live ABB RobotStudio 2026 Simulation (Case-2 45° Oblique Saddle Pipe)</strong>: <code>IRB 2600</code> continuously rolls the weldment 360° mid-air while <code>IRB 1600</code> tracks the seam in gravity-aligned PA flat welding orientation (OmniCore VC cycle: <code>9.640 s</code>, <code>0 Errors</code>).<br />
<a href="https://soeasy13142.github.io/dualweld-opt/artifacts/viz/case2_oblique_saddle45_ours_3d.html">Open Interactive 3D Viewer (GitHub Pages)</a> · <a href="./artifacts/vc_verification/hero_case2_multimove.mp4">Download HD MP4</a></sub>

</div>

---

## Overview

Welding 360° spatial pipe intersections or undulating 3D manifolds with a single fixed-part 6-DOF robot causes weld-pool gravity deviations above 60° and frequent collisions.

**DualWeld-Opt** is a fully deterministic 12-DOF planning and offline programming pipeline for heterogeneous dual-arm laser welding: it extracts seams directly from 3D `.stl`/`.obj` assemblies, plans collision-free 12-DOF coordinated trajectories under PA gravity (`≤ 10°`) and fiber-umbilical limits (`ROB_2 J6 ∈ [-165°, +165°]`), computes time-optimal velocity profiles via 12-DOF coupled TOPP-RA, and compiles ready-to-run **ABB OmniCore RW 8.3.1 MultiMove** RAPID programs verified live in RobotStudio 2026.

### Verified Metrics

| Metric | Live Result | Evidence |
| --- | --- | --- |
| **Live VC Kinematic Calibration (20-pt `CalcRobT`)** | `ROB_1`: max **`0.0175 mm / 0.0012°`**, `ROB_2`: max **`0.0170 mm / 0.0016°`** | [`calibration_report.json`](./artifacts/vc_verification/calibration_report.json) |
| **4-Case Continuous MultiMove Execution** | **`1,479` synchronized `MoveL \ID \T`** moves, **`0 Errors / 0 Warnings`** | [`vc_timing.json`](./artifacts/vc_verification/vc_timing.json) |
| **VC Timing Fidelity (120 mm/s Laser Weld)** | `9.71 / 9.64 / 14.38 / 25.04 s`; **`+3.3% ~ +5.0%`** net weld error after removing fixed `fine` queue flush | [`fig4_vc_timing_validation.png`](./artifacts/benchmark/fig4_vc_timing_validation.png) |
| **5-Method × 4-Case Ablation** | **4/4 collision-free pass rate** (single-arm & local CLIK: 0/4); **`15.0% ~ 30.0%`** live VC speedup over Stage-1 DP | [`ablation_table.md`](./artifacts/benchmark/ablation_table.md) |
| **Offline Automated Tests** | Geometry, 8-branch IK, swept collision, optimizer, TOPP-RA & RAPID compiler **`53 / 53 PASSED`** (`-W error`) | [`tests/`](./tests/) |

---

## Robot Motion Demos

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/hero_case2_closeup.gif" alt="Case-2 Diagonal Close-up" />
      <br /><sub><strong>1. Case-2 Diagonal Seam Close-up</strong> (<a href="./artifacts/vc_verification/hero_case2_closeup.mp4">MP4</a>): 360° pipe roll with laser spot locked onto the 45° saddle seam</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/case4_rib_avoidance.gif" alt="Case-4 Dual-Seam Rib Avoidance" />
      <br /><sub><strong>2. Case-4 Dual-Seam & 95 mm Rib Avoidance</strong> (<a href="./artifacts/vc_verification/case4_rib_avoidance.mp4">MP4</a>): 12-DOF Bi-RRT vaults cleanly over the amber rib between Seam 1 & Seam 2</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/four_cases_comparison.gif" alt="4-Case Side-by-Side Comparison" />
      <br /><sub><strong>3. Four Industrial Weldments Side-by-Side</strong> (<a href="./artifacts/vc_verification/four_cases_comparison.mp4">MP4</a>): Ortho Saddle / 45° Saddle / Curved Manifold / Ribbed Dual-Seam</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/hero_case2_weld_closeup.png" alt="Laser Focal Spot Close-up" />
      <br /><sub><strong>4. Focal Spot Close-up</strong>: 140 mm standoff laser beam hitting the 45° intersection seam cleanly</sub>
    </td>
  </tr>
</table>

### Live ABB RobotStudio 2026 Desktop Screenshots

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/rs2026_cell_ui.png" alt="RobotStudio 2026 Cell Main UI" />
      <br /><sub><strong>RobotStudio 2026 Workcell UI</strong>: dual-arm layout tree, live coordinated welding viewport, and <code>Controller1</code> running in Auto mode with 0 errors</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/vc_verification/rs2026_rapid_editor_ui.png" alt="RobotStudio 2026 RAPID Dual-Task Editor" />
      <br /><sub><strong>MultiMove RAPID Editor & Syntax Check</strong>: <code>T_ROB1 / T_ROB2</code> tasks, <code>SyncMoveOn + \ID + \T + wobj_part_rob1</code> code, and 0 syntax errors on both tasks</sub>
    </td>
  </tr>
</table>

---

## Programming Highlights & Live Debugging Notes

### MultiMove Coordinated RAPID Pattern (`T_ROB1` + `T_ROB2`)

`T_ROB1` rotates the part in the shared `wobj0` task frame while `T_ROB2` tracks seam targets expressed in `wobj_part_rob1` (attached to `ROB_1`'s flange). Both tasks synchronize via `WaitSyncTask` + `SyncMoveOn`, pairing every `MoveL` with matching `\ID` and exact TOPP-RA duration `\T`:

```rapid
! ---- T_ROB1 (IRB 2600 workpiece carrier) ----
WaitSyncTask sync_st_c0_s1, task_list;
SyncMoveOn sync_on_c0_s1, task_list;
MoveL p1_00018\ID:=27, v_c0_s1\T:=0.0315, z_c0_s1, tGripper\WObj:=wobj0;
...
MoveL p1_00177\ID:=186, v_c0_s1\T:=0.0398, fine, tGripper\WObj:=wobj0;
SyncMoveOff sync_of_c0_s1;

! ---- T_ROB2 (IRB 1600 laser arm) ----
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

### 8 Key Engineering Problems Solved

| Problem | Root Cause & Fix | Verified Outcome |
| --- | --- | --- |
| **1. Shared `wobj0` Task Frame Offset** | RobotStudio "From Layout" placed the MultiMove task frame on `ROB_2`'s base, shifting `T_ROB1` world targets. Added `--task-frame rob2_base` while keeping `T_ROB2` targets relative to `wobj_part_rob1`. | 20-point FK error down to `0.0175 mm / 0.0016°` |
| **2. Fiber Umbilical Windup on 360° Loops** | `ROB_2` carries fiber/gas hoses (`J6 ∈ [-165°, +165°]`). Hard-clamped `ROB_2 J6` and parameterized closed loops with periodic $C^2$ B-splines + `2πks` winding so `ROB_1` absorbs the 360° roll. | Zero cable windup across all 4 cases + clean unwind |
| **3. `50024` Corner Faults & Carrier Saturation** | At 120 mm/s around 45° saddle peaks, heavy `ROB_1` saturates first and short steps trigger `50024`. Coupled 12-DOF TOPP-RA emits exact `\T` durations with `r_zone ≤ 0.35·Δs_min` and `fine` endpoints. | `1,479` moves with `0` errors; 15%–30% faster than baseline |
| **4. 10%–17% Offline-vs-VC Cycle Gap** | Traced to OmniCore `MOC.cfg` (`-std_servo_queue_time 0.1935 s` flushed on every `SyncMoveOff ... fine`) plus 4 ms IPO quantization. | Pure weld-seam net error is only `+3.3% ~ +5.0%` |
| **5. 64-Branch `confdata` Flips & Wrist Singularity** | Local IK flips elbow/wrist near $q_5 \to 0$. Stage-1 global DP locks continuous 64-branch `confdata` with `|q5| ≥ 5°`, followed by Stage-2 L-BFGS-B $C^2$ smoothing. | Zero branch flips; Case-2 RMS jerk `-32.4%` |
| **6. Mid-Segment Rib Grazing** | Point-only checks missed grazing the 95 mm rib. Added 12-DOF Bi-RRT-Connect transition plus swept collision verification at `≤ 1.5° / 3 mm` steps. | Case-4 min clearance `5.17 mm`, zero live collision |
| **7. Missing `WorldZones` Option & Unsafe Error Traps** | Controller runs SafeMove without `3108-1 WorldZones`, and `TRYNEXT` breaks MultiMove sync. Added `--no-wz` and clean `ERROR` handlers (`SetLaserPower FALSE` + `StopMove` + `ClearPath` + `Stop \AllMoveTasks`). | Zero syntax errors; safe repeat runs |
| **8. `TPWrite` Invisible to External Logs** | In RobotStudio 2026, `TPWrite` only prints to Virtual FlexPendant. Added `HOME:` log file output outside `SyncMoveOn..SyncMoveOff` and `Load Module` for large batch files. | Zero timing jitter; reliable 4-case VC backfill |

---

## Dynamics & Live VC Benchmarks

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./artifacts/benchmark/fig3_coupled_toppra_bottleneck.png" alt="Coupled TOPP-RA Phase Plane & Bottleneck Attribution" />
      <br /><sub><strong>12-DOF Coupled TOPP-RA Bottleneck Switching</strong>: laser speed governs flat zones (39.4%), heavy <code>ROB_1</code> takes over at 45° saddle peaks (60.6%)</sub>
    </td>
    <td width="50%" align="center">
      <img src="./artifacts/benchmark/fig4_vc_timing_validation.png" alt="OmniCore RW 8.3.1 Live VC Timing Validation" />
      <br /><sub><strong>OmniCore RW 8.3.1 Live VC Validation</strong>: 15%–30% real speedup over B3; net weld error stays within ±5%</sub>
    </td>
  </tr>
</table>

---

## Quick Offline Start (No RobotStudio Needed)

Requires [`uv`](https://docs.astral.sh/uv/) (Python `3.12`):

```bash
uv sync --python 3.12
uv run --python 3.12 pytest
uv run --python 3.12 dualweld-opt viz --case case2_oblique_saddle45 --method ours --out out/case2_3d.html
uv run --python 3.12 dualweld-opt export-rs --case case2_oblique_saddle45 --batch --no-wz --task-frame rob2_base --out artifacts/rs_export
```

## Documentation & License

- [Mathematical Formulation (Chinese)](./docs/math-formulation.md)
- [ABB RobotStudio 2026 MultiMove Guide (Chinese)](./docs/robotstudio-multimove-guide.md)
- Released under the [MIT License](./LICENSE).
