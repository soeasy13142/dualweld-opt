# dual-arm-laser-welding

![ABB RobotStudio](https://img.shields.io/badge/ABB-RobotStudio%202026%20%7C%20MultiMove-334155?style=flat-square)
[![CI](https://github.com/soeasy13142/dual-arm-laser-welding/actions/workflows/ci.yml/badge.svg)](https://github.com/soeasy13142/dual-arm-laser-welding/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/License-MIT-475569?style=flat-square)

[简体中文](README.md) · **English**

A deterministic **12-DOF heterogeneous dual-arm laser welding planner and ABB MultiMove OLP pipeline** pairing a workpiece-handling `IRB 2600` with a 45° fiber-laser `IRB 1600`. Extracts intersection seams directly from `.stl`/`.obj` meshes, solves flat-position cable-safe collision-free trajectories with coupled TOPP-RA timing, and compiles verified OmniCore RW 8.3.1 dual-task RAPID.

![ABB RobotStudio 2026 Dual-Arm MultiMove Demo](artifacts/vc_verification/hero_case2_multimove.gif)
<sub><b>Case-2 45° Oblique Saddle Pipe (Live VC)</b>: continuous 360° workpiece rotation synchronized with flat-position laser tracking · <a href="https://soeasy13142.github.io/dual-arm-laser-welding/artifacts/viz/case2_oblique_saddle45_ours_3d.html">Interactive 3D Viewer (GitHub Pages)</a></sub>

## Verified Performance

| Benchmark | Measured Result | Evidence |
| :--- | :--- | :--- |
| **20-Point Live VC Calibration** | Max position error **0.0175 mm**, orientation error **≤ 0.0016°** | [`calibration_report.json`](artifacts/vc_verification/calibration_report.json) |
| **4-Case MultiMove Execution** | 1,479 synchronized `MoveL \ID \T` commands with **0 errors / 0 warnings** | [`vc_timing.json`](artifacts/vc_verification/vc_timing.json) |
| **Coupled TOPP-RA Speedup** | **15%–30% faster** than Stage-I DP baseline; net seam timing error **≤ 5%** | [`ablation_table.md`](artifacts/benchmark/ablation_table.md) |
| **Offline Regression Suite** | Geometry, 8-branch IK, swept collision, TOPP-RA & RAPID compiler **53/53 pass** | [`tests/`](tests/) |

## Pipeline & Live Verification

```mermaid
flowchart LR
    STL[".stl / .obj Parts"] --> Geo["BVH Seam Extraction\n& Bishop Frames"]
    Geo --> Plan["64-Config Global DP + C2 Smooth\n+ 12-DOF Bi-RRT"]
    Plan --> TOPP["12-Axis Coupled\nTOPP-RA Timing"]
    TOPP --> RAPID["MultiMove Compiler\nT_ROB1 + T_ROB2 (.mod)"]
    RAPID --> RS["RobotStudio 2026\nLive Virtual Controller"]
```

<table>
  <tr>
    <td width="50%" align="center">
      <img src="artifacts/vc_verification/case4_rib_avoidance.gif" width="100%" alt="Case-4 Rib Avoidance Demo" /><br />
      <sub><b>95 mm Rib-Avoidance Dual Seam</b> · 12-DOF Bi-RRT clearance verified by swept collision checks</sub>
    </td>
    <td width="50%" align="center">
      <img src="artifacts/vc_verification/rs2026_cell_ui.png" width="100%" alt="RobotStudio 2026 Cell UI" /><br />
      <sub><b>RobotStudio 2026 Live Cell</b> · OmniCore virtual controller running synchronized tasks with 0 errors</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="artifacts/benchmark/fig3_coupled_toppra_bottleneck.png" width="100%" alt="Coupled TOPP-RA Bottleneck Analysis" /><br />
      <sub><b>Dynamics Bottleneck</b> · constant laser speed on flats; heavy carrier arm limits saddle cusps</sub>
    </td>
    <td width="50%" align="center">
      <img src="artifacts/benchmark/fig4_vc_timing_validation.png" width="100%" alt="Live VC Timing Validation" /><br />
      <sub><b>Live VC Timing Match</b> · 15%–30% speedup; within ±5% after accounting for fixed end-segment queue flush</sub>
    </td>
  </tr>
</table>

## MultiMove Sync & Real Controller Pitfalls

`T_ROB1` rotates the part in `wobj0` while `T_ROB2` tracks in the coordinated flange work object `wobj_part_rob1`, locked step-by-step via paired `\ID` and TOPP-RA durations `\T`:

```rapid
WaitSyncTask sync_st_c0_s1, task_list;
SyncMoveOn sync_on_c0_s1, task_list;
MoveL p2_00018\ID:=27, v_c0_s1\T:=0.0315, z_c0_s1, tLaserHead\WObj:=wobj_part_rob1;
SyncMoveOff sync_of_c0_s1;
```

Key issues uncovered and resolved during live RobotStudio 2026 integration (all 8 documented in [`docs/live-vc-debugging-notes.md`](docs/live-vc-debugging-notes.md)):

| Live Controller Issue | Engineering Fix |
| :--- | :--- |
| **MultiMove `wobj0` frame shift** | System-from-layout anchors the shared origin to `ROB_2` base → added `--task-frame rob2_base` export transform, cutting calibration error to 0.017 mm |
| **Fiber-laser cable wind-up on 360° loops** | Hard-clamped `ROB_2` J6 to `±165°` with periodic winding splines so full 360° rotation routes exclusively to the rotary-joint workpiece arm |
| **Corner path failure (`50024`) at 120 mm/s** | Coupled 12-axis TOPP-RA outputs exact `\T` durations with zone cap `≤ 0.35×` step and mandatory `fine` sync ends |
| **10%–17% cycle discrepancy vs offline** | Traced to `0.1935 s` servo queue flush per `fine` sync stop in `MOC.cfg` + 4 ms interpolation quantization; pure seam error drops to ±5% |
| **Mid-seam config flips & rib grazing** | 64-branch global DP eliminates wrist singularity flips; dense swept-volume checks verify 12-DOF Bi-RRT transit clearance |

## Offline Reproduction (No RobotStudio Needed)

Requires [`uv`](https://docs.astral.sh/uv/) (Python 3.12):

```bash
uv sync --python 3.12
uv run --python 3.12 pytest
uv run --python 3.12 dualweld-opt viz --case case2_oblique_saddle45 --method ours --out out/case2_3d.html
uv run --python 3.12 dualweld-opt export-rs --case case2_oblique_saddle45 --batch --no-wz --task-frame rob2_base --out artifacts/rs_export
```

## Repository Layout & License

| Path | Contents |
| :--- | :--- |
| [`src/dualweld_opt/`](src/dualweld_opt/) | Geometry, 8-branch IK, swept collision, DP/spline/Bi-RRT planner, coupled TOPP-RA & RAPID compiler |
| [`artifacts/vc_verification/`](artifacts/vc_verification/) & [`rs_export/`](artifacts/rs_export/) | RobotStudio 2026 calibration logs, 4-case GIFs/MP4s, and load-ready `.mod` exports |
| [`docs/math-formulation.md`](docs/math-formulation.md) | Full mathematical formulation (Möller intersection, Pieper IK, spline gradients, coupled TOPP-RA) |
| [`docs/robotstudio-multimove-guide.md`](docs/robotstudio-multimove-guide.md) & [`live-vc-debugging-notes.md`](docs/live-vc-debugging-notes.md) | OmniCore MultiMove station setup guide and all 8 live-VC debugging notes |

> Licensed under [MIT](LICENSE) · Planning and optimization kernels are 100% deterministic numerical algorithms; RobotStudio's built-in MCP interface assisted desktop station bring-up and verification.
