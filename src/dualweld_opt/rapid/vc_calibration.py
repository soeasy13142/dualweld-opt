"""Static FK calibration harness, station manifest export, and OmniCore VC log parsers."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from dualweld_opt.geometry.weldments import WeldmentAsset, export_weldment_stls
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import inv_tf
from dualweld_opt.models import CellConfig, RobotSpec
from dualweld_opt.rapid.emitter import (
    DEFAULT_CELL_BOUNDS_WORLD_MM,
    RapidBundle,
    _fmt_jointtarget,
    _fmt_num,
    _fmt_tool_decl,
    base_transform,
    compute_wz_bounds_in_base,
    rot_to_quat_wxyz,
    verify_rapid_bundle,
)

_TIMING_LINE_RE = re.compile(
    r"DUALWELD_TIMING\s*\|\s*([^|\r\n]+?)\s*\|\s*(\d+|TOTAL)\s*\|\s*([^|\r\n]+?)\s*\|\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_CAL_SPLIT_RE = re.compile(
    r"DUALWELD_CAL\s*\|\s*(ROB1|ROB2)\s*\|\s*(\d+)\s*\|\s*(POS|ORI)\s*\|\s*(.+)$",
    re.IGNORECASE,
)
_CAL_COMBINED_RE = re.compile(
    r"DUALWELD_CAL\s*\|\s*(ROB1|ROB2)\s*\|\s*(\d+)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\|\s*"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_DYN_LINE_RE = re.compile(
    r"DUALWELD_DYN\s*\|\s*(ROB1|ROB2)\s*\|\s*(J[1-6])\s*\|\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)",
    re.IGNORECASE,
)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _sample_safe_calibration_joints(
    spec: RobotSpec,
    rng: np.random.Generator,
    num_points: int,
) -> np.ndarray:
    """Sample interior non-singular joint targets well inside robot soft limits."""
    pref_lo = np.array([-60.0, -35.0, -60.0, -80.0, 20.0, -90.0], dtype=np.float64)
    pref_hi = np.array([60.0, 45.0, 15.0, 80.0, 80.0, 90.0], dtype=np.float64)
    lo_raw = np.asarray(spec.joint_lower_deg, dtype=np.float64)
    hi_raw = np.asarray(spec.joint_upper_deg, dtype=np.float64)
    margin = np.maximum(5.0, 0.1 * (hi_raw - lo_raw))
    lo = np.maximum(lo_raw + margin, pref_lo)
    hi = np.minimum(hi_raw - margin, pref_hi)
    # Fallback cleanly if a custom robot has tighter limits than the preferred window.
    bad = lo >= hi
    if np.any(bad):
        lo[bad] = lo_raw[bad] + 0.15 * (hi_raw[bad] - lo_raw[bad])
        hi[bad] = hi_raw[bad] - 0.15 * (hi_raw[bad] - lo_raw[bad])

    samples = rng.uniform(lo, hi, size=(num_points, 6))
    # Alternate wrist flip sign on even/odd samples while staying clear of q5 = 0.
    for idx in range(num_points):
        if idx % 2 == 1 and lo_raw[4] <= -20.0 - 5.0:
            q5_mag = abs(float(samples[idx, 4]))
            samples[idx, 4] = max(lo_raw[4] + 5.0, -q5_mag)
    return samples


def _emit_calibration_task_module(
    *,
    is_rob1: bool,
    cfg: CellConfig,
    q_samples_deg: np.ndarray,
    dyn_base_q_deg: np.ndarray,
    step_deg: float,
) -> str:
    tag = "ROB1" if is_rob1 else "ROB2"
    task = f"T_{tag}"
    tool = cfg.gripper if is_rob1 else cfg.laser_head
    acc_pct, ramp_pct = cfg.acc_set_pct
    log_file = f"dualweld_cal_{tag.lower()}.log"

    lines: list[str] = [
        "MODULE Module1",
        "    !***********************************************************",
        f"    ! DualWeld-Opt FK & Dynamic Calibration Harness ({task})",
        "    !***********************************************************",
        "",
        f"    {_fmt_tool_decl(tool)}",
        '    PERS tasks task_list{2} := [["T_ROB1"], ["T_ROB2"]];',
        "    VAR syncident sync_cal_start;",
        "    VAR syncident sync_cal_end;",
        "    VAR syncident sync_dyn_r1_beg;",
        "    VAR syncident sync_dyn_r1_end;",
        "    VAR syncident sync_dyn_r2_end;",
        "    VAR clock clkProbe;",
        "    VAR num nProbeSec := 0;",
        "    VAR robtarget rtCal;",
        "    VAR string sOut;",
        "    VAR iodev fLog;",
        "    VAR bool bLogOpen := FALSE;",
        "",
    ]

    for idx, q_deg in enumerate(q_samples_deg):
        lines.append(f"    {_fmt_jointtarget(f'jCal_{idx:02d}', np.deg2rad(q_deg))}")
    lines.append(f"    {_fmt_jointtarget('jDynBase', np.deg2rad(dyn_base_q_deg))}")
    for j_idx in range(6):
        q_step = dyn_base_q_deg.copy()
        q_step[j_idx] += step_deg
        lines.append(f"    {_fmt_jointtarget(f'jDynP{j_idx + 1}', np.deg2rad(q_step))}")

    lines.extend(["", "    PROC WriteLog(string sLine)", "        TPWrite sLine;", "        IF bLogOpen THEN", "            Write fLog, sLine;", "        ENDIF", "    ENDPROC", "", "    PROC RunFkCalibration()"])
    for idx in range(q_samples_deg.shape[0]):
        lines.extend(
            [
                f"        rtCal := CalcRobT(jCal_{idx:02d}, {tool.name}\\WObj:=wobj0);",
                f'        sOut := "DUALWELD_CAL|{tag}|{idx}|POS|"'
                " + ValToStr(Round(rtCal.trans.x\\Dec:=3));",
                '        sOut := sOut + "|" + ValToStr(Round(rtCal.trans.y\\Dec:=3));',
                '        sOut := sOut + "|" + ValToStr(Round(rtCal.trans.z\\Dec:=3));',
                "        WriteLog sOut;",
                f'        sOut := "DUALWELD_CAL|{tag}|{idx}|ORI|"'
                " + ValToStr(Round(rtCal.rot.q1\\Dec:=5));",
                '        sOut := sOut + "|" + ValToStr(Round(rtCal.rot.q2\\Dec:=5));',
                '        sOut := sOut + "|" + ValToStr(Round(rtCal.rot.q3\\Dec:=5));',
                '        sOut := sOut + "|" + ValToStr(Round(rtCal.rot.q4\\Dec:=5));',
                "        WriteLog sOut;",
            ]
        )
    lines.extend(["    ENDPROC", "", "    PROC RunDynAccProbe()"])
    lines.append(f"        AccSet {acc_pct}, {ramp_pct};")
    lines.append(f"        MoveAbsJ jDynBase, v500, fine, {tool.name}\\WObj:=wobj0;")
    lines.append("        WaitSyncTask sync_dyn_r1_beg, task_list;")
    if not is_rob1:
        # Hold ROB_2 safely parked at its outward pose while ROB_1 runs step probes.
        lines.append("        WaitSyncTask sync_dyn_r1_end, task_list;")
    for j_idx in range(6):
        j_label = f"J{j_idx + 1}"
        lines.extend(
            [
                "        ClkReset clkProbe;",
                "        ClkStart clkProbe;",
                f"        MoveAbsJ jDynP{j_idx + 1}, v1000, fine, {tool.name}\\WObj:=wobj0;",
                "        ClkStop clkProbe;",
                "        nProbeSec := ClkRead(clkProbe);",
                f'        WriteLog "DUALWELD_DYN|{tag}|{j_label}|" + ValToStr(Round(nProbeSec\\Dec:=4));',
                f"        MoveAbsJ jDynBase, v500, fine, {tool.name}\\WObj:=wobj0;",
            ]
        )
    if is_rob1:
        # Hold ROB_1 safely parked at its outward pose while ROB_2 runs step probes.
        lines.append("        WaitSyncTask sync_dyn_r1_end, task_list;")
    lines.append("        WaitSyncTask sync_dyn_r2_end, task_list;")
    lines.extend(
        [
            "    ENDPROC",
            "",
            "    PROC main()",
            f'        Open "HOME:" \\File:="{log_file}", fLog \\Write;',
            "        bLogOpen := TRUE;",
            "        WaitSyncTask sync_cal_start, task_list;",
            "        RunFkCalibration;",
            "        WaitSyncTask sync_cal_end, task_list;",
            "        RunDynAccProbe;",
            "        IF bLogOpen THEN",
            "            Close fLog;",
            "            bLogOpen := FALSE;",
            "        ENDIF",
            "    ERROR",
            "        IF bLogOpen THEN",
            "            Close fLog;",
            "            bLogOpen := FALSE;",
            "        ENDIF",
            "        StopMove;",
            "        ClearPath;",
            "        Stop \\AllMoveTasks;",
            "    ENDPROC",
            "ENDMODULE",
            "",
        ]
    )
    return "\n".join(lines)


def generate_fk_calibration_rapid(
    cfg: CellConfig,
    *,
    num_points: int = 20,
    seed: int = 7,
) -> tuple[RapidBundle, dict[str, Any]]:
    """Generate a dual-task static ``CalcRobT`` FK calibration and dynamic step-probe routine."""
    if num_points < 1:
        raise ValueError(f"num_points must be >= 1, got {num_points}")

    rng = np.random.default_rng(seed)
    q1_deg = _sample_safe_calibration_joints(cfg.rob1, rng, num_points)
    q2_deg = _sample_safe_calibration_joints(cfg.rob2, rng, num_points)

    chain = DualArmClosedChain(cfg)
    t_b1_w = inv_tf(base_transform(cfg.base1))
    t_b2_w = inv_tf(base_transform(cfg.base2))

    rob1_points: list[dict[str, Any]] = []
    rob2_points: list[dict[str, Any]] = []
    for idx in range(num_points):
        t1 = t_b1_w @ chain.rob1.fk_tcp(np.deg2rad(q1_deg[idx]), cfg.gripper)
        rob1_points.append(
            {
                "idx": idx,
                "q_deg": [float(v) for v in q1_deg[idx]],
                "pos_mm": [float(v) for v in t1[:3, 3]],
                "quat_wxyz": [float(v) for v in rot_to_quat_wxyz(t1[:3, :3])],
            }
        )
        t2 = t_b2_w @ chain.rob2.fk_tcp(np.deg2rad(q2_deg[idx]), cfg.laser_head)
        rob2_points.append(
            {
                "idx": idx,
                "q_deg": [float(v) for v in q2_deg[idx]],
                "pos_mm": [float(v) for v in t2[:3, 3]],
                "quat_wxyz": [float(v) for v in rot_to_quat_wxyz(t2[:3, :3])],
            }
        )

    # Outward-facing parked poses (J1 = +90 deg swings ROB_1 to -X and ROB_2 to +X)
    # combined with WaitSyncTask serialization prevent inter-arm collision during probes.
    step_deg = 15.0
    dyn_q1 = np.array([90.0, -30.0, -15.0, 0.0, 45.0, 0.0], dtype=np.float64)
    dyn_q2 = np.array([90.0, -30.0, -15.0, 0.0, 45.0, 0.0], dtype=np.float64)

    bundle = RapidBundle(
        rob1_module=_emit_calibration_task_module(
            is_rob1=True,
            cfg=cfg,
            q_samples_deg=q1_deg,
            dyn_base_q_deg=dyn_q1,
            step_deg=step_deg,
        ),
        rob2_module=_emit_calibration_task_module(
            is_rob1=False,
            cfg=cfg,
            q_samples_deg=q2_deg,
            dyn_base_q_deg=dyn_q2,
            step_deg=step_deg,
        ),
        sync_count=0,
        segment_manifest=[],
    )
    verify_rapid_bundle(bundle)

    expected_ref: dict[str, Any] = {
        "num_points": num_points,
        "seed": seed,
        "frame_convention": "robot_base_wobj0",
        "tolerances": {"pos_mm": 0.05, "ori_deg": 0.01},
        "rob1": {
            "model": cfg.rob1.name,
            "tool": cfg.gripper.name,
            "points": rob1_points,
        },
        "rob2": {
            "model": cfg.rob2.name,
            "tool": cfg.laser_head.name,
            "points": rob2_points,
        },
        "dyn_probe": {
            "acc_set_pct": list(cfg.acc_set_pct),
            "step_deg": step_deg,
            "speed_tag": "v1000",
            "serialized": True,
            "rob1_base_q_deg": [float(v) for v in dyn_q1],
            "rob2_base_q_deg": [float(v) for v in dyn_q2],
        },
    }
    return bundle, expected_ref


def export_station_manifest(
    weldment: WeldmentAsset,
    cfg: CellConfig,
    out_dir: Path,
    *,
    rapid_bundle: RapidBundle | None = None,
) -> Path:
    """Export weldment STLs, optional RAPID modules, and ``station_manifest.json`` for external hosts."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stl_paths = export_weldment_stls(weldment, target_dir / "meshes")

    rapid_rel: dict[str, str] | None = None
    if rapid_bundle is not None:
        r1_path = target_dir / "rapid" / "T_ROB1" / "Module1.mod"
        r2_path = target_dir / "rapid" / "T_ROB2" / "Module1.mod"
        r1_path.parent.mkdir(parents=True, exist_ok=True)
        r2_path.parent.mkdir(parents=True, exist_ok=True)
        r1_path.write_text(rapid_bundle.rob1_module, encoding="utf-8")
        r2_path.write_text(rapid_bundle.rob2_module, encoding="utf-8")
        rapid_rel = {
            "T_ROB1": r1_path.relative_to(target_dir).as_posix(),
            "T_ROB2": r2_path.relative_to(target_dir).as_posix(),
        }

    wz1_lo, wz1_hi = compute_wz_bounds_in_base(cfg.base1)
    wz2_lo, wz2_hi = compute_wz_bounds_in_base(cfg.base2)
    bx, by, bz = DEFAULT_CELL_BOUNDS_WORLD_MM

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "case_id": weldment.case_id,
        "robotware_target": "OmniCore RW 8.3.1",
        "robots": {
            "T_ROB1": {
                "name": cfg.rob1.name,
                "mechanical_unit": "ROB_1",
                "base_pose": cfg.base1.model_dump(),
                "dh_mm": dict(cfg.rob1.dh_mm),
                "joint_lower_deg": list(cfg.rob1.joint_lower_deg),
                "joint_upper_deg": list(cfg.rob1.joint_upper_deg),
                "vel_limit_deg_s": list(cfg.rob1.vel_limit_deg_s),
                "acc_limit_deg_s2": list(cfg.rob1.acc_limit_deg_s2),
                "tool": cfg.gripper.model_dump(),
            },
            "T_ROB2": {
                "name": cfg.rob2.name,
                "mechanical_unit": "ROB_2",
                "base_pose": cfg.base2.model_dump(),
                "dh_mm": dict(cfg.rob2.dh_mm),
                "joint_lower_deg": list(cfg.rob2.joint_lower_deg),
                "joint_upper_deg": list(cfg.rob2.joint_upper_deg),
                "vel_limit_deg_s": list(cfg.rob2.vel_limit_deg_s),
                "acc_limit_deg_s2": list(cfg.rob2.acc_limit_deg_s2),
                "tool": cfg.laser_head.model_dump(),
            },
        },
        "process": cfg.process.model_dump(),
        "acc_set_pct": list(cfg.acc_set_pct),
        "world_zones": {
            "mode": "temporary_runtime",
            "shape": "box_outside_lim_sup",
            "world_bounds_mm": {
                "x": [float(bx[0]), float(bx[1])],
                "y": [float(by[0]), float(by[1])],
                "z": [float(bz[0]), float(bz[1])],
            },
            "T_ROB1_base_bounds_mm": {
                "low": list(wz1_lo),
                "high": list(wz1_hi),
            },
            "T_ROB2_base_bounds_mm": {
                "low": list(wz2_lo),
                "high": list(wz2_hi),
            },
            "power_on_note": (
                "Runtime modules activate wztemporary via WZLimSup \\Temp in main() with "
                "bWZActive/WZFree guards for repeat VC runs. For permanent production "
                "interlocks, bind a wzstationary / WZLimSup \\Stat routine to the "
                "OmniCore POWER_ON event."
            ),
        },
        "wobj_part_rob1": {
            "ufprog": False,
            "ufmec": "ROB_1",
            "frame_note": "Attached to ROB_1 flange (tool0); identity uframe/oframe.",
        },
        "grasp_transform_4x4": np.asarray(weldment.grasp_transform, dtype=np.float64).tolist(),
        "part_names": list(weldment.part_names),
        "meshes": {
            name: path.relative_to(target_dir).as_posix() for name, path in stl_paths.items()
        },
        "rapid_modules": rapid_rel,
        "sync_count": None if rapid_bundle is None else rapid_bundle.sync_count,
        "segment_manifest": [] if rapid_bundle is None else list(rapid_bundle.segment_manifest),
    }

    manifest_path = target_dir / "station_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def parse_vc_timing_log(log_text: str) -> dict[str, dict[str, float]]:
    """Parse ``DUALWELD_TIMING`` telemetry lines from OmniCore OutputWindow or EventLog text."""
    results: dict[str, dict[str, float]] = {}
    for match in _TIMING_LINE_RE.finditer(log_text):
        case_id = match.group(1).strip()
        seg_token = match.group(2).strip().upper()
        seg_type = match.group(3).strip()
        time_s = float(match.group(4))
        if not math.isfinite(time_s) or time_s < 0.0:
            raise ValueError(f"Invalid timing value {match.group(4)!r} for case {case_id!r}")
        key = "total_s" if seg_token == "TOTAL" else f"seg_{int(seg_token)}_{seg_type}"
        bucket = results.setdefault(case_id, {})
        # Synchronized cycle duration across dual tasks is governed by the slower task.
        bucket[key] = max(bucket.get(key, -math.inf), time_s)
    return results


def parse_vc_calibration_log(log_text: str) -> dict[str, Any]:
    """Parse ``DUALWELD_CAL`` (split ``POS``/``ORI`` or combined) and ``DUALWELD_DYN`` log lines."""
    cal: dict[str, Any] = {
        "rob1": {},
        "rob2": {},
        "dyn_probe": {"rob1": {}, "rob2": {}},
    }
    for line in log_text.splitlines():
        m_split = _CAL_SPLIT_RE.search(line)
        if m_split is not None:
            rob_key = m_split.group(1).lower()
            idx = int(m_split.group(2))
            kind = m_split.group(3).upper()
            vals = [float(v) for v in _FLOAT_RE.findall(m_split.group(4))]
            entry = cal[rob_key].setdefault(idx, {})
            if kind == "POS" and len(vals) >= 3:
                entry["pos_mm"] = vals[:3]
            elif kind == "ORI" and len(vals) >= 4:
                entry["quat_wxyz"] = vals[:4]
            continue

        m_comb = _CAL_COMBINED_RE.search(line)
        if m_comb is not None:
            rob_key = m_comb.group(1).lower()
            idx = int(m_comb.group(2))
            nums = [float(m_comb.group(g)) for g in range(3, 10)]
            cal[rob_key][idx] = {
                "pos_mm": nums[:3],
                "quat_wxyz": nums[3:7],
            }
            continue

        m_dyn = _DYN_LINE_RE.search(line)
        if m_dyn is not None:
            rob_key = m_dyn.group(1).lower()
            joint_label = m_dyn.group(2).upper()
            time_s = float(m_dyn.group(3))
            if not math.isfinite(time_s) or time_s < 0.0:
                raise ValueError(f"Invalid dynamic probe timing {m_dyn.group(3)!r} for {rob_key} {joint_label}")
            cal["dyn_probe"][rob_key][joint_label] = time_s

    return cal
