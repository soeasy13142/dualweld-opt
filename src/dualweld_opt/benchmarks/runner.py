"""5x4 ablation benchmark runner, speed sensitivity sweep, and Markdown/CSV/JSON export."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dualweld_opt.collision.scene import DualArmCollisionChecker
from dualweld_opt.geometry.seam_extract import (
    extract_seam_from_dual_mesh,
    extract_seam_from_single_mesh,
)
from dualweld_opt.geometry.spline_frame import build_seam_curve
from dualweld_opt.geometry.weldments import BUILTIN_CASE_IDS, WeldmentAsset, build_builtin_weldment
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.models import BenchmarkMetrics, CellConfig, DualTrajectory, SeamCurve, ToppResult
from dualweld_opt.planner.baselines import plan_weldment_full_cycle
from dualweld_opt.toppra.coupled_toppra import (
    _evaluate_joint_derivatives,
    _evaluate_seam_curve,
    solve_full_cycle_toppra,
)

DEFAULT_METHODS: tuple[str, ...] = (
    "b0_single_arm",
    "b1_decoupled_gravity",
    "b2_local_clik",
    "b3_stage1_dp",
    "ours",
)

_CASE_DISPLAY_ZH: dict[str, str] = {
    "case1_ortho_saddle": "Case-1 正交鞍形管",
    "case2_oblique_saddle45": "Case-2 45°斜交马鞍管",
    "case3_curved_manifold": "Case-3 汽车弯曲歧管",
    "case4_ribbed_frame_multi": "Case-4 加强筋双焊缝框架",
}

_METHOD_DISPLAY_ZH: dict[str, str] = {
    "b0_single_arm": "B0 单臂固定焊",
    "b1_decoupled_gravity": "B1 解耦重力对齐",
    "b2_local_clik": "B2 局部闭链CLIK",
    "b3_stage1_dp": "B3 阶段一全局DP",
    "ours": "Ours 全局DP+C²样条+耦合TOPP-RA",
}

_B3_CONSERVATIVE_SCALE = 0.6
_ENV_CAP_VEL_FACTOR = 3.0


def extract_weldment_seams(
    asset: WeldmentAsset,
    *,
    num_samples_override: int | None = None,
) -> list[SeamCurve]:
    """Extract ordered C2 Bishop SeamCurve objects from a ``WeldmentAsset``."""
    seams: list[SeamCurve] = []
    for spec in asset.seam_specs:
        mode = spec.get("mode", "dual_mesh")
        closed_hint = spec.get("closed")
        if mode == "dual_mesh":
            loops = extract_seam_from_dual_mesh(
                asset.part_meshes[int(spec["part_a"])],
                asset.part_meshes[int(spec["part_b"])],
                closed_hint=closed_hint,
            )
            pts, nrms, dihs = loops[0]
            closed = bool(closed_hint) if closed_hint is not None else True
        else:
            guide = spec.get("guide_polyline")
            guide_arr = None if guide is None else np.asarray(guide, dtype=np.float64)
            pts, nrms, dihs = extract_seam_from_single_mesh(
                asset.mesh_combined,
                guide_polyline=guide_arr,
            )
            closed = bool(closed_hint) if closed_hint is not None else False

        n_samples = int(num_samples_override or spec.get("num_samples", 120))
        seams.append(
            build_seam_curve(
                pts,
                nrms,
                dihs,
                closed=closed,
                num_samples=n_samples,
                seam_id=str(spec.get("seam_id", f"seam_{len(seams)}")),
            )
        )
    return seams


def weighted_retention_pct(
    weld_topps: Sequence[ToppResult],
    seams: Sequence[SeamCurve],
) -> float:
    """Return seam-length-weighted constant-speed retention percentage across weld segments."""
    if not weld_topps:
        return 0.0
    seam_len_by_id = {s.seam_id: float(s.total_length_mm) for s in seams}
    total_w = 0.0
    weighted_sum = 0.0
    for tr in weld_topps:
        w = seam_len_by_id.get(tr.seam_id, 1.0)
        if w <= 0.0:
            w = 1.0
        total_w += w
        weighted_sum += w * float(tr.const_speed_retention_pct)
    return float(weighted_sum / max(total_w, 1e-9))


def _compute_smoothness_series(
    weld_traj: DualTrajectory,
    seam: SeamCurve,
    weld_speed_mm_s: float,
) -> dict[str, Any]:
    """Compute per-sample 12-axis joint acceleration and jerk series along ``s_grid``."""
    s_grid = np.asarray(weld_traj.s_grid, dtype=np.float64)
    q_traj = np.asarray(weld_traj.q_traj_rad, dtype=np.float64)
    total_time = max(float(seam.total_length_mm) / max(float(weld_speed_mm_s), 1e-6), 1e-6)
    t = s_grid * total_time

    if (
        weld_traj.closed
        and len(t) >= 5
        and math.isclose(float(s_grid[-1] - s_grid[0]), 1.0, abs_tol=1e-9)
    ):
        q_per = q_traj[:-1]
        wrap = q_traj[-1] - q_traj[0]
        dt = float(t[1] - t[0])
        q_prev = np.vstack([q_per[-1:] - wrap, q_per[:-1]])
        q_next = np.vstack([q_per[1:], q_per[:1] + wrap])
        acc_per = (q_next - 2.0 * q_per + q_prev) / (dt * dt)
        acc_prev = np.vstack([acc_per[-1:], acc_per[:-1]])
        acc_next = np.vstack([acc_per[1:], acc_per[:1]])
        jerk_per = (acc_next - acc_prev) / (2.0 * dt)
        acc = np.vstack([acc_per, acc_per[:1]])
        jerk = np.vstack([jerk_per, jerk_per[:1]])
    else:
        vel = np.gradient(q_traj, t, axis=0)
        acc = np.gradient(vel, t, axis=0)
        jerk = np.gradient(acc, t, axis=0)

    acc_rms_series = np.sqrt(np.mean(acc * acc, axis=1))
    jerk_rms_series = np.sqrt(np.mean(jerk * jerk, axis=1))
    acc_max_series = np.max(np.abs(acc), axis=1)
    jerk_max_series = np.max(np.abs(jerk), axis=1)

    return {
        "s_grid": [float(v) for v in s_grid],
        "acc_rms_rad_s2": [float(v) for v in acc_rms_series],
        "jerk_rms_rad_s3": [float(v) for v in jerk_rms_series],
        "acc_max_rad_s2": [float(v) for v in acc_max_series],
        "jerk_max_rad_s3": [float(v) for v in jerk_max_series],
        "rms_acc_rad_s2": float(weld_traj.rms_acc_rad_s2),
        "rms_jerk_rad_s3": float(weld_traj.rms_jerk_rad_s3),
    }


def _compute_toppra_envelopes(
    weld_traj: DualTrajectory,
    topp_res: ToppResult,
    cfg: CellConfig,
) -> dict[str, Any]:
    """Compute velocity envelopes (``u_vel``, ``u_proc``, ``s_dot`` caps) for Figure 3."""
    s_in = np.asarray(weld_traj.s_grid, dtype=np.float64)
    q_in = np.asarray(weld_traj.q_traj_rad, dtype=np.float64)
    s_eval = np.asarray(topp_res.s_grid, dtype=np.float64)
    s_mid = 0.5 * (s_eval[:-1] + s_eval[1:])

    qp, _, _, _ = _evaluate_joint_derivatives(s_in, q_in, s_eval, s_mid, closed=weld_traj.closed)
    v_max_rad = np.deg2rad(
        np.asarray([*cfg.rob1.vel_limit_deg_s, *cfg.rob2.vel_limit_deg_s], dtype=np.float64)
    )
    abs_qp = np.abs(qp)
    with np.errstate(divide="ignore", invalid="ignore"):
        sdot_vel_all = np.where(abs_qp > 1e-12, v_max_rad[None, :] / abs_qp, 1e6)
    sdot_vel_env = np.min(sdot_vel_all, axis=1)

    v_weld = float(topp_res.target_weld_speed_mm_s or cfg.process.weld_speed_mm_s)
    if weld_traj.seam_points_part_mm is not None:
        _, dp_ds = _evaluate_seam_curve(
            s_in,
            np.asarray(weld_traj.seam_points_part_mm, dtype=np.float64),
            s_eval,
            closed=weld_traj.closed,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            sdot_proc_env = np.where(dp_ds > 1e-12, v_weld / dp_ds, 1e6)
    else:
        sdot_proc_env = np.full_like(s_eval, 1e6)

    sdot_cap = max(float(np.max(topp_res.s_dot)) * _ENV_CAP_VEL_FACTOR, 1e-3)
    sdot_vel_plot = np.minimum(sdot_vel_env, sdot_cap)
    sdot_proc_plot = np.minimum(sdot_proc_env, sdot_cap)

    return {
        "seam_id": topp_res.seam_id,
        "s_grid": [float(v) for v in s_eval],
        "t_grid": [float(v) for v in topp_res.t_grid],
        "s_dot": [float(v) for v in topp_res.s_dot],
        "s_ddot": [float(v) for v in topp_res.s_ddot],
        "rel_tcp_speed_mm_s": [float(v) for v in topp_res.rel_tcp_speed_mm_s],
        "bottleneck_labels": list(topp_res.bottleneck_labels),
        "s_dot_vel_env": [float(v) for v in sdot_vel_plot],
        "s_dot_proc_env": [float(v) for v in sdot_proc_plot],
        "u_vel": [float(min(v * v, 1e6)) for v in sdot_vel_env],
        "u_proc": [float(min(v * v, 1e6)) for v in sdot_proc_env],
        "target_weld_speed_mm_s": v_weld,
        "const_speed_retention_pct": float(topp_res.const_speed_retention_pct),
        "total_time_s": float(topp_res.total_time_s),
    }


def _aggregate_bottleneck_groups(labels: list[str]) -> dict[str, int]:
    """Group per-node bottleneck labels into Laser / ROB_1 / ROB_2 families."""
    groups = {"Laser_ConstSpeed": 0, "ROB1_Limits": 0, "ROB2_Limits": 0}
    for lbl in labels:
        if lbl == "Laser_ConstSpeed":
            groups["Laser_ConstSpeed"] += 1
        elif lbl.startswith("ROB1_"):
            groups["ROB1_Limits"] += 1
        else:
            groups["ROB2_Limits"] += 1
    return groups


def _build_ablation_markdown(
    rows: list[BenchmarkMetrics],
    b3_nominal: dict[str, dict[str, float]],
    speed_sweep: list[dict[str, Any]],
    target_case: str,
) -> str:
    """Format the Chinese thesis/paper ablation Markdown table."""
    lines: list[str] = [
        "# DualWeld-Opt 5×4 消融对比与速度灵敏度基准表",
        "",
        "| 工装算例 | 规划方法 | 可行 | 无碰撞 | 最小净空 (mm) | 最大/RMS重力偏差 (°) | 跟踪误差 位置(mm)/姿态(°) | 最小奇异值 $\\sigma_{\\min}$ | 最小 $|q_5|$ (°) | RMS Jerk (rad/s³) | 恒速保持率 (%) | 整周期节拍 (s) | 求解耗时 (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in rows:
        case_zh = _CASE_DISPLAY_ZH.get(m.case_id, m.case_id)
        meth_zh = _METHOD_DISPLAY_ZH.get(m.method, m.method)
        feas_str = "✓" if m.feasible else "✗"
        col_str = "✓" if m.collision_free else "✗"
        clr_str = "N/A" if m.min_clearance_mm <= -900.0 else f"{m.min_clearance_mm:.2f}"
        grav_str = "N/A" if m.max_gravity_dev_deg >= 179.0 else f"{m.max_gravity_dev_deg:.2f} / {m.rms_gravity_dev_deg:.2f}"
        err_str = "N/A" if m.max_pos_err_mm >= 900.0 else f"{m.max_pos_err_mm:.4f} / {m.max_ori_err_deg:.4f}"
        sig_str = f"{m.min_sigma:.4f}"
        q5_str = f"{m.min_abs_q5_deg:.2f}"
        jerk_str = f"{m.rms_jerk_rad_s3:.2f}"
        ret_str = f"{m.const_speed_retention_pct:.1f}"
        t_str = f"{m.total_time_s:.3f}" if m.total_time_s > 0.0 else "N/A"
        if m.method == "b3_stage1_dp" and m.case_id in b3_nominal:
            t_nom = b3_nominal[m.case_id]["b3_nominal_time_s"]
            t_str = f"{m.total_time_s:.3f} (1.0×:{t_nom:.3f})"
        solve_str = f"{m.solve_time_s:.2f}"
        lines.append(
            f"| {case_zh} (`{m.case_id}`) | {meth_zh} (`{m.method}`) | {feas_str} | {col_str} | "
            f"{clr_str} | {grav_str} | {err_str} | {sig_str} | {q5_str} | {jerk_str} | {ret_str} | {t_str} | {solve_str} |"
        )

    b3_ret_note = ""
    if b3_nominal:
        row_by_key = {(m.case_id, m.method): m for m in rows}
        pairs: list[str] = []
        for cid, nom in b3_nominal.items():
            if "b3_nominal_retention_pct" not in nom:
                continue
            ours_m = row_by_key.get((cid, "ours"))
            short_case = _CASE_DISPLAY_ZH.get(cid, cid).split()[0]
            if ours_m is not None:
                pairs.append(
                    f"`{short_case}`: `Ours {ours_m.const_speed_retention_pct:.1f}%` vs `B3 1.0× {nom['b3_nominal_retention_pct']:.1f}%`"
                )
            else:
                pairs.append(f"`{short_case}`: `B3 1.0× {nom['b3_nominal_retention_pct']:.1f}%`")
        if pairs:
            b3_ret_note = "同口径 `1.0×` 对照（`b3_nominal_retention_pct`）：" + "；".join(pairs) + "。"

    lines.extend(
        [
            "",
            "> 注：`B3 阶段一全局DP` 的节拍与 `恒速保持率 (%)` 默认按 `0.6×` 保守缩放统计（即相对 `0.6 × 120 = 72 mm/s` 保守目标衡量，防止离散拐点触发关节加速度超限），而 `Ours (1.0×)` 按完整 `120 mm/s` 名义目标衡量；表中节拍括号内同步列出 `1.0×` 名义上限对照节拍。"
            + (f" {b3_ret_note}" if b3_ret_note else ""),
            "",
        ]
    )

    if speed_sweep:
        target_zh = _CASE_DISPLAY_ZH.get(target_case, target_case)
        lines.extend(
            [
                f"## 速度灵敏度扫描（{target_zh} · `ours`）",
                "",
                "| 目标激光焊速 (mm/s) | 焊接段时间 (s) | 整周期节拍 (s) | 恒速保持率 (%) | 激光恒速瓶颈占比 (%) | ROB_1 瓶颈占比 (%) | ROB_2 瓶颈占比 (%) |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sw in speed_sweep:
            pcts = sw["bottleneck_group_pcts"]
            lines.append(
                f"| {sw['speed_mm_s']:.0f} | {sw['weld_time_s']:.3f} | {sw['cycle_time_s']:.3f} | "
                f"{sw['const_speed_retention_pct']:.1f} | {pcts['Laser_ConstSpeed']:.1f} | "
                f"{pcts['ROB1_Limits']:.1f} | {pcts['ROB2_Limits']:.1f} |"
            )
        lines.append("")

    return "\n".join(lines)


def run_ablation_benchmark(
    cfg: CellConfig,
    out_dir: Path,
    *,
    cases: list[str] | None = None,
    methods: list[str] | None = None,
    speed_sweep_mm_s: Sequence[float] = (80.0, 100.0, 120.0, 140.0),
) -> dict[str, Any]:
    """Run the 5-method x 4-weldment ablation suite and export JSON, CSV, and Chinese Markdown tables."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    case_list = list(BUILTIN_CASE_IDS) if cases is None else list(cases)
    method_list = list(DEFAULT_METHODS) if methods is None else list(methods)
    sweep_speeds = [float(s) for s in speed_sweep_mm_s]
    if not case_list:
        raise ValueError("cases must not be empty")
    if not method_list:
        raise ValueError("methods must not be empty")

    target_case = "case2_oblique_saddle45" if "case2_oblique_saddle45" in case_list else case_list[0]
    closed_chain = DualArmClosedChain(cfg)

    rows: list[BenchmarkMetrics] = []
    b3_nominal_timing: dict[str, dict[str, float]] = {}
    fig2_smoothness: dict[str, Any] = {"case_id": target_case, "methods": {}}
    fig3_toppra: dict[str, Any] = {"case_id": target_case, "weld_segment": None}
    target_ours_segments: list[DualTrajectory] | None = None

    for case_id in case_list:
        asset = build_builtin_weldment(case_id)
        seams = extract_weldment_seams(asset)
        checker = DualArmCollisionChecker(cfg, closed_chain, asset)

        for method in method_list:
            t0 = time.perf_counter()
            segments = plan_weldment_full_cycle(asset, seams, closed_chain, checker, method=method, seed=42)

            weld_segs = [s for s in segments if s.segment_type == "weld"]
            valid_segs = [s for s in segments if s.q_traj_rad.shape[0] >= 2]
            valid_weld_segs = [s for s in weld_segs if s.q_traj_rad.shape[0] >= 2]
            all_segs_valid = bool(segments) and (len(valid_segs) == len(segments))
            all_welds_valid = bool(weld_segs) and (len(valid_weld_segs) == len(weld_segs))

            topp_results: list[ToppResult] = []
            if all_segs_valid:
                scale = _B3_CONSERVATIVE_SCALE if method == "b3_stage1_dp" else 1.0
                topp_results = solve_full_cycle_toppra(segments, cfg, conservative_scale=scale)
            elif valid_segs:
                scale = _B3_CONSERVATIVE_SCALE if method == "b3_stage1_dp" else 1.0
                topp_results = solve_full_cycle_toppra(valid_segs, cfg, conservative_scale=scale)

            solve_time_s = time.perf_counter() - t0

            if method == "b3_stage1_dp" and all_segs_valid:
                topp_nom = solve_full_cycle_toppra(segments, cfg, conservative_scale=1.0)
                nom_weld_topps = [tr for tr in topp_nom if tr.segment_type == "weld"]
                b3_nominal_timing[case_id] = {
                    "b3_nominal_time_s": float(sum(tr.total_time_s for tr in topp_nom)),
                    "b3_nominal_weld_time_s": float(sum(tr.total_time_s for tr in nom_weld_topps)),
                    "b3_nominal_retention_pct": weighted_retention_pct(nom_weld_topps, seams),
                }

            # Gate feasibility and aggregate telemetry without letting empty 0.0 defaults pass as ideal.
            if all_segs_valid and all_welds_valid:
                feasible = all(bool(s.feasible) for s in segments)
                min_clr = float(min(s.min_clearance_mm for s in valid_segs))
                collision_free = min_clr > 0.0
                max_grav = float(max(s.max_gravity_dev_deg for s in valid_weld_segs))
                rms_grav = float(np.sqrt(np.mean([s.rms_gravity_dev_deg ** 2 for s in valid_weld_segs])))
                max_pos = float(max(s.max_pos_err_mm for s in valid_weld_segs))
                max_ori = float(max(s.max_ori_err_deg for s in valid_weld_segs))
                min_sig = float(min(s.min_sigma for s in valid_segs))
                min_q5 = float(min(s.min_abs_q5_deg for s in valid_segs))
                rms_acc = float(np.sqrt(np.mean([s.rms_acc_rad_s2 ** 2 for s in valid_weld_segs])))
                rms_jerk = float(np.sqrt(np.mean([s.rms_jerk_rad_s3 ** 2 for s in valid_weld_segs])))
                weld_topps = [tr for tr in topp_results if tr.segment_type == "weld"]
                ret_pct = weighted_retention_pct(weld_topps, seams)
                total_time_s = float(sum(tr.total_time_s for tr in topp_results))
            else:
                feasible = False
                collision_free = False
                min_clr = float(min(s.min_clearance_mm for s in valid_segs)) if valid_segs else -999.0
                if not all_welds_valid:
                    # Empty DP trajectory (dp_res.feasible == False) has default 0.0s; mark infeasible explicitly.
                    min_clr = min(min_clr, -999.0)
                    max_grav = 180.0
                    rms_grav = 180.0
                    max_pos = 999.0
                    max_ori = 180.0
                    min_sig = 0.0
                    min_q5 = 0.0
                    rms_acc = 0.0
                    rms_jerk = 0.0
                    ret_pct = 0.0
                    total_time_s = 0.0
                else:
                    max_grav = float(max(s.max_gravity_dev_deg for s in valid_weld_segs))
                    rms_grav = float(np.sqrt(np.mean([s.rms_gravity_dev_deg ** 2 for s in valid_weld_segs])))
                    max_pos = float(max(s.max_pos_err_mm for s in valid_weld_segs))
                    max_ori = float(max(s.max_ori_err_deg for s in valid_weld_segs))
                    min_sig = float(min(s.min_sigma for s in valid_segs))
                    min_q5 = float(min(s.min_abs_q5_deg for s in valid_segs))
                    rms_acc = float(np.sqrt(np.mean([s.rms_acc_rad_s2 ** 2 for s in valid_weld_segs])))
                    rms_jerk = float(np.sqrt(np.mean([s.rms_jerk_rad_s3 ** 2 for s in valid_weld_segs])))
                    weld_topps = [tr for tr in topp_results if tr.segment_type == "weld"]
                    ret_pct = weighted_retention_pct(weld_topps, seams)
                    total_time_s = float(sum(tr.total_time_s for tr in topp_results))

            metrics = BenchmarkMetrics(
                case_id=case_id,
                method=method,
                feasible=feasible,
                collision_free=collision_free,
                min_clearance_mm=min_clr,
                max_gravity_dev_deg=max_grav,
                rms_gravity_dev_deg=rms_grav,
                max_pos_err_mm=max_pos,
                max_ori_err_deg=max_ori,
                min_sigma=min_sig,
                min_abs_q5_deg=min_q5,
                rms_acc_rad_s2=rms_acc,
                rms_jerk_rad_s3=rms_jerk,
                const_speed_retention_pct=ret_pct,
                total_time_s=total_time_s,
                solve_time_s=solve_time_s,
            )
            rows.append(metrics)

            if case_id == target_case and valid_weld_segs:
                w0 = valid_weld_segs[0]
                if method in ("b3_stage1_dp", "ours") and w0.q_traj_rad.shape[0] >= 5:
                    fig2_smoothness["methods"][method] = _compute_smoothness_series(
                        w0, seams[0], cfg.process.weld_speed_mm_s
                    )
                if method == "ours" and all_segs_valid:
                    target_ours_segments = segments
                    w0_idx = next(i for i, s in enumerate(segments) if s.segment_type == "weld")
                    fig3_toppra["weld_segment"] = _compute_toppra_envelopes(
                        segments[w0_idx], topp_results[w0_idx], cfg
                    )

    speed_sweep: list[dict[str, Any]] = []
    if target_ours_segments is not None and sweep_speeds:
        target_asset = build_builtin_weldment(target_case)
        target_seams = extract_weldment_seams(target_asset)
        for spd in sweep_speeds:
            sw_topps = solve_full_cycle_toppra(target_ours_segments, cfg, weld_speed_mm_s=spd)
            sw_welds = [tr for tr in sw_topps if tr.segment_type == "weld"]
            all_labels = [lbl for tr in sw_welds for lbl in tr.bottleneck_labels]
            n_lbl = max(len(all_labels), 1)
            raw_counts = dict(Counter(all_labels))
            grp_counts = _aggregate_bottleneck_groups(all_labels)
            grp_pcts = {k: float(100.0 * v / n_lbl) for k, v in grp_counts.items()}
            rel_speeds = np.concatenate([tr.rel_tcp_speed_mm_s for tr in sw_welds]) if sw_welds else np.zeros(1)
            speed_sweep.append(
                {
                    "case_id": target_case,
                    "speed_mm_s": float(spd),
                    "weld_time_s": float(sum(tr.total_time_s for tr in sw_welds)),
                    "cycle_time_s": float(sum(tr.total_time_s for tr in sw_topps)),
                    "const_speed_retention_pct": weighted_retention_pct(sw_welds, target_seams),
                    "mean_rel_speed_mm_s": float(np.mean(rel_speeds)),
                    "max_rel_speed_mm_s": float(np.max(rel_speeds)),
                    "bottleneck_counts": raw_counts,
                    "bottleneck_group_counts": grp_counts,
                    "bottleneck_group_pcts": grp_pcts,
                }
            )

    summary_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "cases": case_list,
        "methods": method_list,
        "nominal_weld_speed_mm_s": float(cfg.process.weld_speed_mm_s),
        "b3_conservative_scale": _B3_CONSERVATIVE_SCALE,
        "rows": [m.model_dump() for m in rows],
        "b3_nominal_timing": b3_nominal_timing,
        "fig2_smoothness": fig2_smoothness,
        "fig3_toppra": fig3_toppra,
        "speed_sweep": speed_sweep,
    }

    summary_path = target_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, allow_nan=False), encoding="utf-8")

    csv_path = target_dir / "ablation_table.csv"
    fieldnames = list(BenchmarkMetrics.model_fields.keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for m in rows:
            writer.writerow(m.model_dump())

    md_path = target_dir / "ablation_table.md"
    md_path.write_text(
        _build_ablation_markdown(rows, b3_nominal_timing, speed_sweep, target_case),
        encoding="utf-8",
    )

    return summary_payload
