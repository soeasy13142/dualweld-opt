"""Single-file self-contained Plotly 3D dual-arm animation and 2x2 diagnostic HTML exporter."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dualweld_opt.collision.scene import DualArmCollisionChecker
from dualweld_opt.geometry.weldments import WeldmentAsset
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import rot_x, rot_y, rot_z
from dualweld_opt.models import DualTrajectory, ToppResult

_MAX_ANIM_FRAMES = 72
_MAX_DIAG_POINTS = 320
_MAX_DISPLAY_FACES = 6000
_VECTOR_LEN_MM = 180.0


def _interp_trajectory_to_topp(
    seg: DualTrajectory,
    topp: ToppResult,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Interpolate joint trajectory, seam points, and redundancy vector onto ``topp.s_grid``."""
    s_in = np.asarray(seg.s_grid, dtype=np.float64)
    q_in = np.asarray(seg.q_traj_rad, dtype=np.float64)
    s_eval = np.asarray(topp.s_grid, dtype=np.float64)

    if q_in.shape[0] == s_eval.shape[0] and np.allclose(s_in, s_eval, atol=1e-12):
        q_eval = q_in.copy()
    else:
        q_eval = np.column_stack([np.interp(s_eval, s_in, q_in[:, c]) for c in range(12)])

    seam_eval: np.ndarray | None = None
    if seg.segment_type == "weld" and seg.seam_points_part_mm is not None:
        pts_in = np.asarray(seg.seam_points_part_mm, dtype=np.float64)
        if pts_in.shape[0] == s_eval.shape[0] and np.allclose(s_in, s_eval, atol=1e-12):
            seam_eval = pts_in.copy()
        else:
            seam_eval = np.column_stack([np.interp(s_eval, s_in, pts_in[:, c]) for c in range(3)])

    r_eval: np.ndarray | None = None
    if seg.r_traj is not None:
        r_in = np.asarray(seg.r_traj, dtype=np.float64)
        if r_in.shape[0] == s_eval.shape[0] and np.allclose(s_in, s_eval, atol=1e-12):
            r_eval = r_in.copy()
        else:
            r_eval = np.column_stack([np.interp(s_eval, s_in, r_in[:, c]) for c in range(r_in.shape[1])])

    return q_eval, seam_eval, r_eval


def _downsample_indices(n_total: int, max_pts: int, required_idx: list[int] | None = None) -> np.ndarray:
    """Uniformly subsample indices in ``[0, n_total - 1]`` while keeping key boundary indices."""
    if n_total <= max_pts:
        return np.arange(n_total, dtype=int)
    base = set(np.linspace(0, n_total - 1, max_pts, dtype=int).tolist())
    base.add(0)
    base.add(n_total - 1)
    if required_idx:
        for idx in required_idx:
            if 0 <= idx < n_total:
                base.add(int(idx))
    return np.array(sorted(base), dtype=int)


def _bottleneck_group(label: str) -> str:
    if label == "Laser_ConstSpeed":
        return "激光恒速限制 (Laser_ConstSpeed)"
    if label.startswith("ROB1_"):
        return "ROB_1 关节速度/加速度瓶颈"
    return "ROB_2 关节速度/加速度瓶颈"


def _build_combined_seam_local(segments: list[DualTrajectory]) -> np.ndarray | None:
    """Stack all weld seam curves in part frame with NaN separators for 3D plotting."""
    chunks: list[np.ndarray] = []
    for seg in segments:
        if seg.segment_type == "weld" and seg.seam_points_part_mm is not None:
            pts = np.asarray(seg.seam_points_part_mm, dtype=np.float64)
            if pts.shape[0] >= 2:
                if chunks:
                    chunks.append(np.full((1, 3), np.nan, dtype=np.float64))
                chunks.append(pts)
    if not chunks:
        return None
    return np.vstack(chunks)


def _cluster_mesh_for_display(
    verts: np.ndarray,
    faces: np.ndarray,
    max_faces: int = _MAX_DISPLAY_FACES,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce dense display meshes via pure-NumPy spatial vertex clustering without mutating inputs."""
    if faces.shape[0] <= max_faces:
        return verts, faces

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    max_span = float(np.max(hi - lo))
    if max_span <= 1e-9:
        keep_idx = np.linspace(0, faces.shape[0] - 1, max_faces, dtype=np.int64)
        f_sub = faces[keep_idx]
        used, remapped = np.unique(f_sub, return_inverse=True)
        return verts[used].copy(), remapped.reshape(f_sub.shape).astype(np.int64)

    def _cluster_at(res: int) -> tuple[np.ndarray, np.ndarray]:
        cell = max_span / float(res)
        grid_idx = np.floor((verts - lo) / cell).astype(np.int64)
        uniq_cells, inverse = np.unique(grid_idx, axis=0, return_inverse=True)
        f_mapped = inverse[faces]
        non_dup = (
            (f_mapped[:, 0] != f_mapped[:, 1])
            & (f_mapped[:, 1] != f_mapped[:, 2])
            & (f_mapped[:, 0] != f_mapped[:, 2])
        )
        f_valid = f_mapped[non_dup]
        if f_valid.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        f_sorted = np.sort(f_valid, axis=1)
        _, uniq_face_idx = np.unique(f_sorted, axis=0, return_index=True)
        f_out = f_valid[np.sort(uniq_face_idx)]

        n_clusters = uniq_cells.shape[0]
        counts = np.bincount(inverse, minlength=n_clusters).astype(np.float64)
        v_out = np.column_stack(
            [
                np.bincount(inverse, weights=verts[:, axis], minlength=n_clusters) / counts
                for axis in range(3)
            ]
        )

        e1 = v_out[f_out[:, 1]] - v_out[f_out[:, 0]]
        e2 = v_out[f_out[:, 2]] - v_out[f_out[:, 0]]
        area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
        f_out = f_out[area2 > 1e-12]
        if f_out.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

        used, remapped = np.unique(f_out, return_inverse=True)
        return v_out[used].astype(np.float64, copy=False), remapped.reshape(f_out.shape).astype(np.int64)

    res_hi = max(4, min(256, int(math.ceil(math.sqrt(max_faces) * 1.5))))
    v_hi, f_hi = _cluster_at(res_hi)
    if f_hi.shape[0] <= max_faces and f_hi.shape[0] > 0:
        return v_hi, f_hi

    best_v: np.ndarray | None = None
    best_f: np.ndarray | None = None
    lo_r = 2
    hi_r = res_hi - 1
    while lo_r <= hi_r:
        mid_r = (lo_r + hi_r) // 2
        v_mid, f_mid = _cluster_at(mid_r)
        if f_mid.shape[0] <= max_faces:
            if f_mid.shape[0] > 0:
                best_v, best_f = v_mid, f_mid
            lo_r = mid_r + 1
        else:
            hi_r = mid_r - 1

    if best_v is not None and best_f is not None:
        return best_v, best_f

    # Fallback for extreme overlapping co-located geometry where even coarse clustering exceeds cap.
    v_fb, f_fb = _cluster_at(2)
    if f_fb.shape[0] > max_faces:
        keep_idx = np.linspace(0, f_fb.shape[0] - 1, max_faces, dtype=np.int64)
        f_sub = f_fb[keep_idx]
        used, remapped = np.unique(f_sub, return_inverse=True)
        return v_fb[used].copy(), remapped.reshape(f_sub.shape).astype(np.int64)
    if f_fb.shape[0] > 0:
        return v_fb, f_fb

    keep_idx = np.linspace(0, faces.shape[0] - 1, max_faces, dtype=np.int64)
    f_sub = faces[keep_idx]
    used, remapped = np.unique(f_sub, return_inverse=True)
    return verts[used].copy(), remapped.reshape(f_sub.shape).astype(np.int64)


def _prepare_display_mesh(weldment: WeldmentAsset) -> tuple[np.ndarray, np.ndarray]:
    """Return compact vertices and triangle indices suitable for lightweight Plotly Mesh3d."""
    verts = np.asarray(weldment.mesh_combined.vertices, dtype=np.float64)
    faces = np.asarray(weldment.mesh_combined.faces, dtype=np.int64)
    return _cluster_mesh_for_display(verts, faces, max_faces=_MAX_DISPLAY_FACES)


def export_interactive_3d_html(
    weldment: WeldmentAsset,
    segments: list[DualTrajectory],
    topp_results: list[ToppResult],
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    out_html: Path,
) -> Path:
    """Export a self-contained interactive 3D dual-arm animation + 2x2 diagnostic HTML report."""
    if not segments or len(segments) != len(topp_results):
        raise ValueError("segments and topp_results must be non-empty and equal length")

    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Concatenate full-cycle timeline across all segments.
    t_parts: list[np.ndarray] = []
    q_parts: list[np.ndarray] = []
    speed_parts: list[np.ndarray] = []
    bn_parts: list[str] = []
    seg_types: list[str] = []
    seam_pt_parts: list[np.ndarray] = []
    r_parts: list[np.ndarray] = []
    boundary_indices: list[int] = [0]

    t_offset = 0.0
    total_samples = 0
    for seg_i, (seg, topp) in enumerate(zip(segments, topp_results, strict=True)):
        q_seg, seam_seg, r_seg = _interp_trajectory_to_topp(seg, topp)
        t_seg = t_offset + np.asarray(topp.t_grid, dtype=np.float64)
        # Drop duplicated joint boundary sample except on first segment.
        sl = slice(None) if seg_i == 0 else slice(1, None)
        n_add = int(t_seg[sl].shape[0])
        if n_add == 0:
            continue

        t_parts.append(t_seg[sl])
        q_parts.append(q_seg[sl])
        speed_parts.append(np.asarray(topp.rel_tcp_speed_mm_s, dtype=np.float64)[sl])
        bn_parts.extend(topp.bottleneck_labels[sl])
        seg_types.extend([seg.segment_type] * n_add)
        if seam_seg is not None:
            seam_pt_parts.append(seam_seg[sl])
        else:
            seam_pt_parts.append(np.full((n_add, 3), np.nan, dtype=np.float64))
        if r_seg is not None:
            r_parts.append(r_seg[sl])
        else:
            r_parts.append(np.full((n_add, 9), np.nan, dtype=np.float64))

        total_samples += n_add
        boundary_indices.append(max(total_samples - 1, 0))
        t_offset = float(t_seg[-1])

    t_all = np.concatenate(t_parts)
    q_all = np.vstack(q_parts)
    speed_all = np.concatenate(speed_parts)
    seam_pt_all = np.vstack(seam_pt_parts)
    r_all = np.vstack(r_parts)

    # Diagnostic curves (~320 samples max for crisp plots and compact HTML).
    diag_idx = _downsample_indices(total_samples, _MAX_DIAG_POINTS, boundary_indices)
    t_diag = t_all[diag_idx]
    q_diag_rad = q_all[diag_idx]
    q_diag_deg = np.rad2deg(q_diag_rad)
    speed_diag = speed_all[diag_idx]
    bn_diag = [bn_parts[int(i)] for i in diag_idx]
    seam_pt_diag = seam_pt_all[diag_idx]

    sigma_diag = np.empty(len(diag_idx), dtype=np.float64)
    q5_diag = np.empty(len(diag_idx), dtype=np.float64)
    clr_arm_arm = np.empty(len(diag_idx), dtype=np.float64)
    clr_torch_part = np.empty(len(diag_idx), dtype=np.float64)
    clr_arm2_part = np.empty(len(diag_idx), dtype=np.float64)
    clr_env = np.empty(len(diag_idx), dtype=np.float64)

    for k in range(len(diag_idx)):
        q1 = q_diag_rad[k, :6]
        q2 = q_diag_rad[k, 6:]
        s1, _, q5_1 = closed_chain.rob1.manipulability_metrics(q1, closed_chain._flange1_tool)
        s2, _, q5_2 = closed_chain.rob2.manipulability_metrics(q2, closed_chain.cfg.laser_head)
        sigma_diag[k] = min(s1, s2)
        q5_diag[k] = min(q5_1, q5_2)

        sp_pt = seam_pt_diag[k]
        active_pt = sp_pt if np.all(np.isfinite(sp_pt)) else None
        rep = checker.check_state(q1, q2, active_weld_pt_part=active_pt)
        clr_arm_arm[k] = rep.per_class_clearance_mm["arm_arm"]
        clr_torch_part[k] = rep.per_class_clearance_mm["torch_part"]
        clr_arm2_part[k] = rep.per_class_clearance_mm["arm2_part"]
        clr_env[k] = rep.per_class_clearance_mm["env"]

    # Animation frames (~72 frames for smooth motion and <8 MB standalone file).
    anim_idx = _downsample_indices(total_samples, _MAX_ANIM_FRAMES, boundary_indices)
    verts_local, faces_local = _prepare_display_mesh(weldment)
    seam_local = _build_combined_seam_local(segments)
    grasp_tf = np.asarray(weldment.grasp_transform, dtype=np.float64)
    part_centroid_local = np.mean(verts_local, axis=0)

    frame_payloads: list[dict[str, Any]] = []
    for raw_i in anim_idx:
        idx = int(raw_i)
        q1 = q_all[idx, :6]
        q2 = q_all[idx, 6:]
        frames1 = closed_chain.rob1.fk_link_frames(q1)
        frames2 = closed_chain.rob2.fk_link_frames(q2)
        t_fl1 = frames1[6]
        t_fl2 = frames2[6]
        t_tcp2 = closed_chain.rob2.fk_tcp(q2, closed_chain.cfg.laser_head)
        t_wp = t_fl1 @ grasp_tf

        pts1 = np.vstack([f[:3, 3] for f in frames1])
        pts2 = np.vstack([f[:3, 3] for f in frames2])

        # Laser head link + active laser beam to weld point when segment_type == "weld".
        if seg_types[idx] == "weld":
            laser_pts = np.vstack([t_fl2[:3, 3], t_tcp2[:3, 3]])
        else:
            nozzle_tip = t_fl2[:3, 3] + 0.55 * (t_tcp2[:3, 3] - t_fl2[:3, 3])
            laser_pts = np.vstack([t_fl2[:3, 3], nozzle_tip])

        verts_w = np.round(verts_local @ t_wp[:3, :3].T + t_wp[:3, 3], 1)

        if seam_local is not None:
            seam_w = seam_local @ t_wp[:3, :3].T + t_wp[:3, 3]
        else:
            seam_w = np.full((1, 3), np.nan, dtype=np.float64)

        sp_pt = seam_pt_all[idx]
        is_weld = seg_types[idx] == "weld" and bool(np.all(np.isfinite(sp_pt)))
        active_pt = sp_pt if is_weld else None
        origin_w = (t_wp[:3, :3] @ sp_pt + t_wp[:3, 3]) if is_weld else (t_wp[:3, :3] @ part_centroid_local + t_wp[:3, 3])

        grav_pts = np.vstack([origin_w, origin_w + np.array([0.0, 0.0, _VECTOR_LEN_MM], dtype=np.float64)])

        r_row = r_all[idx]
        if is_weld and bool(np.all(np.isfinite(r_row))):
            r_ws = rot_z(float(r_row[3])) @ rot_x(float(r_row[7])) @ rot_y(float(r_row[8]))
            n_pool_w = r_ws[:, 2]
        elif is_weld:
            n_pool_w = -t_tcp2[:3, 2]
        else:
            n_pool_w = t_wp[:3, 2]
        n_pool_w = n_pool_w / max(float(np.linalg.norm(n_pool_w)), 1e-12)
        pool_pts = np.vstack([origin_w, origin_w + _VECTOR_LEN_MM * n_pool_w])

        rep = checker.check_state(q1, q2, active_weld_pt_part=active_pt)
        wit_a, wit_b = rep.closest_pts_world
        wit_pts = np.vstack([wit_a, wit_b])

        frame_payloads.append(
            {
                "t": float(t_all[idx]),
                "seg_type": seg_types[idx],
                "min_clr": float(rep.min_clearance_mm),
                "pts1": np.round(pts1, 1),
                "pts2": np.round(pts2, 1),
                "laser_pts": np.round(laser_pts, 1),
                "verts_w": verts_w,
                "seam_w": np.round(seam_w, 1),
                "grav_pts": np.round(grav_pts, 1),
                "pool_pts": np.round(pool_pts, 1),
                "wit_pts": np.round(wit_pts, 1),
            }
        )

    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[
            [{"type": "scene", "colspan": 2}, None],
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy", "secondary_y": True}, {"type": "xy"}],
        ],
        row_heights=[0.54, 0.23, 0.23],
        vertical_spacing=0.075,
        horizontal_spacing=0.075,
        subplot_titles=(
            f"3D 双臂闭链协同仿真视口 — {weldment.case_id}",
            "12轴关节角 (°) 与 ROB_2 J6 ±165° 线缆极限",
            "相对激光焊速 (mm/s) 与 TOPP-RA 瓶颈归因彩带",
            "双臂最小奇异值 σ_min(t) 与腕部裕度 |q_5(t)| (°)",
            "4类多体碰撞净空曲线 (mm)",
        ),
    )

    f0 = frame_payloads[0]
    anim_traces: list[int] = []

    def _add_anim_trace(trace: go.BaseTraceType, **loc_kwargs: Any) -> None:
        fig.add_trace(trace, **loc_kwargs)
        anim_traces.append(len(fig.data) - 1)

    # 8 animated 3D traces in row=1, col=1.
    _add_anim_trace(
        go.Scatter3d(
            x=f0["pts1"][:, 0],
            y=f0["pts1"][:, 1],
            z=f0["pts1"][:, 2],
            mode="lines+markers",
            name="ROB_1 机械臂 (持件)",
            line={"color": "#1d4ed8", "width": 8},
            marker={"size": 4, "color": "#1e3a8a"},
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Scatter3d(
            x=f0["pts2"][:, 0],
            y=f0["pts2"][:, 1],
            z=f0["pts2"][:, 2],
            mode="lines+markers",
            name="ROB_2 机械臂 (激光)",
            line={"color": "#dc2626", "width": 8},
            marker={"size": 4, "color": "#991b1b"},
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Scatter3d(
            x=f0["laser_pts"][:, 0],
            y=f0["laser_pts"][:, 1],
            z=f0["laser_pts"][:, 2],
            mode="lines+markers",
            name="ROB_2 激光头/光束",
            line={"color": "#f97316", "width": 6},
            marker={"size": 4, "color": "#ea580c"},
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Mesh3d(
            x=f0["verts_w"][:, 0],
            y=f0["verts_w"][:, 1],
            z=f0["verts_w"][:, 2],
            i=faces_local[:, 0].tolist(),
            j=faces_local[:, 1].tolist(),
            k=faces_local[:, 2].tolist(),
            name="工装焊件网格",
            color="#94a3b8",
            opacity=0.82,
            flatshading=True,
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Scatter3d(
            x=f0["seam_w"][:, 0],
            y=f0["seam_w"][:, 1],
            z=f0["seam_w"][:, 2],
            mode="lines",
            name="3D 焊缝轨迹",
            line={"color": "#10b981", "width": 5},
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Scatter3d(
            x=f0["grav_pts"][:, 0],
            y=f0["grav_pts"][:, 1],
            z=f0["grav_pts"][:, 2],
            mode="lines+markers",
            name="世界 +Z 重力参考矢",
            line={"color": "#0284c7", "width": 5},
            marker={"size": 3},
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Scatter3d(
            x=f0["pool_pts"][:, 0],
            y=f0["pool_pts"][:, 1],
            z=f0["pool_pts"][:, 2],
            mode="lines+markers",
            name="瞬时熔池法向",
            line={"color": "#7c3aed", "width": 5},
            marker={"size": 3},
        ),
        row=1,
        col=1,
    )
    _add_anim_trace(
        go.Scatter3d(
            x=f0["wit_pts"][:, 0],
            y=f0["wit_pts"][:, 1],
            z=f0["wit_pts"][:, 2],
            mode="lines+markers",
            name="最小净空见证线",
            line={"color": "#e11d48", "width": 4, "dash": "dash"},
            marker={"size": 4, "symbol": "diamond"},
        ),
        row=1,
        col=1,
    )

    # Compute clean y-ranges for diagnostic cursors.
    q_ymin = float(min(-180.0, np.min(q_diag_deg) - 10.0))
    q_ymax = float(max(180.0, np.max(q_diag_deg) + 10.0))
    v_target = next((float(tr.target_weld_speed_mm_s) for tr in topp_results if tr.target_weld_speed_mm_s is not None), 120.0)
    spd_ymax = float(max(v_target * 1.15, np.max(speed_diag) * 1.15, 20.0))
    sig_ymax = float(max(0.25, np.max(sigma_diag) * 1.15))
    clr_all_min = float(min(np.min(clr_arm_arm), np.min(clr_torch_part), np.min(clr_arm2_part), np.min(clr_env)))
    clr_all_max = float(max(np.max(clr_arm_arm), np.max(clr_torch_part), np.max(clr_arm2_part), np.max(clr_env)))
    clr_ymin = min(-10.0, clr_all_min - 10.0)
    clr_ymax = max(50.0, min(clr_all_max + 20.0, 350.0))

    # 4 animated time cursor traces across the 2x2 diagnostic subplots.
    t0_val = f0["t"]
    cursor_specs = [
        (2, 1, q_ymin, q_ymax, False),
        (2, 2, -0.08 * spd_ymax, spd_ymax, False),
        (3, 1, 0.0, sig_ymax, False),
        (3, 2, clr_ymin, clr_ymax, False),
    ]
    for r_i, c_i, y_lo, y_hi, sec_y in cursor_specs:
        _add_anim_trace(
            go.Scatter(
                x=[t0_val, t0_val],
                y=[y_lo, y_hi],
                mode="lines",
                line={"color": "#0f172a", "width": 1.6, "dash": "dot"},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=r_i,
            col=c_i,
            secondary_y=sec_y if (r_i == 3 and c_i == 1) else None,
        )

    # Static Subplot (2, 1): 12-DOF Joint Angles + ROB_2 J6 +/-165 deg limits.
    r1_palette = ["#1d4ed8", "#2563eb", "#3b82f6", "#0284c7", "#0ea5e9", "#0369a1"]
    r2_palette = ["#ea580c", "#f97316", "#d97706", "#ca8a04", "#db2777", "#dc2626"]
    for j in range(6):
        fig.add_trace(
            go.Scatter(
                x=t_diag,
                y=q_diag_deg[:, j],
                mode="lines",
                name=f"ROB_1 J{j + 1}",
                line={"color": r1_palette[j], "width": 1.4},
                legendgroup="joints",
                showlegend=(j in (0, 5)),
            ),
            row=2,
            col=1,
        )
    for j in range(6):
        fig.add_trace(
            go.Scatter(
                x=t_diag,
                y=q_diag_deg[:, 6 + j],
                mode="lines",
                name=f"ROB_2 J{j + 1}" + (" (线缆轴)" if j == 5 else ""),
                line={"color": r2_palette[j], "width": 2.4 if j == 5 else 1.4, "dash": "solid" if j == 5 else "dash"},
                legendgroup="joints",
                showlegend=(j in (0, 5)),
            ),
            row=2,
            col=1,
        )
    for lim_val, lim_lbl in ((165.0, "ROB_2 J6 ±165° 限位"), (-165.0, None)):
        fig.add_trace(
            go.Scatter(
                x=[float(t_diag[0]), float(t_diag[-1])],
                y=[lim_val, lim_val],
                mode="lines",
                name=lim_lbl or "ROB_2 J6 -165°",
                line={"color": "#dc2626", "width": 1.6, "dash": "dash"},
                showlegend=(lim_lbl is not None),
            ),
            row=2,
            col=1,
        )

    # Static Subplot (2, 2): Relative weld speed + TOPP-RA bottleneck color band.
    fig.add_trace(
        go.Scatter(
            x=t_diag,
            y=speed_diag,
            mode="lines",
            name="相对激光焊速 (mm/s)",
            line={"color": "#0f172a", "width": 2.3},
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(t_diag[0]), float(t_diag[-1])],
            y=[v_target, v_target],
            mode="lines",
            name=f"目标焊速 ({v_target:.0f} mm/s)",
            line={"color": "#64748b", "width": 1.4, "dash": "dash"},
        ),
        row=2,
        col=2,
    )
    bn_colors = {
        "激光恒速限制 (Laser_ConstSpeed)": "#10b981",
        "ROB_1 关节速度/加速度瓶颈": "#2563eb",
        "ROB_2 关节速度/加速度瓶颈": "#ef4444",
    }
    bn_groups = [_bottleneck_group(lbl) for lbl in bn_diag]
    for grp_name, col_hex in bn_colors.items():
        mask = [i for i, g in enumerate(bn_groups) if g == grp_name]
        if mask:
            fig.add_trace(
                go.Scatter(
                    x=t_diag[mask],
                    y=np.full(len(mask), -0.04 * spd_ymax, dtype=np.float64),
                    mode="markers",
                    name=f"瓶颈: {grp_name}",
                    marker={"color": col_hex, "size": 6, "symbol": "square"},
                    text=[bn_diag[i] for i in mask],
                    hovertemplate="t=%{x:.2f}s<br>瓶颈=%{text}<extra></extra>",
                ),
                row=2,
                col=2,
            )

    # Static Subplot (3, 1): Dual-arm min sigma (left) & min |q5| (right).
    fig.add_trace(
        go.Scatter(
            x=t_diag,
            y=sigma_diag,
            mode="lines",
            name="最小奇异值 σ_min(t)",
            line={"color": "#2563eb", "width": 2.1},
        ),
        row=3,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=[float(t_diag[0]), float(t_diag[-1])],
            y=[0.03, 0.03],
            mode="lines",
            name="σ_min 安全门限 (0.03)",
            line={"color": "#1d4ed8", "width": 1.2, "dash": "dash"},
        ),
        row=3,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=t_diag,
            y=q5_diag,
            mode="lines",
            name="腕部奇异裕度 |q_5(t)| (°)",
            line={"color": "#d97706", "width": 2.0, "dash": "dot"},
        ),
        row=3,
        col=1,
        secondary_y=True,
    )

    # Static Subplot (3, 2): 4-class collision clearances.
    clr_series = (
        ("arm_arm (臂间)", clr_arm_arm, "#2563eb"),
        ("torch_part (焊枪-工件)", clr_torch_part, "#10b981"),
        ("arm2_part (ROB2-工件)", clr_arm2_part, "#f59e0b"),
        ("env (环境/地面/围栏)", clr_env, "#8b5cf6"),
    )
    for cname, cvals, ccolor in clr_series:
        fig.add_trace(
            go.Scatter(
                x=t_diag,
                y=cvals,
                mode="lines",
                name=cname,
                line={"color": ccolor, "width": 1.9},
            ),
            row=3,
            col=2,
        )
    fig.add_trace(
        go.Scatter(
            x=[float(t_diag[0]), float(t_diag[-1])],
            y=[0.0, 0.0],
            mode="lines",
            name="碰撞红线 (0 mm)",
            line={"color": "#dc2626", "width": 1.5, "dash": "dash"},
        ),
        row=3,
        col=2,
    )

    # Build Plotly animation frames + time slider.
    frames: list[go.Frame] = []
    slider_steps: list[dict[str, Any]] = []
    for f_idx, fp in enumerate(frame_payloads):
        fname = f"f_{f_idx}"
        frames.append(
            go.Frame(
                name=fname,
                traces=anim_traces,
                data=[
                    go.Scatter3d(x=fp["pts1"][:, 0], y=fp["pts1"][:, 1], z=fp["pts1"][:, 2]),
                    go.Scatter3d(x=fp["pts2"][:, 0], y=fp["pts2"][:, 1], z=fp["pts2"][:, 2]),
                    go.Scatter3d(x=fp["laser_pts"][:, 0], y=fp["laser_pts"][:, 1], z=fp["laser_pts"][:, 2]),
                    go.Mesh3d(
                        x=fp["verts_w"][:, 0],
                        y=fp["verts_w"][:, 1],
                        z=fp["verts_w"][:, 2],
                    ),
                    go.Scatter3d(x=fp["seam_w"][:, 0], y=fp["seam_w"][:, 1], z=fp["seam_w"][:, 2]),
                    go.Scatter3d(x=fp["grav_pts"][:, 0], y=fp["grav_pts"][:, 1], z=fp["grav_pts"][:, 2]),
                    go.Scatter3d(x=fp["pool_pts"][:, 0], y=fp["pool_pts"][:, 1], z=fp["pool_pts"][:, 2]),
                    go.Scatter3d(x=fp["wit_pts"][:, 0], y=fp["wit_pts"][:, 1], z=fp["wit_pts"][:, 2]),
                    go.Scatter(x=[fp["t"], fp["t"]], y=[q_ymin, q_ymax]),
                    go.Scatter(x=[fp["t"], fp["t"]], y=[-0.08 * spd_ymax, spd_ymax]),
                    go.Scatter(x=[fp["t"], fp["t"]], y=[0.0, sig_ymax]),
                    go.Scatter(x=[fp["t"], fp["t"]], y=[clr_ymin, clr_ymax]),
                ],
            )
        )
        slider_steps.append(
            {
                "args": [[fname], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                "label": f"{fp['t']:.2f}s",
                "method": "animate",
            }
        )

    fig.frames = frames

    fig.update_layout(
        title={
            "text": f"DualWeld-Opt 双臂 12-DOF 闭链激光焊接交互式仿真与诊断报告 ({weldment.case_id})",
            "x": 0.5,
            "font": {"size": 17},
        },
        height=1120,
        template="plotly_white",
        legend={"orientation": "v", "x": 1.02, "y": 0.98, "font": {"size": 10}},
        margin={"l": 55, "r": 210, "t": 80, "b": 70},
        scene={
            "xaxis": {"title": "世界 X (mm)", "range": [-1250, 1250]},
            "yaxis": {"title": "世界 Y (mm)", "range": [-1450, 1450]},
            "zaxis": {"title": "世界 Z (mm)", "range": [0, 1850]},
            "aspectmode": "manual",
            "aspectratio": {"x": 1.0, "y": 1.15, "z": 0.75},
            "camera": {"eye": {"x": 1.45, "y": -0.65, "z": 0.95}},
        },
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.02,
                "y": 0.48,
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ 播放",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 65, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "⏸ 暂停",
                        "method": "animate",
                        "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.16,
                "y": 0.48,
                "len": 0.80,
                "currentvalue": {"prefix": "仿真时间: ", "font": {"size": 12}},
                "pad": {"t": 8, "b": 8},
                "steps": slider_steps,
            }
        ],
    )

    fig.update_xaxes(title_text="时间 (s)", row=2, col=1)
    fig.update_yaxes(title_text="关节角 (°)", range=[q_ymin, q_ymax], row=2, col=1)
    fig.update_xaxes(title_text="时间 (s)", row=2, col=2)
    fig.update_yaxes(title_text="相对焊速 (mm/s)", range=[-0.08 * spd_ymax, spd_ymax], row=2, col=2)
    fig.update_xaxes(title_text="时间 (s)", row=3, col=1)
    fig.update_yaxes(title_text="σ_min", range=[0.0, sig_ymax], row=3, col=1, secondary_y=False)
    fig.update_yaxes(title_text="|q_5| (°)", row=3, col=1, secondary_y=True)
    fig.update_xaxes(title_text="时间 (s)", row=3, col=2)
    fig.update_yaxes(title_text="净空 (mm)", range=[clr_ymin, clr_ymax], row=3, col=2)

    fig.write_html(str(out_path), include_plotlyjs=True, auto_open=False)
    return out_path
