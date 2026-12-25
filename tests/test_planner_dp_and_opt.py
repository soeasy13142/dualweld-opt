"""Unit and integration tests for Task 5: Stage I global DP & Stage II C2 B-spline refinement."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from dualweld_opt.collision import DualArmCollisionChecker
from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    build_builtin_weldment,
    build_seam_curve,
    extract_seam_from_dual_mesh,
)
from dualweld_opt.kinematics import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import inv_tf, rot_to_so3_vec
from dualweld_opt.planner import (
    ContinuousOptConfig,
    DPPlannerConfig,
    GlobalDPResult,
    refine_trajectory_continuous,
    solve_global_dp,
)


def _load_case(case_id: str, seam_idx: int = 0, *, num_samples: int = 120):
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment(case_id)
    spec = asset.seam_specs[seam_idx]
    loops = extract_seam_from_dual_mesh(
        asset.part_meshes[spec["part_a"]],
        asset.part_meshes[spec["part_b"]],
        closed_hint=spec["closed"],
    )
    pts, nrms, dihs = loops[0]
    seam = build_seam_curve(
        pts,
        nrms,
        dihs,
        closed=spec["closed"],
        num_samples=num_samples,
        seam_id=spec["seam_id"],
    )
    checker = DualArmCollisionChecker(cfg, chain, asset)
    return cfg, chain, asset, seam, checker


def _rms_jerk_rad_s3(q_traj: np.ndarray, s_grid: np.ndarray, total_length_mm: float, weld_speed_mm_s: float, *, closed: bool) -> float:
    total_time = total_length_mm / weld_speed_mm_s
    t = s_grid * total_time
    if closed and len(t) >= 5 and math.isclose(float(s_grid[-1] - s_grid[0]), 1.0, abs_tol=1e-9):
        # Drop duplicate end node and evaluate periodic central differences removing linear winding.
        q_per = q_traj[:-1]
        wrap = q_traj[-1] - q_traj[0]
        dt = float(t[1] - t[0])
        q_prev = np.vstack([q_per[-1:] - wrap, q_per[:-1]])
        q_next = np.vstack([q_per[1:], q_per[:1] + wrap])
        vel = (q_next - q_prev) / (2.0 * dt)
        acc = (q_next - 2.0 * q_per + q_prev) / (dt * dt)
        acc_prev = np.vstack([acc[-1:], acc[:-1]])
        acc_next = np.vstack([acc[1:], acc[:1]])
        jerk = (acc_next - acc_prev) / (2.0 * dt)
        return float(np.sqrt(np.mean(jerk * jerk)))
    vel = np.gradient(q_traj, t, axis=0)
    acc = np.gradient(vel, t, axis=0)
    jerk = np.gradient(acc, t, axis=0)
    return float(np.sqrt(np.mean(jerk * jerk)))


def _assert_branch_and_limit_invariants(
    q_traj: np.ndarray,
    chain: DualArmClosedChain,
    branch1_id: int,
    branch2_id: int,
    *,
    min_q5_deg: float = 5.0,
) -> None:
    lo1 = np.deg2rad(np.asarray(chain.cfg.rob1.joint_lower_deg))
    hi1 = np.deg2rad(np.asarray(chain.cfg.rob1.joint_upper_deg))
    lo2 = np.deg2rad(np.asarray(chain.cfg.rob2.joint_lower_deg))
    hi2 = np.deg2rad(np.asarray(chain.cfg.rob2.joint_upper_deg))

    q1 = q_traj[:, :6]
    q2 = q_traj[:, 6:]
    assert np.all(np.isfinite(q_traj))
    assert np.all(q1 >= lo1 - 1e-6) and np.all(q1 <= hi1 + 1e-6)
    assert np.all(q2 >= lo2 - 1e-6) and np.all(q2 <= hi2 + 1e-6)
    # ROB_2 J6 strictly within umbilical anti-windup soft limit [-165, +165] deg.
    assert np.all(np.rad2deg(q2[:, 5]) >= -165.0 - 1e-4)
    assert np.all(np.rad2deg(q2[:, 5]) <= 165.0 + 1e-4)

    # Constant q5 sign on both arms and abs(q5) >= min_q5_deg.
    assert np.all(np.abs(np.rad2deg(q1[:, 4])) >= min_q5_deg - 1e-4)
    assert np.all(np.abs(np.rad2deg(q2[:, 4])) >= min_q5_deg - 1e-4)
    assert np.all(np.sign(q1[:, 4]) == np.sign(q1[0, 4]))
    assert np.all(np.sign(q2[:, 4]) == np.sign(q2[0, 4]))

    # No sudden ~360 deg snap between consecutive samples on any axis.
    max_step_deg = float(np.max(np.abs(np.rad2deg(np.diff(q_traj, axis=0)))))
    assert max_step_deg < 90.0, f"Unexpected joint jump of {max_step_deg:.2f} deg"

    # Verify exact IK branch_id (cfx) stays locked at sampled waypoints.
    for idx in np.linspace(0, len(q_traj) - 1, min(15, len(q_traj)), dtype=int):
        t_fl1 = chain.rob1.fk_flange(q1[idx])
        t_tcp2 = chain.rob2.fk_tcp(q2[idx], chain.cfg.laser_head)
        sols1 = [
            s
            for s in chain.rob1.solve_ik_8branch(t_fl1, chain._flange1_tool, ref_q=q1[idx])
            if s.branch_id == branch1_id and s.in_limits
        ]
        sols2 = [
            s
            for s in chain.rob2.solve_ik_8branch(t_tcp2, chain.cfg.laser_head, ref_q=q2[idx])
            if s.branch_id == branch2_id and s.in_limits
        ]
        assert sols1, f"ROB_1 branch {branch1_id} lost at index {idx}"
        assert sols2, f"ROB_2 branch {branch2_id} lost at index {idx}"
        assert float(np.max(np.abs(sols1[0].q_rad - q1[idx]))) < 1e-3
        assert float(np.max(np.abs(sols2[0].q_rad - q2[idx]))) < 1e-3


@pytest.mark.parametrize("case_id", ["case1_ortho_saddle", "case2_oblique_saddle45"])
def test_stage1_global_dp_solves_ortho_and_oblique45_saddle(case_id: str) -> None:
    cfg, chain, asset, seam, checker = _load_case(case_id)
    t0 = time.perf_counter()
    dp_res = solve_global_dp(seam, asset.grasp_transform, chain, checker, config=DPPlannerConfig())
    elapsed = time.perf_counter() - t0

    assert isinstance(dp_res, GlobalDPResult)
    assert dp_res.feasible is True, f"Stage I failed on {case_id}"
    assert math.isfinite(dp_res.cost)
    assert elapsed < 30.0, f"Stage I took too long on {case_id}: {elapsed:.2f}s"
    assert dp_res.q_traj_rad.shape[1] == 12
    assert dp_res.r_traj.shape == (len(dp_res.s_grid), 9)
    assert dp_res.conf1[3] == dp_res.branch1_id
    assert dp_res.conf2[3] == dp_res.branch2_id

    _assert_branch_and_limit_invariants(dp_res.q_traj_rad, chain, dp_res.branch1_id, dp_res.branch2_id)

    # Zero collision at every Stage I waypoint.
    for k in range(len(dp_res.s_grid)):
        idx = (dp_res.start_index + round(float(dp_res.s_grid[k]) * len(seam.samples))) % len(seam.samples)
        rep = checker.check_state(
            dp_res.q_traj_rad[k, :6],
            dp_res.q_traj_rad[k, 6:],
            active_weld_pt_part=seam.samples[idx].pos_mm,
        )
        assert rep.is_collision is False, f"{case_id} Stage I collision at k={k}: {rep.pair_name} ({rep.min_clearance_mm:.2f} mm)"


def test_stage2_continuous_refinement_reduces_jerk_and_holds_closed_chain_gate() -> None:
    cfg, chain, asset, seam, checker = _load_case("case2_oblique_saddle45")
    dp_res = solve_global_dp(seam, asset.grasp_transform, chain, checker, config=DPPlannerConfig())
    assert dp_res.feasible is True

    opt_cfg = ContinuousOptConfig(num_ctrl_pts=16, num_eval_pts=180, max_iter=120)
    traj = refine_trajectory_continuous(seam, asset.grasp_transform, dp_res, chain, checker, config=opt_cfg)

    assert traj.feasible is True
    assert traj.segment_type == "weld"
    assert traj.seam_id == seam.seam_id
    assert traj.closed is True
    assert traj.q_traj_rad.shape == (180, 12)
    assert traj.r_traj is not None and traj.r_traj.shape == (180, 9)
    assert traj.seam_points_part_mm is not None and traj.seam_points_part_mm.shape == (180, 3)
    assert traj.world_part_poses is not None and traj.world_part_poses.shape == (180, 4, 4)
    assert traj.world_tcp2_poses is not None and traj.world_tcp2_poses.shape == (180, 4, 4)

    _assert_branch_and_limit_invariants(traj.q_traj_rad, chain, dp_res.branch1_id, dp_res.branch2_id)

    # Closed-chain accuracy and gravity gates.
    assert traj.max_pos_err_mm < 0.05, f"max_pos_err_mm={traj.max_pos_err_mm:.4f}"
    assert traj.max_ori_err_deg < 0.05, f"max_ori_err_deg={traj.max_ori_err_deg:.4f}"
    assert traj.max_gravity_dev_deg <= cfg.process.max_gravity_dev_deg + 1e-6
    assert traj.min_abs_q5_deg >= cfg.process.min_q5_deg - 1e-4
    assert traj.min_sigma > 0.02

    # Apples-to-apples jerk comparison against Stage I DP evaluated on the exact same 180-pt grid.
    from dualweld_opt.planner.global_dp import ContinuousSeam, FastRobotIK

    c_seam = ContinuousSeam(seam, start_index=dp_res.start_index)
    ik1 = FastRobotIK(chain.rob1, chain._flange1_tool)
    ik2 = FastRobotIK(chain.rob2, cfg.laser_head)
    s_eval = traj.s_grid
    r_dp_eval = np.column_stack([np.interp(s_eval, dp_res.s_grid, dp_res.r_traj[:, c]) for c in range(9)])
    q_dp_eval = np.empty_like(traj.q_traj_rad)
    ref1 = dp_res.q_traj_rad[0, :6].copy()
    ref2 = dp_res.q_traj_rad[0, 6:].copy()
    for k, s_val in enumerate(s_eval):
        _, tf1, ttcp2 = chain.redundancy_to_world_targets(c_seam.sample_at(float(s_val)), asset.grasp_transform, r_dp_eval[k])
        q1_k, _, _ = ik1.solve_branch(tf1, dp_res.branch1_id, ref_q=ref1, require_continuous_unwrap=True)
        q2_k, _, _ = ik2.solve_branch(ttcp2, dp_res.branch2_id, ref_q=ref2, require_continuous_unwrap=True)
        assert q1_k is not None and q2_k is not None
        q_dp_eval[k, :6] = q1_k
        q_dp_eval[k, 6:] = q2_k
        ref1, ref2 = q1_k, q2_k

    jerk_dp = _rms_jerk_rad_s3(
        q_dp_eval,
        s_eval,
        seam.total_length_mm,
        cfg.process.weld_speed_mm_s,
        closed=True,
    )
    jerk_opt = traj.rms_jerk_rad_s3
    assert jerk_opt > 0.0
    reduction = (jerk_dp - jerk_opt) / max(jerk_dp, 1e-12)
    assert reduction >= 0.25, f"Expected >=25% jerk reduction, got {reduction*100:.1f}% (dp={jerk_dp:.3f}, opt={jerk_opt:.3f})"

    # Dense swept collision verification passes with zero collisions.
    sweep_rep = checker.verify_trajectory_clearance(
        traj.q_traj_rad,
        active_weld_pts_part=traj.seam_points_part_mm,
        max_joint_step_deg=1.5,
        max_seam_step_mm=3.0,
    )
    assert sweep_rep.is_collision is False, f"Swept collision: {sweep_rep.pair_name} ({sweep_rep.min_clearance_mm:.2f} mm)"
    assert sweep_rep.min_clearance_mm > 0.0
    assert traj.min_clearance_mm == pytest.approx(sweep_rep.min_clearance_mm, abs=1e-6)


def test_review_focus_3_quasi_periodic_closure_and_rob1_winding() -> None:
    cfg, chain, asset, seam, checker = _load_case("case2_oblique_saddle45")
    dp_res = solve_global_dp(seam, asset.grasp_transform, chain, checker)
    assert dp_res.feasible is True

    traj = refine_trajectory_continuous(seam, asset.grasp_transform, dp_res, chain, checker)
    assert traj.feasible is True

    q1 = traj.q_traj_rad[:, :6]
    q2 = traj.q_traj_rad[:, 6:]

    # Exact SE(3) closure at s=0 and s=1 in world frame for part and laser TCP.
    t_part_0 = chain.rob1.fk_flange(q1[0]) @ asset.grasp_transform
    t_part_1 = chain.rob1.fk_flange(q1[-1]) @ asset.grasp_transform
    t_tcp2_0 = chain.rob2.fk_tcp(q2[0], cfg.laser_head)
    t_tcp2_1 = chain.rob2.fk_tcp(q2[-1], cfg.laser_head)

    pos_err_part = float(np.linalg.norm(t_part_1[:3, 3] - t_part_0[:3, 3]))
    ori_err_part = math.degrees(float(np.linalg.norm(rot_to_so3_vec(t_part_0[:3, :3].T @ t_part_1[:3, :3]))))
    pos_err_tcp2 = float(np.linalg.norm(t_tcp2_1[:3, 3] - t_tcp2_0[:3, 3]))
    ori_err_tcp2 = math.degrees(float(np.linalg.norm(rot_to_so3_vec(t_tcp2_0[:3, :3].T @ t_tcp2_1[:3, :3]))))

    assert pos_err_part < 0.05, f"world part closure pos err={pos_err_part:.5f} mm"
    assert ori_err_part < 0.05, f"world part closure ori err={ori_err_part:.5f} deg"
    assert pos_err_tcp2 < 0.05, f"world tcp2 closure pos err={pos_err_tcp2:.5f} mm"
    assert ori_err_tcp2 < 0.05, f"world tcp2 closure ori err={ori_err_tcp2:.5f} deg"

    # Exact SE(3) closure in seam/part relative frame.
    t_rel_0 = inv_tf(t_part_0) @ t_tcp2_0
    t_rel_1 = inv_tf(t_part_1) @ t_tcp2_1
    pos_err_rel = float(np.linalg.norm(t_rel_1[:3, 3] - t_rel_0[:3, 3]))
    ori_err_rel = math.degrees(float(np.linalg.norm(rot_to_so3_vec(t_rel_0[:3, :3].T @ t_rel_1[:3, :3]))))
    assert pos_err_rel < 0.05
    assert ori_err_rel < 0.05

    # ROB_1 smoothly absorbs +-360 deg winding within [-400, +400] deg without snaps.
    dq1_end = np.rad2deg(q1[-1] - q1[0])
    assert abs(abs(float(dq1_end[5])) - 360.0) < 0.05 or abs(float(dq1_end[5])) < 0.05
    assert traj.winding_k1 == round(float(q1[-1, 5] - q1[0, 5]) / (2.0 * math.pi))
    assert float(np.min(np.rad2deg(q1[:, 5]))) >= -400.0 - 1e-4
    assert float(np.max(np.rad2deg(q1[:, 5]))) <= 400.0 + 1e-4
    assert float(np.max(np.abs(np.rad2deg(np.diff(q1, axis=0))))) < 30.0

    # ROB_2 returns to exact start angle with zero winding inside [-165, +165] deg.
    dq2_end = np.rad2deg(q2[-1] - q2[0])
    assert float(np.max(np.abs(dq2_end))) < 0.05, f"ROB_2 failed zero-winding closure: {dq2_end}"
    assert float(np.min(np.rad2deg(q2[:, 5]))) >= -165.0 - 1e-4
    assert float(np.max(np.rad2deg(q2[:, 5]))) <= 165.0 + 1e-4


def test_planner_handles_all_builtin_weldments_and_open_seam() -> None:
    # Check Case-3 (curved manifold) and Case-4 (both seams separated by 95 mm rib).
    for case_id, seam_idx in [
        ("case3_curved_manifold", 0),
        ("case4_ribbed_frame_multi", 0),
        ("case4_ribbed_frame_multi", 1),
    ]:
        cfg, chain, asset, seam, checker = _load_case(case_id, seam_idx)
        dp_res = solve_global_dp(seam, asset.grasp_transform, chain, checker)
        assert dp_res.feasible is True, f"Stage I failed on {case_id} seam {seam_idx}"
        traj = refine_trajectory_continuous(seam, asset.grasp_transform, dp_res, chain, checker)
        assert traj.feasible is True, f"Stage II failed on {case_id} seam {seam_idx}"
        assert traj.min_clearance_mm > 0.0
        assert traj.max_pos_err_mm < 0.05
        assert traj.max_ori_err_deg < 0.05
        assert traj.max_gravity_dev_deg <= cfg.process.max_gravity_dev_deg + 1e-6

    # Also verify an open (non-closed) 3D seam path extracted from half of Case-1 saddle.
    cfg, chain, asset, closed_seam, checker = _load_case("case1_ortho_saddle")
    n_half = 70
    open_seam = build_seam_curve(
        closed_seam.points_mm[:n_half],
        closed_seam.pool_normals[:n_half],
        closed_seam.dihedrals_rad[:n_half],
        closed=False,
        num_samples=80,
        seam_id="open_half",
    )
    dp_open = solve_global_dp(open_seam, asset.grasp_transform, chain, checker)
    assert dp_open.feasible is True
    assert dp_open.start_index == 0
    assert dp_open.winding_k1 == 0
    traj_open = refine_trajectory_continuous(open_seam, asset.grasp_transform, dp_open, chain, checker)
    assert traj_open.feasible is True
    assert traj_open.closed is False
    assert traj_open.min_clearance_mm > 0.0
    assert traj_open.max_pos_err_mm < 0.05
    assert traj_open.max_ori_err_deg < 0.05
    assert traj_open.max_gravity_dev_deg <= cfg.process.max_gravity_dev_deg + 1e-6
