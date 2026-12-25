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


@pytest.fixture(scope="module")
def _case1_dp_fixture():
    cfg, chain, asset, seam, checker = _load_case("case1_ortho_saddle")
    dp_res = solve_global_dp(seam, asset.grasp_transform, chain, checker, config=DPPlannerConfig())
    assert dp_res.feasible is True
    return cfg, chain, asset, seam, checker, dp_res


def test_continuous_opt_max_iter_default_and_continuous_unwrap_no_wrap(
    _case1_dp_fixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dualweld_opt.planner import continuous_opt
    from dualweld_opt.planner.global_dp import FastRobotIK

    assert ContinuousOptConfig().max_iter == 120

    _, chain, asset, seam, checker, dp_res = _case1_dp_fixture
    ik1 = FastRobotIK(chain.rob1, chain._flange1_tool)
    # Near ROB_1 J6 +400 deg limit: target +402 deg must stay unwrapped (+402 deg, ok=False), not wrap to +42 deg.
    q_ref = np.array([0.0, 0.0, 0.0, 0.0, math.radians(30.0), math.radians(399.0)], dtype=np.float64)
    q_target = q_ref.copy()
    q_target[5] = math.radians(402.0)
    t_over = chain.rob1.fk_flange(q_target)
    branch_over = chain.rob1.compute_confdata(q_target, 0).cfx
    q_unwrap, ok_unwrap, _ = ik1.solve_branch(
        t_over, branch_over, ref_q=q_ref, require_continuous_unwrap=True
    )
    assert q_unwrap is not None
    assert ok_unwrap is False
    assert math.degrees(float(q_unwrap[5])) == pytest.approx(402.0, abs=1e-3)

    # Confirm both main IK and collision FD probe loops in _run_lbfgs_pass pass require_continuous_unwrap=True,
    # and gracefully skip unreachable (None) FD probes without throwing or corrupting the solution.
    orig_solve = FastRobotIK.solve_branch
    orig_check_state = checker.check_state
    unwrap_flags: list[bool] = []
    fd_state = {"seen_check": False, "injected_none": False}

    def _spy_check_state(*args, **kwargs):
        fd_state["seen_check"] = True
        return orig_check_state(*args, **kwargs)

    def _spy_solve(self, target_tcp, branch_id, *, ref_q=None, require_continuous_unwrap=True):
        unwrap_flags.append(bool(require_continuous_unwrap))
        if fd_state["seen_check"] and not fd_state["injected_none"]:
            fd_state["injected_none"] = True
            return None, False, 0.0
        return orig_solve(
            self,
            target_tcp,
            branch_id,
            ref_q=ref_q,
            require_continuous_unwrap=require_continuous_unwrap,
        )

    monkeypatch.setattr(FastRobotIK, "solve_branch", _spy_solve)
    monkeypatch.setattr(checker, "check_state", _spy_check_state)
    # Huge clearance_safe_margin_mm forces the collision FD probe loop to execute on every sampled station.
    opt_cfg = ContinuousOptConfig(
        num_ctrl_pts=12,
        num_eval_pts=60,
        opt_eval_pts=16,
        collision_subsample=4,
        max_iter=2,
        clearance_safe_margin_mm=500.0,
    )
    traj = refine_trajectory_continuous(seam, asset.grasp_transform, dp_res, chain, checker, config=opt_cfg)
    assert len(unwrap_flags) > 40
    assert all(unwrap_flags), f"Found require_continuous_unwrap=False call inside L-BFGS-B: {unwrap_flags.count(False)}"
    assert fd_state["injected_none"] is True
    assert np.all(np.isfinite(traj.q_traj_rad))


def test_continuous_opt_enforces_min_sigma_without_collision_escalation(
    _case1_dp_fixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dualweld_opt.planner import continuous_opt

    _, chain, asset, seam, checker, dp_res = _case1_dp_fixture
    calls: list[float] = []
    orig_pass = continuous_opt._run_lbfgs_pass

    def _spy_pass(*args, **kwargs):
        calls.append(float(kwargs["w_collision"]))
        return orig_pass(*args, **kwargs)

    monkeypatch.setattr(continuous_opt, "_run_lbfgs_pass", _spy_pass)
    opt_cfg = ContinuousOptConfig(
        num_ctrl_pts=12,
        num_eval_pts=60,
        opt_eval_pts=16,
        max_iter=2,
        min_sigma=0.95,
    )
    traj = refine_trajectory_continuous(seam, asset.grasp_transform, dp_res, chain, checker, config=opt_cfg)
    assert traj.min_sigma < 0.95
    assert traj.min_clearance_mm >= opt_cfg.min_clearance_mm
    assert traj.feasible is False
    # Non-clearance infeasibility must NOT trigger 25x collision escalation.
    assert len(calls) == 1


def test_hotspot_scan_checks_all_stations_and_mid_segment_dip(_case1_dp_fixture) -> None:
    from dualweld_opt.models import CollisionReport
    from dualweld_opt.planner.continuous_opt import _evaluate_dense_trajectory, _fit_initial_ctrl_pts
    from dualweld_opt.planner.global_dp import ContinuousSeam, FastRobotIK

    _, chain, asset, seam, checker, dp_res = _case1_dp_fixture
    c_seam = ContinuousSeam(seam, start_index=dp_res.start_index)
    ik1 = FastRobotIK(chain.rob1, chain._flange1_tool)
    ik2 = FastRobotIK(chain.rob2, chain.cfg.laser_head)
    opt_cfg = ContinuousOptConfig(num_ctrl_pts=16, num_eval_pts=60, clearance_safe_margin_mm=22.0)

    r_dp_per = dp_res.r_traj.copy()
    lin_w = np.zeros(2, dtype=np.float64)
    if seam.closed:
        lin_w[0] = round(float(dp_res.r_traj[-1, 3] - dp_res.r_traj[0, 3]) / (2.0 * math.pi)) * 2.0 * math.pi
        lin_w[1] = round(float(dp_res.r_traj[-1, 4] - dp_res.r_traj[0, 4]) / (2.0 * math.pi)) * 2.0 * math.pi
        r_dp_per[:, 3] -= lin_w[0] * dp_res.s_grid
        r_dp_per[:, 4] -= lin_w[1] * dp_res.s_grid
    c0 = _fit_initial_ctrl_pts(dp_res.s_grid, r_dp_per, opt_cfg.num_ctrl_pts, closed=seam.closed)
    s_eval = np.linspace(0.0, 1.0, opt_cfg.num_eval_pts, endpoint=True)

    def _fake_report(clear_mm: float) -> CollisionReport:
        return CollisionReport(
            is_collision=clear_mm <= 0.0,
            min_clearance_mm=clear_mm,
            pair_name="fake",
            closest_pts_world=(np.zeros(3), np.zeros(3)),
            per_class_clearance_mm={
                "arm_arm": clear_mm,
                "torch_part": clear_mm,
                "arm2_part": clear_mm,
                "env": clear_mm,
            },
        )

    # Case A: narrow dip at a single station skipped by stride m // 48 (for m=60, stride=1; use m=180, k=5).
    opt_cfg_a = ContinuousOptConfig(num_ctrl_pts=16, num_eval_pts=180, clearance_safe_margin_mm=22.0)
    s_eval_a = np.linspace(0.0, 1.0, opt_cfg_a.num_eval_pts, endpoint=True)
    target_k = 5  # 5 % (180 // 48) == 5 % 3 != 0

    class _StationDipChecker:
        def __init__(self) -> None:
            self.call_idx = 0

        def verify_trajectory_clearance(self, q_traj, active_weld_pts_part=None, **kwargs):
            return _fake_report(5.0)

        def check_state(self, q1, q2, *, active_weld_pt_part=None):
            idx = self.call_idx
            self.call_idx += 1
            return _fake_report(5.0 if idx == target_k else 50.0)

    _, hs_a = _evaluate_dense_trajectory(
        c_seam, asset.grasp_transform, chain, _StationDipChecker(), ik1, ik2, dp_res, c0, lin_w, opt_cfg_a
    )
    assert any(math.isclose(float(s), float(s_eval_a[target_k]), abs_tol=1e-9) for s in hs_a)

    # Case B: all discrete stations clear (50 mm), but segment midpoint k=7 dips to 5 mm.
    seg_k = 7

    class _MidpointDipChecker:
        def __init__(self) -> None:
            self.call_idx = 0

        def verify_trajectory_clearance(self, q_traj, active_weld_pts_part=None, **kwargs):
            return _fake_report(5.0)

        def check_state(self, q1, q2, *, active_weld_pt_part=None):
            idx = self.call_idx
            self.call_idx += 1
            # First m calls are dense stations; next m-1 calls are midpoints.
            if idx == opt_cfg.num_eval_pts + seg_k:
                return _fake_report(5.0)
            return _fake_report(50.0)

    _, hs_b = _evaluate_dense_trajectory(
        c_seam, asset.grasp_transform, chain, _MidpointDipChecker(), ik1, ik2, dp_res, c0, lin_w, opt_cfg
    )
    mid_s_b = 0.5 * (float(s_eval[seg_k]) + float(s_eval[seg_k + 1]))
    assert any(math.isclose(float(s), mid_s_b, abs_tol=1e-9) for s in hs_b)

    # Case C: off-midpoint dip where all stations and midpoints report 50 mm; fallback isolates exact segment.
    seg_c = 11

    class _SubMidpointDipChecker:
        def __init__(self) -> None:
            self.sweep_idx = 0

        def verify_trajectory_clearance(self, q_traj, active_weld_pts_part=None, **kwargs):
            idx = self.sweep_idx
            self.sweep_idx += 1
            # Call 0 is the full trajectory; call 1+k is segment k.
            if idx == 0 or idx == 1 + seg_c:
                return _fake_report(5.0)
            return _fake_report(50.0)

        def check_state(self, q1, q2, *, active_weld_pt_part=None):
            return _fake_report(50.0)

    _, hs_c = _evaluate_dense_trajectory(
        c_seam, asset.grasp_transform, chain, _SubMidpointDipChecker(), ik1, ik2, dp_res, c0, lin_w, opt_cfg
    )
    mid_s_c = 0.5 * (float(s_eval[seg_c]) + float(s_eval[seg_c + 1]))
    assert any(math.isclose(float(s), mid_s_c, abs_tol=1e-9) for s in hs_c)
