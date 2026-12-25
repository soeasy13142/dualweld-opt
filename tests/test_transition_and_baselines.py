"""Unit and integration tests for Task 6: 12-DOF Bi-RRT-Connect & B0-B3 ablation baselines."""

from __future__ import annotations

import math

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
from dualweld_opt.kinematics.robot6dof import inv_tf
from dualweld_opt.planner import (
    ContinuousOptConfig,
    DPPlannerConfig,
    plan_12dof_transition,
    plan_weldment_full_cycle,
    refine_trajectory_continuous,
    solve_global_dp,
)
from dualweld_opt.planner.baselines import _evaluate_weld_telemetry
from dualweld_opt.planner.global_dp import ContinuousSeam

ALL_METHODS = (
    "b0_single_arm",
    "b1_decoupled_gravity",
    "b2_local_clik",
    "b3_stage1_dp",
    "ours",
)
VALID_SEGMENT_TYPES = frozenset({"weld", "approach", "retract", "transition", "unwind"})


def _load_case(case_id: str, *, num_samples: int = 120):
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment(case_id)
    seams = []
    for spec in asset.seam_specs:
        loops = extract_seam_from_dual_mesh(
            asset.part_meshes[spec["part_a"]],
            asset.part_meshes[spec["part_b"]],
            closed_hint=spec["closed"],
        )
        pts, nrms, dihs = loops[0]
        seams.append(
            build_seam_curve(
                pts,
                nrms,
                dihs,
                closed=spec["closed"],
                num_samples=num_samples,
                seam_id=spec["seam_id"],
            )
        )
    checker = DualArmCollisionChecker(cfg, chain, asset)
    return cfg, chain, asset, seams, checker


def _assert_limits_strict(q_traj: np.ndarray, chain: DualArmClosedChain) -> None:
    lo = np.deg2rad(
        np.concatenate([chain.cfg.rob1.joint_lower_deg, chain.cfg.rob2.joint_lower_deg])
    )
    hi = np.deg2rad(
        np.concatenate([chain.cfg.rob1.joint_upper_deg, chain.cfg.rob2.joint_upper_deg])
    )
    assert q_traj.ndim == 2 and q_traj.shape[1] == 12
    assert np.all(np.isfinite(q_traj))
    assert np.all(q_traj >= lo[None, :] - 1e-6)
    assert np.all(q_traj <= hi[None, :] + 1e-6)
    # ROB_2 J6 strictly within fiber umbilical anti-windup soft limit [-165, +165] deg.
    assert np.all(np.rad2deg(q_traj[:, 11]) >= -165.0 - 1e-4)
    assert np.all(np.rad2deg(q_traj[:, 11]) <= 165.0 + 1e-4)


def _composite_quality_score(weld_traj, cfg) -> float:
    """Normalized composite penalty (lower is better) across process-compliant welding axes.

    - Gravity deviation: light scaling inside the PA flat-weld window [0, max_gravity_dev_deg],
      steep excess penalty above the process limit.
    - Clearance: zero penalty once >= 30 mm (3x safety margin), heavy penalty on collision.
    - Singularity: inverse-margin penalties on min_sigma and min_|q5|.
    - Smoothness: linear normalized RMS jerk (rad/s^3 / 100).
    """
    g_lim = max(cfg.process.max_gravity_dev_deg, 1e-6)
    if weld_traj.max_gravity_dev_deg <= g_lim:
        grav_term = 0.2 * (weld_traj.max_gravity_dev_deg / g_lim)
    else:
        grav_term = 0.2 + 2.0 * ((weld_traj.max_gravity_dev_deg - g_lim) / g_lim)

    if weld_traj.min_clearance_mm <= 0.0:
        clear_term = 5.0 + abs(weld_traj.min_clearance_mm) / 20.0
    else:
        clear_term = max(0.0, 30.0 - weld_traj.min_clearance_mm) / 30.0

    sig_term = 0.20 / max(weld_traj.min_sigma, 0.02)
    q5_term = 15.0 / max(weld_traj.min_abs_q5_deg, 2.0)
    jerk_term = max(0.0, weld_traj.rms_jerk_rad_s3) / 100.0
    infeas_term = 0.0 if weld_traj.feasible else 2.0
    return grav_term + clear_term + sig_term + q5_term + jerk_term + infeas_term


@pytest.fixture(scope="module")
def case2_bundle():
    return _load_case("case2_oblique_saddle45")


@pytest.fixture(scope="module")
def case2_ours_segs(case2_bundle):
    _, chain2, asset2, seams2, checker2 = case2_bundle
    return plan_weldment_full_cycle(asset2, seams2, chain2, checker2, method="ours", seed=42)


@pytest.fixture(scope="module")
def case2_b2_segs(case2_bundle):
    _, chain2, asset2, seams2, checker2 = case2_bundle
    return plan_weldment_full_cycle(
        asset2,
        seams2,
        chain2,
        checker2,
        method="b2_local_clik",
        seed=42,
    )


@pytest.fixture(scope="module")
def case4_bundle():
    return _load_case("case4_ribbed_frame_multi")


def test_12dof_bi_rrt_connect_finds_collision_free_transition_around_rib(
    case4_bundle,
    case2_bundle,
    case2_ours_segs,
) -> None:
    _, chain4, asset4, seams4, checker4 = case4_bundle
    dp0 = solve_global_dp(seams4[0], asset4.grasp_transform, chain4, checker4, config=DPPlannerConfig())
    tr0 = refine_trajectory_continuous(seams4[0], asset4.grasp_transform, dp0, chain4, checker4)
    dp1 = solve_global_dp(seams4[1], asset4.grasp_transform, chain4, checker4, config=DPPlannerConfig())
    tr1 = refine_trajectory_continuous(seams4[1], asset4.grasp_transform, dp1, chain4, checker4)
    assert tr0.feasible is True and tr1.feasible is True

    # Part A: Cross-rib multi-seam transition where straight-line interpolation collides with weldment/rib.
    q_start = tr0.q_traj_rad[-1].copy()
    q_goal = tr1.q_traj_rad[0].copy()
    direct_rep = checker4.verify_trajectory_clearance(
        np.vstack([q_start, q_goal]),
        max_joint_step_deg=1.5,
    )
    assert direct_rep.is_collision is True, "Expected straight-line seam0->seam1 path to collide with Case-4 rib"

    trans_a = plan_12dof_transition(q_start, q_goal, chain4, checker4, seed=42, max_iters=1500)
    trans_b = plan_12dof_transition(q_start, q_goal, chain4, checker4, seed=42, max_iters=1500)
    _assert_limits_strict(trans_a, chain4)
    np.testing.assert_allclose(trans_a[0], q_start, atol=1e-6)
    np.testing.assert_allclose(trans_a[-1], q_goal, atol=1e-6)
    # Fixed seed determinism.
    np.testing.assert_allclose(trans_a, trans_b, atol=1e-9)

    sweep_trans = checker4.verify_trajectory_clearance(trans_a, max_joint_step_deg=1.5)
    assert sweep_trans.is_collision is False, f"Transition collided: {sweep_trans.pair_name} ({sweep_trans.min_clearance_mm:.2f} mm)"
    assert sweep_trans.min_clearance_mm > 0.0

    # Part B: 360-deg post-weld safe unwind returning ROB_1 J6 back to initial range (Case-2).
    _, chain2, _, _, checker2 = case2_bundle
    cycle_ours = case2_ours_segs
    weld_segs = [seg for seg in cycle_ours if seg.segment_type == "weld"]
    unwind_segs = [seg for seg in cycle_ours if seg.segment_type == "unwind"]
    assert len(weld_segs) == 1
    assert weld_segs[0].winding_k1 != 0, "Expected non-zero 360 deg winding on Case-2 closed saddle"
    assert len(unwind_segs) == 1, "Expected post-weld unwind segment when winding_k1 != 0"

    q_weld_start = weld_segs[0].q_traj_rad[0]
    q_weld_end = weld_segs[0].q_traj_rad[-1]
    assert abs(math.degrees(float(q_weld_end[5] - q_weld_start[5]))) > 350.0

    unwind_traj = unwind_segs[0].q_traj_rad
    _assert_limits_strict(unwind_traj, chain2)
    assert abs(math.degrees(float(unwind_traj[-1, 5] - q_weld_start[5]))) < 1e-2
    assert abs(math.degrees(float(unwind_traj[-1, 3] - q_weld_start[3]))) < 1e-2
    sweep_unwind = checker2.verify_trajectory_clearance(unwind_traj, max_joint_step_deg=1.5)
    assert sweep_unwind.is_collision is False, f"Unwind collided: {sweep_unwind.pair_name} ({sweep_unwind.min_clearance_mm:.2f} mm)"


def test_all_5_methods_run_and_show_expected_ablation_hierarchy_on_oblique45(
    case2_bundle,
    case2_b2_segs,
) -> None:
    cfg, chain, asset, seams, checker = case2_bundle

    with pytest.raises(ValueError, match="Unknown method"):
        plan_weldment_full_cycle(asset, seams, chain, checker, method="invalid_method")

    results = {}
    weld_by_method = {}
    for method in ALL_METHODS:
        if method == "b2_local_clik":
            segs = case2_b2_segs
        else:
            segs = plan_weldment_full_cycle(
                asset,
                seams,
                chain,
                checker,
                method=method,
                seed=42,
                dp_config=DPPlannerConfig(),
                opt_config=ContinuousOptConfig(),
            )
        assert isinstance(segs, list) and len(segs) >= 1
        assert all(seg.segment_type in VALID_SEGMENT_TYPES for seg in segs)
        welds = [seg for seg in segs if seg.segment_type == "weld"]
        assert len(welds) == 1
        results[method] = segs
        weld_by_method[method] = welds[0]

    # B0 stationary holding physically violates PA flat welding (>60 deg gravity deviation).
    b0_weld = weld_by_method["b0_single_arm"]
    assert b0_weld.max_gravity_dev_deg > 60.0, f"Expected B0 gravity dev > 60 deg, got {b0_weld.max_gravity_dev_deg:.2f}"
    assert b0_weld.feasible is False

    # Ours achieves 100% segment pass rate, zero collision, zero singularity, and full cycle labels.
    ours_segs = results["ours"]
    ours_types = {seg.segment_type for seg in ours_segs}
    assert {"approach", "weld", "retract", "unwind"}.issubset(ours_types)
    assert all(seg.feasible is True for seg in ours_segs), (
        f"Ours infeasible segments: {[(s.segment_type, s.feasible, s.min_clearance_mm) for s in ours_segs]}"
    )

    ours_weld = weld_by_method["ours"]
    assert ours_weld.max_gravity_dev_deg <= cfg.process.max_gravity_dev_deg + 1e-4
    assert ours_weld.max_pos_err_mm < 0.05
    assert ours_weld.max_ori_err_deg < 0.05
    assert ours_weld.min_abs_q5_deg >= cfg.process.min_q5_deg - 1e-3
    assert ours_weld.min_sigma > 0.03
    sweep_ours = checker.verify_trajectory_clearance(
        ours_weld.q_traj_rad,
        active_weld_pts_part=ours_weld.seam_points_part_mm,
        max_joint_step_deg=1.5,
        max_seam_step_mm=3.0,
    )
    assert sweep_ours.is_collision is False
    assert sweep_ours.min_clearance_mm > 0.0

    # Stage II strictly improves smoothness and singularity margins vs Stage I DP (B3) and decoupled B1/B2.
    b1_weld = weld_by_method["b1_decoupled_gravity"]
    b2_weld = weld_by_method["b2_local_clik"]
    b3_weld = weld_by_method["b3_stage1_dp"]
    assert ours_weld.rms_jerk_rad_s3 < b3_weld.rms_jerk_rad_s3
    assert ours_weld.rms_jerk_rad_s3 < b1_weld.rms_jerk_rad_s3
    assert ours_weld.rms_jerk_rad_s3 < b2_weld.rms_jerk_rad_s3
    assert ours_weld.min_sigma > b3_weld.min_sigma
    assert ours_weld.min_sigma > b1_weld.min_sigma
    assert ours_weld.min_sigma > b2_weld.min_sigma
    assert ours_weld.max_gravity_dev_deg < b0_weld.max_gravity_dev_deg
    assert ours_weld.max_gravity_dev_deg < b2_weld.max_gravity_dev_deg

    # Composite metric hierarchy: Ours strictly better than B0, B1, B2, B3.
    ours_score = _composite_quality_score(ours_weld, cfg)
    for baseline in ("b0_single_arm", "b1_decoupled_gravity", "b2_local_clik", "b3_stage1_dp"):
        base_score = _composite_quality_score(weld_by_method[baseline], cfg)
        assert ours_score < base_score, (
            f"Expected ours score ({ours_score:.4f}) < {baseline} score ({base_score:.4f})"
        )


def test_transition_fast_path_and_joint_limit_validation(case2_bundle, case2_ours_segs) -> None:
    _, chain, _, _, checker = case2_bundle
    app_seg = [s for s in case2_ours_segs if s.segment_type == "approach"][0]
    q_s = app_seg.q_traj_rad[0].copy()
    q_g = app_seg.q_traj_rad[-1].copy()

    # Fast straight-line path when clear, with dense <= 1.5 deg joint step resampling.
    path = plan_12dof_transition(q_s, q_g, chain, checker, seed=42)
    _assert_limits_strict(path, chain)
    np.testing.assert_allclose(path[0], q_s, atol=1e-6)
    np.testing.assert_allclose(path[-1], q_g, atol=1e-6)
    assert float(np.max(np.abs(np.rad2deg(np.diff(path, axis=0))))) <= 1.5 + 1e-4

    # Enforce ROB_2 J6 umbilical soft limit (+-165 deg).
    q_bad = q_g.copy()
    q_bad[11] = math.radians(170.0)
    with pytest.raises(ValueError, match="violates joint limits"):
        plan_12dof_transition(q_s, q_bad, chain, checker, seed=42)


def test_b2_active_set_clamping_compensates_saturated_joint(case2_bundle, case2_b2_segs) -> None:
    cfg, chain, _, _, _ = case2_bundle
    b2_weld = [seg for seg in case2_b2_segs if seg.segment_type == "weld"][0]
    hi = np.deg2rad(
        np.concatenate([chain.cfg.rob1.joint_upper_deg, chain.cfg.rob2.joint_upper_deg])
    )
    _assert_limits_strict(b2_weld.q_traj_rad, chain)
    # Confirm ROB_1 J1 actually hits its upper soft bound on Case-2.
    assert bool(np.any(b2_weld.q_traj_rad[:, 0] >= hi[0] - 1e-4))
    # Active-set clamping keeps closed-chain tracking residual well below the
    # naive post-hoc clip error (2.7522 mm / 0.1215 deg) while still honestly
    # reporting B2's gravity violation and infeasibility.
    assert b2_weld.max_pos_err_mm < 0.05
    assert b2_weld.max_ori_err_deg < 0.05
    assert b2_weld.max_gravity_dev_deg > cfg.process.max_gravity_dev_deg
    assert b2_weld.feasible is False


def test_winding_k1_requires_closed_and_closure_ok(
    case2_bundle,
    case2_ours_segs,
    case2_b2_segs,
) -> None:
    _, chain, asset, seams, checker = case2_bundle

    # Properly closed 360-deg trajectory reports |winding_k1| == 1.
    ours_weld = [seg for seg in case2_ours_segs if seg.segment_type == "weld"][0]
    assert ours_weld.closed is True
    assert abs(ours_weld.winding_k1) == 1

    # Non-closed/drifted B2 trajectory reports winding_k1 == 0 even with >200 deg J6 drift,
    # while plan_weldment_full_cycle still emits the post-weld unwind reset segment.
    b2_weld = [seg for seg in case2_b2_segs if seg.segment_type == "weld"][0]
    b2_unwinds = [seg for seg in case2_b2_segs if seg.segment_type == "unwind"]
    assert abs(math.degrees(float(b2_weld.q_traj_rad[-1, 5] - b2_weld.q_traj_rad[0, 5]))) > 200.0
    assert b2_weld.winding_k1 == 0
    assert len(b2_unwinds) == 1

    # Open seam (closed=False) carrying a full 360-deg ROB_1 J6 turn also reports winding_k1 == 0.
    open_seam = seams[0].model_copy(update={"closed": False})
    s_grid = ours_weld.s_grid
    samples = ContinuousSeam(open_seam, start_index=0).sample_grid(s_grid)
    des_list = [
        inv_tf(ours_weld.world_part_poses[k]) @ ours_weld.world_tcp2_poses[k]
        for k in range(len(s_grid))
    ]
    open_eval = _evaluate_weld_telemetry(
        ours_weld.q_traj_rad,
        s_grid,
        samples,
        des_list,
        open_seam,
        np.asarray(asset.grasp_transform, dtype=np.float64),
        chain,
        checker,
    )
    assert open_eval.closed is False
    assert open_eval.winding_k1 == 0


def test_b2_branch_consistency_detects_q5_and_branch_flips() -> None:
    from dualweld_opt.planner.baselines import (
        _check_branch_consistency,
        _infer_arm_branch_and_q5_sign,
    )

    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    q1 = np.deg2rad([0.0, 20.0, -15.0, 0.0, 45.0, 0.0])
    q2 = np.deg2rad([0.0, 15.0, -10.0, 0.0, 45.0, 0.0])
    b1, _ = _infer_arm_branch_and_q5_sign(chain.rob1, q1)
    b2, _ = _infer_arm_branch_and_q5_sign(chain.rob2, q2)

    q_const = np.vstack([np.concatenate([q1, q2]), np.concatenate([q1 + 0.02, q2 - 0.02])])
    assert _check_branch_consistency(q_const, chain, branch1_id=b1, branch2_id=b2) is True
    assert _check_branch_consistency(q_const, chain, branch1_id=b1 ^ 1, branch2_id=b2) is False

    # Flipping ROB_2 q5 sign must be detected as branch inconsistent.
    q2_flip = q2.copy()
    q2_flip[4] = -q2_flip[4]
    q_wrist_flip = np.vstack([np.concatenate([q1, q2]), np.concatenate([q1, q2_flip])])
    assert _check_branch_consistency(q_wrist_flip, chain, branch1_id=b1, branch2_id=b2) is False

    # Flipping ROB_1 elbow branch (without changing q5 sign) must also be detected.
    q1_elbow_flip = q1.copy()
    q1_elbow_flip[2] = math.radians(-120.0)
    b1_elbow, _ = _infer_arm_branch_and_q5_sign(chain.rob1, q1_elbow_flip)
    assert b1_elbow != b1
    q_elbow_traj = np.vstack([np.concatenate([q1, q2]), np.concatenate([q1_elbow_flip, q2])])
    assert _check_branch_consistency(q_elbow_traj, chain, branch1_id=b1, branch2_id=b2) is False
