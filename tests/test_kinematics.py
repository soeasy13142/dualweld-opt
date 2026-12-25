"""Unit tests for Task 3: 6-DOF analytical 8-branch IK, ABB confdata, and 12-DOF closed chain."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dualweld_opt.config import load_cell_config
from dualweld_opt.kinematics import (
    ABBConfData,
    DualArmClosedChain,
    IKSolution,
    RobotKinematics,
)
from dualweld_opt.models import BasePose, SeamSample, ToolSpec


def _identity_tool(name: str = "tFlange") -> ToolSpec:
    return ToolSpec(
        name=name,
        tcp_pos_mm=(0.0, 0.0, 0.0),
        tcp_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        mass_kg=1.0,
        cog_mm=(0.0, 0.0, 0.0),
        standoff_mm=0.0,
    )


def _rot_err_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    trace_val = float(np.clip(0.5 * (np.trace(r_a.T @ r_b) - 1.0), -1.0, 1.0))
    return math.degrees(math.acos(trace_val))


def _wrap_pi_arr(q: np.ndarray) -> np.ndarray:
    return (q + math.pi) % (2.0 * math.pi) - math.pi


def _se3_log_world(t_ref: np.ndarray, t_pert: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (dp_m, dtheta_rad) in world frame from t_ref to t_pert."""
    dp_m = (t_pert[:3, 3] - t_ref[:3, 3]) * 1e-3
    r_err = t_pert[:3, :3] @ t_ref[:3, :3].T
    cos_a = float(np.clip(0.5 * (np.trace(r_err) - 1.0), -1.0, 1.0))
    angle = math.acos(cos_a)
    vee = np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-9:
        dtheta = 0.5 * vee
    else:
        dtheta = (angle / (2.0 * math.sin(angle))) * vee
    return dp_m, dtheta


def _make_sample(
    pos_mm: np.ndarray,
    tangent: np.ndarray,
    pool_normal: np.ndarray,
) -> SeamSample:
    t = np.asarray(tangent, dtype=np.float64)
    t = t / np.linalg.norm(t)
    n = np.asarray(pool_normal, dtype=np.float64)
    n = n - float(np.dot(n, t)) * t
    n = n / np.linalg.norm(n)
    b = np.cross(n, t)
    b = b / np.linalg.norm(b)
    return SeamSample(
        s_mm=0.0,
        s_norm=0.0,
        pos_mm=np.asarray(pos_mm, dtype=np.float64),
        tangent=t,
        binormal=b,
        pool_normal=n,
        dihedral_rad=math.pi / 2.0,
        curvature_inv_mm=0.01,
    )


def test_zero_pose_fk_matches_abb_convention() -> None:
    cfg = load_cell_config()
    rob1 = RobotKinematics(cfg.rob1)
    rob2 = RobotKinematics(cfg.rob2)
    q0 = np.zeros(6, dtype=np.float64)

    tf1 = rob1.fk_flange(q0)
    np.testing.assert_allclose(tf1[:3, 3], [1030.0, 0.0, 1260.0], atol=1e-9)
    np.testing.assert_allclose(tf1[:3, 2], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(tf1[:3, 1], [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(tf1[:3, 0], [0.0, 0.0, -1.0], atol=1e-9)
    frames1 = rob1.fk_link_frames(q0)
    assert len(frames1) == 7
    np.testing.assert_allclose(frames1[-1], tf1, atol=1e-9)

    tf2 = rob2.fk_flange(q0)
    np.testing.assert_allclose(tf2[:3, 3], [815.0, 0.0, 1186.5], atol=1e-9)
    np.testing.assert_allclose(tf2[:3, 2], [1.0, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(tf2[:3, 1], [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(tf2[:3, 0], [0.0, 0.0, -1.0], atol=1e-9)
    frames2 = rob2.fk_link_frames(q0)
    assert len(frames2) == 7
    np.testing.assert_allclose(frames2[-1], tf2, atol=1e-9)

    # Verify calibration sign override and zero offset roundtrip cleanly.
    cal_spec = cfg.rob1.model_copy(
        update={
            "joint_sign_override": (1, -1, 1, -1, 1, -1),
            "joint_offset_deg": (2.5, -1.5, 3.0, -4.0, 1.25, -2.0),
        }
    )
    cal_kin = RobotKinematics(cal_spec, base=BasePose(pos_mm=(120.0, -450.0, 30.0), rz_deg=37.0))
    q_cal = np.deg2rad([15.0, -20.0, 10.0, 35.0, -40.0, 50.0])
    target_tcp = cal_kin.fk_tcp(q_cal, cfg.gripper)
    sols = cal_kin.solve_ik_8branch(target_tcp, cfg.gripper, ref_q=q_cal)
    assert sols
    assert min(np.linalg.norm(s.q_rad - q_cal) for s in sols) < 1e-7
    for s in sols:
        t_chk = cal_kin.fk_tcp(s.q_rad, cfg.gripper)
        assert float(np.linalg.norm(t_chk[:3, 3] - target_tcp[:3, 3])) < 1e-4
        assert _rot_err_deg(t_chk[:3, :3], target_tcp[:3, :3]) < 1e-4


def test_pieper_8branch_fk_ik_roundtrip_both_robots() -> None:
    cfg = load_cell_config()
    rng = np.random.default_rng(2026)

    cases = [
        ("rob1", RobotKinematics(cfg.rob1, cfg.base1), cfg.rob1, cfg.gripper),
        ("rob2", RobotKinematics(cfg.rob2, cfg.base2), cfg.rob2, cfg.laser_head),
    ]

    for label, kin, spec, tool in cases:
        lo = np.deg2rad(spec.joint_lower_deg)
        hi = np.deg2rad(spec.joint_upper_deg)
        # Keep sampled joints inside physical range and away from exact q5 == 0 singularity.
        lo_sample = np.maximum(lo + np.deg2rad(5.0), np.deg2rad(-170.0))
        hi_sample = np.minimum(hi - np.deg2rad(5.0), np.deg2rad(170.0))
        # Preserve rob2's extended negative J3 range in sampling as well.
        lo_sample[2] = lo[2] + np.deg2rad(5.0)
        hi_sample[2] = hi[2] - np.deg2rad(5.0)

        for idx in range(50):
            q_true = rng.uniform(lo_sample, hi_sample)
            if abs(math.degrees(q_true[4])) < 5.0:
                q_true[4] = math.radians(25.0 if idx % 2 == 0 else -25.0)

            target_tcp = kin.fk_tcp(q_true, tool)
            sols = kin.solve_ik_8branch(target_tcp, tool)
            assert len(sols) >= 1, f"{label} sample {idx}: expected at least 1 IK solution"

            matched = False
            for sol in sols:
                assert isinstance(sol, IKSolution)
                assert isinstance(sol.conf, ABBConfData)
                assert 0 <= sol.branch_id <= 7
                assert 0 <= sol.conf.cfx <= 7
                assert np.all(np.isfinite(sol.q_rad))

                t_check = kin.fk_tcp(sol.q_rad, tool)
                pos_err = float(np.linalg.norm(t_check[:3, 3] - target_tcp[:3, 3]))
                ori_err = _rot_err_deg(t_check[:3, :3], target_tcp[:3, :3])
                assert pos_err < 1e-4, f"{label} sample {idx} branch {sol.branch_id}: pos_err={pos_err}"
                assert ori_err < 1e-4, f"{label} sample {idx} branch {sol.branch_id}: ori_err={ori_err}"

                q_deg = np.rad2deg(sol.q_rad)
                assert sol.conf.cf1 == math.floor((q_deg[0] + 1e-10) / 90.0)
                assert sol.conf.cf4 == math.floor((q_deg[3] + 1e-10) / 90.0)
                assert sol.conf.cf6 == math.floor((q_deg[5] + 1e-10) / 90.0)

                if np.max(np.abs(_wrap_pi_arr(sol.q_rad - q_true))) < 1e-5:
                    matched = True
                    assert sol.in_limits

            assert matched, f"{label} sample {idx}: original q_true not matched by any IK branch"

    # Verify rob2 J3 = -200 deg (below -180 deg principal wrap) stays in limits.
    rob2_kin = RobotKinematics(cfg.rob2, cfg.base2)
    q_j3_neg = np.deg2rad([20.0, 15.0, -200.0, -30.0, 45.0, 25.0])
    sols_j3 = rob2_kin.solve_ik_8branch(rob2_kin.fk_tcp(q_j3_neg, cfg.laser_head), cfg.laser_head)
    assert any(s.in_limits and np.max(np.abs(s.q_rad - q_j3_neg)) < 1e-6 for s in sols_j3)

    # Unreachable target returns an empty list.
    far_target = np.eye(4, dtype=np.float64)
    far_target[:3, 3] = [10000.0, 0.0, 1000.0]
    assert rob2_kin.solve_ik_8branch(far_target, cfg.laser_head) == []


def test_jacobian_and_relative_jacobian_against_finite_diff() -> None:
    cfg = load_cell_config()
    rob1 = RobotKinematics(cfg.rob1, cfg.base1)
    rob2 = RobotKinematics(cfg.rob2, cfg.base2)
    chain = DualArmClosedChain(cfg)

    q1 = np.deg2rad([18.0, 22.0, -35.0, 40.0, -52.0, 27.0])
    q2 = np.deg2rad([-24.0, 16.0, -18.0, -33.0, 48.0, -41.0])
    eps = 1e-7

    # Single-arm 6x6 Jacobians (including non-unit char_length_m).
    for kin, q, tool, cl in [
        (rob1, q1, cfg.gripper, 1.0),
        (rob2, q2, cfg.laser_head, 0.75),
    ]:
        j_ana = kin.jacobian_geometric(q, tool, char_length_m=cl)
        assert j_ana.shape == (6, 6)
        j_fd = np.zeros((6, 6), dtype=np.float64)
        for i in range(6):
            dq = np.zeros(6, dtype=np.float64)
            dq[i] = eps
            t_p = kin.fk_tcp(q + dq, tool)
            t_m = kin.fk_tcp(q - dq, tool)
            dp_m, dth = _se3_log_world(t_m, t_p)
            j_fd[:3, i] = dp_m / (2.0 * eps)
            j_fd[3:, i] = (dth / (2.0 * eps)) * cl
        rel_err = float(np.linalg.norm(j_ana - j_fd) / max(np.linalg.norm(j_fd), 1e-12))
        assert rel_err < 1e-5, f"Single-arm Jacobian rel_err={rel_err}"

        min_sigma, w, abs_q5_deg = kin.manipulability_metrics(q, tool)
        sv = np.linalg.svd(kin.jacobian_geometric(q, tool, char_length_m=1.0), compute_uv=False)
        assert abs(min_sigma - float(sv[-1])) < 1e-10
        assert abs(w - float(np.prod(sv))) < 1e-10
        assert abs(abs_q5_deg - abs(math.degrees(q[4]))) < 1e-9

    # 12-DOF closed-chain relative Jacobian J_rel in R^{6x12}.
    j_rel = chain.relative_jacobian(q1, q2)
    assert j_rel.shape == (6, 12)
    j_rel_fd = np.zeros((6, 12), dtype=np.float64)

    t1_0 = rob1.fk_flange(q1)
    r1_0 = t1_0[:3, :3]

    def _rel_tf(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
        ta = rob1.fk_flange(qa)
        tb = rob2.fk_tcp(qb, cfg.laser_head)
        return np.linalg.inv(ta) @ tb

    for i in range(12):
        dq1 = np.zeros(6, dtype=np.float64)
        dq2 = np.zeros(6, dtype=np.float64)
        if i < 6:
            dq1[i] = eps
        else:
            dq2[i - 6] = eps
        t_rel_p = _rel_tf(q1 + dq1, q2 + dq2)
        t_rel_m = _rel_tf(q1 - dq1, q2 - dq2)
        dp_part_m = (t_rel_p[:3, 3] - t_rel_m[:3, 3]) * 1e-3 / (2.0 * eps)
        # Rotate frame-1 relative linear velocity into world frame.
        j_rel_fd[:3, i] = r1_0 @ dp_part_m
        # Rotate frame-1 relative angular velocity into world frame.
        _, dth_part = _se3_log_world(t_rel_m, t_rel_p)
        j_rel_fd[3:, i] = r1_0 @ (dth_part / (2.0 * eps))

    rel_err_12 = float(np.linalg.norm(j_rel - j_rel_fd) / max(np.linalg.norm(j_rel_fd), 1e-12))
    assert rel_err_12 < 1e-5, f"Relative Jacobian rel_err={rel_err_12}"


def test_closed_chain_manifold_zero_residual_and_exact_gravity() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    flange_tool = _identity_tool("tFlange1")

    # Arbitrary tilted 3D seam frame on a workpiece held by ROB_1.
    sample = _make_sample(
        pos_mm=np.array([35.0, -28.0, 265.0]),
        tangent=np.array([0.4, 0.85, -0.32]),
        pool_normal=np.array([-0.5, 0.35, 0.79]),
    )
    grasp_tf = np.eye(4, dtype=np.float64)
    grasp_tf[2, 3] = 220.0

    # Zero gravity tilt: pool normal must align with world +Z exactly.
    for phi_yaw in [0.0, 0.45, 0.90]:
        r_vec = np.array([0.0, -40.0, 850.0, phi_yaw, 0.35, 0.12, -0.08, 0.0, 0.0], dtype=np.float64)
        t_part, t_flange1, t_tcp2 = chain.redundancy_to_world_targets(sample, grasp_tf, r_vec)

        n_world = t_part[:3, :3] @ sample.pool_normal
        np.testing.assert_allclose(n_world, [0.0, 0.0, 1.0], atol=1e-9)
        t_world = t_part[:3, :3] @ sample.tangent
        np.testing.assert_allclose(t_world, [math.cos(phi_yaw), math.sin(phi_yaw), 0.0], atol=1e-9)
        np.testing.assert_allclose(t_part[:3, :3] @ sample.pos_mm + t_part[:3, 3], r_vec[:3], atol=1e-9)
        np.testing.assert_allclose(t_flange1 @ grasp_tf, t_part, atol=1e-9)
        np.testing.assert_allclose(t_tcp2[:3, 3], r_vec[:3], atol=1e-9)

        # Solve both arms independently via analytical IK and check closed-chain residuals.
        sols1 = [s for s in chain.rob1.solve_ik_8branch(t_flange1, flange_tool) if s.in_limits]
        sols2 = [s for s in chain.rob2.solve_ik_8branch(t_tcp2, cfg.laser_head) if s.in_limits]
        assert sols1 and sols2

        q1 = sols1[0].q_rad
        q2 = sols2[0].q_rad
        assert chain.gravity_deviation_deg(q1, sample, grasp_tf) < 1e-6
        pos_err_mm, ori_err_deg = chain.relative_pose_error(q1, q2, sample, grasp_tf, r_vec)
        assert pos_err_mm < 1e-3
        assert ori_err_deg < 1e-3

    # With zero work/travel angles and zero gravity tilt, laser +Z points straight down (-Z).
    r_flat = np.array([0.0, -40.0, 850.0, 0.25, 1.17, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    _, _, t_tcp2_flat = chain.redundancy_to_world_targets(sample, grasp_tf, r_flat)
    np.testing.assert_allclose(t_tcp2_flat[:3, 2], [0.0, 0.0, -1.0], atol=1e-9)

    # Nonzero gravity tilt matches arccos(cos(gx) * cos(gy)).
    phi_t = 0.2
    gx, gy = math.radians(6.0), math.radians(-8.0)
    r_tilt = np.array([0.0, -40.0, 850.0, phi_t, 0.0, 0.0, 0.0, gx, gy], dtype=np.float64)
    t_part_t, t_fl1_t, _ = chain.redundancy_to_world_targets(sample, grasp_tf, r_tilt)
    sols1_t = [s for s in chain.rob1.solve_ik_8branch(t_fl1_t, flange_tool) if s.in_limits]
    assert sols1_t
    expected_deg = math.degrees(math.acos(math.cos(gx) * math.cos(gy)))
    assert abs(chain.gravity_deviation_deg(sols1_t[0].q_rad, sample, grasp_tf) - expected_deg) < 1e-5
    expected_n = np.array(
        [math.sin(gy), -math.sin(gx) * math.cos(gy), math.cos(gx) * math.cos(gy)],
        dtype=np.float64,
    )
    c_p, s_p = math.cos(phi_t), math.sin(phi_t)
    rz_p = np.array([[c_p, -s_p, 0.0], [s_p, c_p, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.testing.assert_allclose(t_part_t[:3, :3] @ sample.pool_normal, rz_p @ expected_n, atol=1e-9)


def test_review_focus_2_wrist_singularity_and_umbilical_unwrap() -> None:
    cfg = load_cell_config()
    rob1 = RobotKinematics(cfg.rob1, cfg.base1)
    rob2 = RobotKinematics(cfg.rob2, cfg.base2)

    # 1) Exact wrist singularity q5 == 0 on both heterogeneous robots.
    for kin, tool, q_sing, ref_q4_deg in [
        (rob1, cfg.gripper, np.deg2rad([12.0, 18.0, -25.0, 37.0, 0.0, -42.0]), 22.0),
        (rob2, cfg.laser_head, np.deg2rad([-15.0, 14.0, -30.0, -28.0, 0.0, 51.0]), 15.0),
    ]:
        t_sing = kin.fk_tcp(q_sing, tool)

        # Without ref_q: all branches finite and exact; singular branch locks q4 to 0.0.
        sols_no_ref = kin.solve_ik_8branch(t_sing, tool)
        assert sols_no_ref
        for sol in sols_no_ref:
            assert np.all(np.isfinite(sol.q_rad))
            t_chk = kin.fk_tcp(sol.q_rad, tool)
            assert float(np.linalg.norm(t_chk[:3, 3] - t_sing[:3, 3])) < 1e-4
            assert _rot_err_deg(t_chk[:3, :3], t_sing[:3, :3]) < 1e-4
        sing_no_ref = [s for s in sols_no_ref if s.abs_q5_deg < 1e-3]
        assert sing_no_ref
        assert any(abs(sol.q_rad[3]) < 1e-6 for sol in sing_no_ref)

        # With ref_q: all branches finite; singular branch locks q4 smoothly to ref_q[3].
        ref_q = q_sing.copy()
        ref_q[3] = math.radians(ref_q4_deg)
        sols_ref = kin.solve_ik_8branch(t_sing, tool, ref_q=ref_q)
        assert sols_ref
        assert all(np.all(np.isfinite(s.q_rad)) for s in sols_ref)
        sing_ref = [s for s in sols_ref if s.abs_q5_deg < 1e-3]
        assert sing_ref
        assert any(abs(s.q_rad[3] - ref_q[3]) < 1e-6 for s in sing_ref)

    # 2) Continuous J6 rotation sequence crossing +-180 deg.
    # Positive unwind from +150 deg all the way to +370 deg (+220 deg total travel).
    seq_deg = [150.0, 160.0, 175.0, -170.0, -150.0, -110.0, -60.0, -20.0, 10.0]
    q_prev_1 = np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, seq_deg[0]])
    for ang in seq_deg[1:]:
        q_raw = np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, ang])
        q_unw = rob1.unwrap_joint_solution(q_raw, q_prev_1)
        assert q_unw is not None, f"ROB_1 should smoothly unwrap past +180 to {ang}"
        assert abs(q_unw[5] - q_prev_1[5]) < math.radians(50.0)
        q_prev_1 = q_unw
    assert math.degrees(q_prev_1[5]) == pytest.approx(370.0, abs=1e-9)

    # Negative unwind from -150 deg all the way to -370 deg.
    q_prev_1n = np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, -150.0])
    for ang in [-160.0, -175.0, 170.0, 140.0, 90.0, 30.0, -10.0]:
        q_raw = np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, ang])
        q_unw = rob1.unwrap_joint_solution(q_raw, q_prev_1n)
        assert q_unw is not None, f"ROB_1 should smoothly unwrap past -180 to {ang}"
        q_prev_1n = q_unw
    assert math.degrees(q_prev_1n[5]) == pytest.approx(-370.0, abs=1e-9)

    # ROB_2 has laser umbilical soft limit +/-165 deg on J6: must strictly reject overflow/snap.
    q_ref_2 = np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, 150.0])
    q_ok_2 = rob2.unwrap_joint_solution(np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, 162.0]), q_ref_2)
    assert q_ok_2 is not None
    assert math.degrees(q_ok_2[5]) == pytest.approx(162.0, abs=1e-9)

    for forbidden_deg in [168.0, 175.0, -170.0, -160.0]:
        q_bad = np.deg2rad([0.0, 0.0, -20.0, 0.0, 30.0, forbidden_deg])
        assert rob2.unwrap_joint_solution(q_bad, q_ok_2) is None, (
            f"ROB_2 must reject umbilical unwrap from +162 deg to {forbidden_deg} deg"
        )


def test_gravity_deviation_deg_atan2_precision() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    flange_tool = _identity_tool("tFlange1")
    grasp_tf = np.eye(4, dtype=np.float64)
    grasp_tf[2, 3] = 220.0

    # At q1 = 0 with base1 rz = 90 deg, flange1 axes permute world axes cleanly:
    # check exact sub-microradian and 1-ULP vertical perturbations without acos cliff.
    q0 = np.zeros(6, dtype=np.float64)
    r_fl1 = chain.rob1.fk_flange(q0)[:3, :3]
    for nx, ny, nz, exp_deg in [
        (0.0, 0.0, float(np.nextafter(1.0, 0.0)), 0.0),
        (1.0e-15, -1.0e-15, float(np.nextafter(1.0, 0.0)), math.degrees(math.hypot(1.0e-15, 1.0e-15))),
        (1.0e-8, 0.0, 1.0, math.degrees(math.atan2(1.0e-8, 1.0))),
        (0.0, 0.0, -1.0, 180.0),
    ]:
        n_part = r_fl1.T @ np.array([nx, ny, nz], dtype=np.float64)
        sample_p = SeamSample(
            s_mm=0.0,
            s_norm=0.0,
            pos_mm=np.zeros(3, dtype=np.float64),
            tangent=r_fl1.T @ np.array([1.0, 0.0, 0.0], dtype=np.float64),
            binormal=r_fl1.T @ np.array([0.0, 1.0, 0.0], dtype=np.float64),
            pool_normal=n_part,
            dihedral_rad=math.pi / 2.0,
            curvature_inv_mm=0.0,
        )
        dev_deg = chain.gravity_deviation_deg(q0, sample_p, grasp_tf)
        assert abs(dev_deg - exp_deg) < 1e-12, f"Expected {exp_deg:.15e}, got {dev_deg:.15e}"

    # Verify rotated/composed seam normals at gamma_x = gamma_y = 0 stay well below 1e-10 deg.
    sample = _make_sample(
        pos_mm=np.array([35.0, -28.0, 265.0]),
        tangent=np.array([0.4, 0.85, -0.32]),
        pool_normal=np.array([-0.5, 0.35, 0.79]),
    )
    for phi_yaw in [0.0, 0.17, 0.45, 0.73, 0.90]:
        r_vec = np.array([0.0, -40.0, 850.0, phi_yaw, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        _, t_flange1, _ = chain.redundancy_to_world_targets(sample, grasp_tf, r_vec)
        sols1 = [s for s in chain.rob1.solve_ik_8branch(t_flange1, flange_tool) if s.in_limits]
        assert sols1
        assert chain.gravity_deviation_deg(sols1[0].q_rad, sample, grasp_tf) < 1e-10

