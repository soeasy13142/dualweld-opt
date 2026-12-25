"""Stage II quasi-periodic C2 cubic B-spline 12-DOF continuous trajectory refinement."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.interpolate import BSpline

from dualweld_opt.collision.scene import DualArmCollisionChecker
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import (
    rot_to_so3_vec,
    rot_x,
    rot_y,
    rot_z,
)
from dualweld_opt.models import DualTrajectory, SeamCurve, SeamSample
from dualweld_opt.planner.global_dp import (
    REDUNDANCY_SCALE,
    ContinuousSeam,
    FastRobotIK,
    GlobalDPResult,
)

_TWO_PI = 2.0 * math.pi


@dataclass(frozen=True, slots=True)
class ContinuousOptConfig:
    """Configuration for Stage II quasi-periodic C2 B-spline L-BFGS-B refinement."""

    num_ctrl_pts: int = 16
    num_eval_pts: int = 180
    max_iter: int = 120
    opt_eval_pts: int = 60
    collision_subsample: int = 12
    # Safety gates & soft margins
    min_clearance_mm: float = 10.0
    clearance_safe_margin_mm: float = 22.0
    min_q5_deg: float = 5.0
    q5_soft_margin_deg: float = 14.0
    min_sigma: float = 0.03
    sigma_soft_margin: float = 0.09
    max_gravity_dev_deg: float = 10.0
    gravity_axis_bound_deg: float = 6.8
    joint_limit_soft_margin_deg: float = 12.0
    # Objective weights
    w_jerk: float = 120.0
    w_acc: float = 8.0
    w_vel: float = 0.05
    w_singularity: float = 25.0
    w_q5_barrier: float = 40.0
    w_limit_barrier: float = 30.0
    w_gravity: float = 1.5
    w_collision: float = 200.0
    w_tilt_reg: float = 0.02
    w_anchor_reg: float = 0.0005
    # Dense verification & escalation
    sweep_max_joint_step_deg: float = 1.5
    sweep_max_seam_step_mm: float = 3.0
    escalate_collision_factor: float = 25.0


def _build_bspline_basis(s_vals: np.ndarray, num_ctrl_pts: int, *, closed: bool) -> np.ndarray:
    """Build exact ``(len(s_vals), num_ctrl_pts)`` cubic B-spline basis matrix."""
    k = int(num_ctrl_pts)
    if k < 6:
        raise ValueError(f"num_ctrl_pts must be >= 6, got {k}")
    s = np.asarray(s_vals, dtype=np.float64)
    basis = np.empty((len(s), k), dtype=np.float64)

    if closed:
        # Uniform periodic knots over [0, 1]; wrap first 3 control points for exact C2 periodicity.
        knots = np.arange(-3, k + 4, dtype=np.float64) / float(k)
        s_mod = np.where(np.isclose(s, 1.0, atol=1e-12), 1.0, np.mod(s, 1.0))
        for j in range(k):
            coeff = np.zeros(k + 3, dtype=np.float64)
            coeff[j] = 1.0
            if j < 3:
                coeff[k + j] = 1.0
            basis[:, j] = BSpline(knots, coeff, 3)(s_mod)
    else:
        n_int = k - 4
        inner = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1] if n_int > 0 else np.empty(0)
        knots = np.concatenate([np.zeros(4, dtype=np.float64), inner, np.ones(4, dtype=np.float64)])
        s_clip = np.clip(s, 0.0, 1.0)
        for j in range(k):
            coeff = np.zeros(k, dtype=np.float64)
            coeff[j] = 1.0
            basis[:, j] = BSpline(knots, coeff, 3)(s_clip)
    return basis


def _build_diff_matrices(num_pts: int, *, closed: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build finite-difference matrices ``(D1, D2, D3)`` and periodic wrap shifts ``(w1, w2)``.

    For ``closed=True``, ``s`` covers ``[0, 1)`` uniformly with ``endpoint=False``;
    ``D1 @ Q + w1`` etc. correctly differentiate quasi-periodic paths ``q(s+1) = q(s) + wrap``.
    """
    m = num_pts
    ds = 1.0 / float(m if closed else (m - 1))
    d1 = np.zeros((m, m), dtype=np.float64)
    d2 = np.zeros((m, m), dtype=np.float64)
    w1_coeff = np.zeros(m, dtype=np.float64)
    w2_coeff = np.zeros(m, dtype=np.float64)

    if closed:
        for i in range(m):
            ip = (i + 1) % m
            im = (i - 1) % m
            d1[i, ip] += 0.5 / ds
            d1[i, im] -= 0.5 / ds
            d2[i, ip] += 1.0 / (ds * ds)
            d2[i, i] -= 2.0 / (ds * ds)
            d2[i, im] += 1.0 / (ds * ds)
        w1_coeff[0] = 0.5 / ds
        w1_coeff[-1] = 0.5 / ds
        w2_coeff[0] = -1.0 / (ds * ds)
        w2_coeff[-1] = 1.0 / (ds * ds)
        d3 = d1 @ d2
    else:
        for i in range(m):
            if i == 0:
                d1[i, 0], d1[i, 1] = -1.0 / ds, 1.0 / ds
                d2[i, 0], d2[i, 1], d2[i, 2] = 1.0 / (ds * ds), -2.0 / (ds * ds), 1.0 / (ds * ds)
            elif i == m - 1:
                d1[i, m - 2], d1[i, m - 1] = -1.0 / ds, 1.0 / ds
                d2[i, m - 3], d2[i, m - 2], d2[i, m - 1] = 1.0 / (ds * ds), -2.0 / (ds * ds), 1.0 / (ds * ds)
            else:
                d1[i, i - 1], d1[i, i + 1] = -0.5 / ds, 0.5 / ds
                d2[i, i - 1], d2[i, i], d2[i, i + 1] = 1.0 / (ds * ds), -2.0 / (ds * ds), 1.0 / (ds * ds)
        d3 = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            if i == 0:
                d3[i, 0], d3[i, 1] = -1.0 / ds, 1.0 / ds
            elif i == m - 1:
                d3[i, m - 2], d3[i, m - 1] = -1.0 / ds, 1.0 / ds
            else:
                d3[i, i - 1], d3[i, i + 1] = -0.5 / ds, 0.5 / ds
        d3 = d3 @ d2
    return d1, d2, d3, w1_coeff, w2_coeff


def _fit_initial_ctrl_pts(
    s_dp: np.ndarray,
    r_dp_per: np.ndarray,
    num_ctrl_pts: int,
    *,
    closed: bool,
) -> np.ndarray:
    """Fit smooth regularized cubic B-spline control points to Stage I redundancy samples."""
    b_dp = _build_bspline_basis(s_dp, num_ctrl_pts, closed=closed)
    d2_c = np.zeros((num_ctrl_pts, num_ctrl_pts), dtype=np.float64)
    for j in range(num_ctrl_pts):
        if closed:
            d2_c[j, (j - 1) % num_ctrl_pts] = 1.0
            d2_c[j, j] = -2.0
            d2_c[j, (j + 1) % num_ctrl_pts] = 1.0
        elif 0 < j < num_ctrl_pts - 1:
            d2_c[j, j - 1] = 1.0
            d2_c[j, j] = -2.0
            d2_c[j, j + 1] = 1.0
    reg = 0.015 * (d2_c.T @ d2_c) + 1e-4 * np.eye(num_ctrl_pts, dtype=np.float64)
    lhs = b_dp.T @ b_dp + reg
    rhs = b_dp.T @ r_dp_per
    return np.linalg.solve(lhs, rhs)


def _solve_damped_6x9(jac: np.ndarray, twist_dr: np.ndarray, damp: float = 1e-3) -> np.ndarray:
    jjt = jac @ jac.T + (damp * damp) * np.eye(6, dtype=np.float64)
    return jac.T @ np.linalg.solve(jjt, twist_dr)


def _analytic_dq_dr(
    closed_chain: DualArmClosedChain,
    r_vec: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    t_fl1: np.ndarray,
    t_tcp2: np.ndarray,
) -> np.ndarray:
    """Compute exact 12x9 closed-chain sensitivity ``dq / dr`` at one seam station."""
    xw, yw, zw, phi, psi, alpha, beta, gx, gy = (float(v) for v in r_vec)
    p_seam_m = np.array([xw, yw, zw], dtype=np.float64) * 1e-3
    p_fl1_m = t_fl1[:3, 3] * 1e-3
    r_off_m = p_fl1_m - p_seam_m

    r_z_phi = rot_z(phi)
    r_x_gx = rot_x(gx)
    r_world_seam = r_z_phi @ r_x_gx @ rot_y(gy)

    e_phi = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e_gx = r_z_phi[:, 0]
    e_gy = (r_z_phi @ r_x_gx)[:, 1]
    e_alpha = r_world_seam[:, 0]
    e_beta = (r_world_seam @ rot_x(alpha))[:, 1]
    e_psi = t_tcp2[:3, 2]

    # ROB_1 flange twist wrt [xw, yw, zw, phi, psi, alpha, beta, gx, gy] (units: m, rad).
    twist1_dr = np.zeros((6, 9), dtype=np.float64)
    twist1_dr[:3, :3] = 1e-3 * np.eye(3, dtype=np.float64)
    for col, omega in ((3, e_phi), (7, e_gx), (8, e_gy)):
        twist1_dr[:3, col] = np.cross(omega, r_off_m)
        twist1_dr[3:, col] = omega

    # ROB_2 laser TCP twist wrt r_vec.
    twist2_dr = np.zeros((6, 9), dtype=np.float64)
    twist2_dr[:3, :3] = 1e-3 * np.eye(3, dtype=np.float64)
    for col, omega in ((3, e_phi), (4, e_psi), (5, e_alpha), (6, e_beta), (7, e_gx), (8, e_gy)):
        twist2_dr[3:, col] = omega

    j1 = closed_chain.rob1.jacobian_geometric(q1, closed_chain._flange1_tool, char_length_m=1.0)
    j2 = closed_chain.rob2.jacobian_geometric(q2, closed_chain.cfg.laser_head, char_length_m=1.0)

    dq1_dr = _solve_damped_6x9(j1, twist1_dr)
    dq2_dr = _solve_damped_6x9(j2, twist2_dr)
    return np.vstack([dq1_dr, dq2_dr])


def _compute_kinematic_metrics(
    q_traj: np.ndarray,
    s_grid: np.ndarray,
    total_length_mm: float,
    weld_speed_mm_s: float,
    *,
    closed: bool,
) -> tuple[float, float]:
    """Compute physical RMS acceleration (rad/s^2) and RMS jerk (rad/s^3) at nominal weld speed."""
    total_time = max(total_length_mm / max(weld_speed_mm_s, 1e-6), 1e-6)
    t = s_grid * total_time
    if closed and len(t) >= 5 and math.isclose(float(s_grid[-1] - s_grid[0]), 1.0, abs_tol=1e-9):
        q_per = q_traj[:-1]
        wrap = q_traj[-1] - q_traj[0]
        dt = float(t[1] - t[0])
        q_prev = np.vstack([q_per[-1:] - wrap, q_per[:-1]])
        q_next = np.vstack([q_per[1:], q_per[:1] + wrap])
        acc = (q_next - 2.0 * q_per + q_prev) / (dt * dt)
        acc_prev = np.vstack([acc[-1:], acc[:-1]])
        acc_next = np.vstack([acc[1:], acc[:1]])
        jerk = (acc_next - acc_prev) / (2.0 * dt)
        return float(np.sqrt(np.mean(acc * acc))), float(np.sqrt(np.mean(jerk * jerk)))

    vel = np.gradient(q_traj, t, axis=0)
    acc = np.gradient(vel, t, axis=0)
    jerk = np.gradient(acc, t, axis=0)
    return float(np.sqrt(np.mean(acc * acc))), float(np.sqrt(np.mean(jerk * jerk)))


def _evaluate_dense_trajectory(
    c_seam: ContinuousSeam,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    fast_ik1: FastRobotIK,
    fast_ik2: FastRobotIK,
    dp_result: GlobalDPResult,
    ctrl_pts: np.ndarray,
    linear_winding_r: np.ndarray,
    opt_cfg: ContinuousOptConfig,
) -> tuple[DualTrajectory, np.ndarray]:
    """Evaluate refined C2 spline densely and run full closed-chain & swept collision verification."""
    m = int(opt_cfg.num_eval_pts)
    s_eval = np.linspace(0.0, 1.0, m, endpoint=True)
    b_eval = _build_bspline_basis(s_eval, ctrl_pts.shape[0], closed=c_seam.closed)
    r_eval = b_eval @ ctrl_pts
    if c_seam.closed:
        r_eval[:, 3] += linear_winding_r[0] * s_eval
        r_eval[:, 4] += linear_winding_r[1] * s_eval

    samples = c_seam.sample_grid(s_eval)
    seam_pts = np.vstack([s.pos_mm for s in samples])
    world_part_poses = np.empty((m, 4, 4), dtype=np.float64)
    world_tcp2_poses = np.empty((m, 4, 4), dtype=np.float64)
    q_eval = np.empty((m, 12), dtype=np.float64)

    ref1 = dp_result.q_traj_rad[0, :6].copy()
    ref2 = dp_result.q_traj_rad[0, 6:].copy()
    feasible = True
    max_pos_err = 0.0
    max_ori_err = 0.0
    min_sigma = math.inf
    min_abs_q5 = math.inf
    grav_devs: list[float] = []
    q5_signs1: set[int] = set()
    q5_signs2: set[int] = set()

    for k in range(m):
        t_part, t_fl1, t_tcp2 = closed_chain.redundancy_to_world_targets(samples[k], grasp_tf, r_eval[k])
        world_part_poses[k] = t_part
        world_tcp2_poses[k] = t_tcp2

        q1, ok1, _ = fast_ik1.solve_branch(
            t_fl1, dp_result.branch1_id, ref_q=ref1, require_continuous_unwrap=True
        )
        q2, ok2, _ = fast_ik2.solve_branch(
            t_tcp2, dp_result.branch2_id, ref_q=ref2, require_continuous_unwrap=True
        )
        if q1 is None or q2 is None or not ok1 or not ok2:
            feasible = False
            if q1 is None:
                q1 = ref1.copy()
            if q2 is None:
                q2 = ref2.copy()
        if k > 0:
            u1 = closed_chain.rob1.unwrap_joint_solution(q1, ref1)
            u2 = closed_chain.rob2.unwrap_joint_solution(q2, ref2)
            if u1 is None or u2 is None:
                feasible = False
            else:
                q1, q2 = u1, u2

        q_eval[k, :6] = q1
        q_eval[k, 6:] = q2
        ref1, ref2 = q1, q2

        pos_err, ori_err = closed_chain.relative_pose_error(q1, q2, samples[k], grasp_tf, r_eval[k])
        max_pos_err = max(max_pos_err, pos_err)
        max_ori_err = max(max_ori_err, ori_err)

        sig1, _, q5_1 = closed_chain.rob1.manipulability_metrics(q1, closed_chain._flange1_tool)
        sig2, _, q5_2 = closed_chain.rob2.manipulability_metrics(q2, closed_chain.cfg.laser_head)
        min_sigma = min(min_sigma, sig1, sig2)
        min_abs_q5 = min(min_abs_q5, q5_1, q5_2)
        q5_signs1.add(1 if float(q1[4]) >= 0.0 else -1)
        q5_signs2.add(1 if float(q2[4]) >= 0.0 else -1)

        grav_devs.append(closed_chain.gravity_deviation_deg(q1, samples[k], grasp_tf))

    # Strict joint limits, branch lock, q5 sign, and closed-loop SE(3) checks.
    q1_all = q_eval[:, :6]
    q2_all = q_eval[:, 6:]
    if (
        not np.all(q1_all >= fast_ik1.lo - 1e-6)
        or not np.all(q1_all <= fast_ik1.hi + 1e-6)
        or not np.all(q2_all >= fast_ik2.lo - 1e-6)
        or not np.all(q2_all <= fast_ik2.hi + 1e-6)
        or len(q5_signs1) > 1
        or len(q5_signs2) > 1
        or min_abs_q5 < opt_cfg.min_q5_deg - 1e-3
        or min_sigma < opt_cfg.min_sigma
        or max_pos_err >= 0.05
        or max_ori_err >= 0.05
    ):
        feasible = False

    max_grav = float(max(grav_devs))
    rms_grav = float(np.sqrt(np.mean(np.square(grav_devs))))
    if max_grav > opt_cfg.max_gravity_dev_deg + 1e-4:
        feasible = False

    winding_k1 = 0
    if c_seam.closed:
        winding_k1 = int(round(float(q1_all[-1, 5] - q1_all[0, 5]) / _TWO_PI))
        if float(np.max(np.abs(q2_all[-1] - q2_all[0]))) > math.radians(0.05):
            feasible = False
        tp0 = world_part_poses[0]
        tp1 = world_part_poses[-1]
        if float(np.linalg.norm(tp1[:3, 3] - tp0[:3, 3])) >= 0.05:
            feasible = False
        if math.degrees(float(np.linalg.norm(rot_to_so3_vec(tp0[:3, :3].T @ tp1[:3, :3])))) >= 0.05:
            feasible = False
        tt0 = world_tcp2_poses[0]
        tt1 = world_tcp2_poses[-1]
        if float(np.linalg.norm(tt1[:3, 3] - tt0[:3, 3])) >= 0.05:
            feasible = False
        if math.degrees(float(np.linalg.norm(rot_to_so3_vec(tt0[:3, :3].T @ tt1[:3, :3])))) >= 0.05:
            feasible = False

    # Dense continuous swept collision check across all 4 classes.
    sweep_rep = checker.verify_trajectory_clearance(
        q_eval,
        active_weld_pts_part=seam_pts,
        max_joint_step_deg=opt_cfg.sweep_max_joint_step_deg,
        max_seam_step_mm=opt_cfg.sweep_max_seam_step_mm,
    )
    if sweep_rep.is_collision:
        feasible = False

    rms_acc, rms_jerk = _compute_kinematic_metrics(
        q_eval,
        s_eval,
        c_seam.seam.total_length_mm,
        closed_chain.cfg.process.weld_speed_mm_s,
        closed=c_seam.closed,
    )

    conf1 = closed_chain.rob1.compute_confdata(q1_all[0], dp_result.branch1_id).as_tuple()
    conf2 = closed_chain.rob2.compute_confdata(q2_all[0], dp_result.branch2_id).as_tuple()

    traj = DualTrajectory(
        segment_type="weld",
        seam_id=c_seam.seam.seam_id,
        s_grid=s_eval,
        q_traj_rad=q_eval,
        seam_points_part_mm=seam_pts,
        world_part_poses=world_part_poses,
        world_tcp2_poses=world_tcp2_poses,
        r_traj=r_eval,
        conf1=conf1,
        conf2=conf2,
        closed=c_seam.closed,
        winding_k1=winding_k1,
        max_pos_err_mm=max_pos_err,
        max_ori_err_deg=max_ori_err,
        min_clearance_mm=sweep_rep.min_clearance_mm,
        min_sigma=min_sigma,
        min_abs_q5_deg=min_abs_q5,
        max_gravity_dev_deg=max_grav,
        rms_gravity_dev_deg=rms_grav,
        rms_acc_rad_s2=rms_acc,
        rms_jerk_rad_s3=rms_jerk,
        feasible=feasible,
    )
    # Collect all tight/colliding station parameters (plus mid-segment dips) when clearance is tight.
    hotspots: list[float] = []
    if sweep_rep.min_clearance_mm < opt_cfg.clearance_safe_margin_mm:
        best_found_clear = math.inf
        for k in range(m):
            rep_k = checker.check_state(q1_all[k], q2_all[k], active_weld_pt_part=seam_pts[k])
            if rep_k.min_clearance_mm < best_found_clear:
                best_found_clear = rep_k.min_clearance_mm
            if rep_k.min_clearance_mm < opt_cfg.clearance_safe_margin_mm:
                hotspots.append(float(s_eval[k]))
        if sweep_rep.min_clearance_mm < best_found_clear - 1e-6:
            for k in range(m - 1):
                q_mid = 0.5 * (q_eval[k] + q_eval[k + 1])
                pt_mid = 0.5 * (seam_pts[k] + seam_pts[k + 1])
                rep_mid = checker.check_state(q_mid[:6], q_mid[6:], active_weld_pt_part=pt_mid)
                if rep_mid.min_clearance_mm < best_found_clear:
                    best_found_clear = rep_mid.min_clearance_mm
                if rep_mid.min_clearance_mm < opt_cfg.clearance_safe_margin_mm:
                    hotspots.append(0.5 * (float(s_eval[k]) + float(s_eval[k + 1])))
        if not hotspots or (
            sweep_rep.min_clearance_mm < opt_cfg.min_clearance_mm
            and best_found_clear >= opt_cfg.min_clearance_mm
        ):
            worst_s = float(s_eval[0])
            worst_seg_clear = math.inf
            for k in range(m - 1):
                seg_rep = checker.verify_trajectory_clearance(
                    q_eval[k : k + 2],
                    active_weld_pts_part=seam_pts[k : k + 2],
                    max_joint_step_deg=opt_cfg.sweep_max_joint_step_deg,
                    max_seam_step_mm=opt_cfg.sweep_max_seam_step_mm,
                )
                if seg_rep.min_clearance_mm < worst_seg_clear:
                    worst_seg_clear = seg_rep.min_clearance_mm
                    worst_s = 0.5 * (float(s_eval[k]) + float(s_eval[k + 1]))
            hotspots.append(worst_s)
    return traj, np.asarray(hotspots, dtype=np.float64)


def _run_lbfgs_pass(
    c_seam: ContinuousSeam,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    fast_ik1: FastRobotIK,
    fast_ik2: FastRobotIK,
    dp_result: GlobalDPResult,
    c0: np.ndarray,
    r_anchor: np.ndarray,
    linear_winding_r: np.ndarray,
    q_winding_vec: np.ndarray,
    opt_cfg: ContinuousOptConfig,
    *,
    w_collision: float,
    extra_col_s: np.ndarray | None = None,
) -> np.ndarray:
    """Solve smooth B-spline optimization via L-BFGS-B using exact analytic chain-rule gradients."""
    k_ctrl = c0.shape[0]
    m_opt = int(opt_cfg.opt_eval_pts)
    s_opt = np.linspace(0.0, 1.0, m_opt, endpoint=not c_seam.closed)
    samples_opt = c_seam.sample_grid(s_opt)
    b_opt = _build_bspline_basis(s_opt, k_ctrl, closed=c_seam.closed)
    d1, d2, d3, w1_c, w2_c = _build_diff_matrices(m_opt, closed=c_seam.closed)
    w1_mat = w1_c[:, None] * q_winding_vec[None, :]
    w2_mat = w2_c[:, None] * q_winding_vec[None, :]
    w3_mat = d1 @ w2_mat

    lin_opt = np.zeros((m_opt, 9), dtype=np.float64)
    if c_seam.closed:
        lin_opt[:, 3] = linear_winding_r[0] * s_opt
        lin_opt[:, 4] = linear_winding_r[1] * s_opt

    # Interpolate Stage I q reference on s_opt to keep ROB_1/ROB_2 on exact winding sheets.
    q_refs_opt = np.column_stack(
        [np.interp(s_opt, dp_result.s_grid, dp_result.q_traj_rad[:, j]) for j in range(12)]
    )

    col_idx_base = np.linspace(0, m_opt - 1, min(opt_cfg.collision_subsample, m_opt), dtype=int)
    col_indices = set(int(i) for i in col_idx_base)
    if extra_col_s is not None:
        for s_val in extra_col_s:
            idx_near = int(np.argmin(np.abs(s_opt - float(s_val))))
            col_indices.add(idx_near)
    col_idx_list = sorted(col_indices)

    lo_all = np.concatenate([fast_ik1.lo, fast_ik2.lo])
    hi_all = np.concatenate([fast_ik1.hi, fast_ik2.hi])
    lim_margin = math.radians(opt_cfg.joint_limit_soft_margin_deg)
    q5_margin = math.radians(opt_cfg.q5_soft_margin_deg)
    grav_soft = math.radians(8.0)

    # Tight per-channel box bounds around Stage I warm start prevent branch/limit escape.
    max_work = math.radians(closed_chain.cfg.process.max_work_angle_deg)
    max_travel = math.radians(closed_chain.cfg.process.max_travel_angle_deg)
    max_g_axis = math.radians(opt_cfg.gravity_axis_bound_deg)
    lb = np.empty_like(c0)
    ub = np.empty_like(c0)
    for j in range(k_ctrl):
        lb[j, 0] = max(-420.0, float(c0[j, 0]) - 220.0)
        ub[j, 0] = min(420.0, float(c0[j, 0]) + 220.0)
        lb[j, 1] = max(-420.0, float(c0[j, 1]) - 220.0)
        ub[j, 1] = min(420.0, float(c0[j, 1]) + 220.0)
        lb[j, 2] = max(620.0, float(c0[j, 2]) - 220.0)
        ub[j, 2] = min(1380.0, float(c0[j, 2]) + 220.0)
        lb[j, 3] = float(c0[j, 3]) - math.radians(32.0)
        ub[j, 3] = float(c0[j, 3]) + math.radians(32.0)
        lb[j, 4] = float(c0[j, 4]) - math.radians(40.0)
        ub[j, 4] = float(c0[j, 4]) + math.radians(40.0)
        lb[j, 5] = -max_work
        ub[j, 5] = max_work
        lb[j, 6] = -max_travel
        ub[j, 6] = max_travel
        lb[j, 7] = -max_g_axis
        ub[j, 7] = max_g_axis
        lb[j, 8] = -max_g_axis
        ub[j, 8] = max_g_axis

    c0_clipped = np.clip(c0, lb, ub)
    scale = REDUNDANCY_SCALE[None, :]
    bounds = [
        (float(lb[j, ch] / scale[0, ch]), float(ub[j, ch] / scale[0, ch]))
        for j in range(k_ctrl)
        for ch in range(9)
    ]

    # Normalize derivative weights to match dimensionless O(1) curve scale.
    inv_m = 1.0 / float(m_opt)
    w_v = opt_cfg.w_vel * inv_m * 1e-2
    w_a = opt_cfg.w_acc * inv_m * 1e-4
    w_j = opt_cfg.w_jerk * inv_m * 1e-6
    n_col = float(max(1, len(col_idx_list)))
    col_margin = opt_cfg.clearance_safe_margin_mm
    fd_eps_r = np.array([1.0, 1.0, 1.0, 0.005, 0.005, 0.005, 0.005, 0.004, 0.004], dtype=np.float64)

    def _obj_and_grad(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        ctrl = x_flat.reshape(k_ctrl, 9) * scale
        r_mat = b_opt @ ctrl + lin_opt

        q_mat = np.empty((m_opt, 12), dtype=np.float64)
        t_fl1_list: list[np.ndarray] = []
        t_tcp2_list: list[np.ndarray] = []
        dq_dr_list: list[np.ndarray] = []
        df_dq = np.zeros((m_opt, 12), dtype=np.float64)
        df_dr = np.zeros((m_opt, 9), dtype=np.float64)

        for k in range(m_opt):
            _, t_fl1, t_tcp2 = closed_chain.redundancy_to_world_targets(samples_opt[k], grasp_tf, r_mat[k])
            t_fl1_list.append(t_fl1)
            t_tcp2_list.append(t_tcp2)
            q1, ok1, _ = fast_ik1.solve_branch(
                t_fl1, dp_result.branch1_id, ref_q=q_refs_opt[k, :6], require_continuous_unwrap=True
            )
            q2, ok2, _ = fast_ik2.solve_branch(
                t_tcp2, dp_result.branch2_id, ref_q=q_refs_opt[k, 6:], require_continuous_unwrap=True
            )
            if q1 is None or q2 is None:
                return 1e8, np.zeros_like(x_flat)
            q_k = np.concatenate([q1, q2])
            q_mat[k] = q_k
            dq_dr_list.append(_analytic_dq_dr(closed_chain, r_mat[k], q1, q2, t_fl1, t_tcp2))

        # 1) Joint smoothness (velocity, acceleration, jerk) with exact quasi-periodic winding handling.
        v_mat = d1 @ q_mat + w1_mat
        a_mat = d2 @ q_mat + w2_mat
        j_mat = d3 @ q_mat + w3_mat
        loss_smooth = (
            w_v * float(np.sum(v_mat * v_mat))
            + w_a * float(np.sum(a_mat * a_mat))
            + w_j * float(np.sum(j_mat * j_mat))
        )
        df_dq += 2.0 * (w_v * (d1.T @ v_mat) + w_a * (d2.T @ a_mat) + w_j * (d3.T @ j_mat))

        # 2) Joint limit soft barrier (strictly keeps ROB_2 J6 well inside +-165 deg and ROB_1 inside +-400 deg).
        lim_lo_def = np.maximum(0.0, (lo_all[None, :] + lim_margin) - q_mat)
        lim_hi_def = np.maximum(0.0, q_mat - (hi_all[None, :] - lim_margin))
        w_lim = opt_cfg.w_limit_barrier * inv_m
        loss_lim = w_lim * float(np.sum(lim_lo_def * lim_lo_def + lim_hi_def * lim_hi_def)) / (lim_margin * lim_margin)
        df_dq += (2.0 * w_lim / (lim_margin * lim_margin)) * (lim_hi_def - lim_lo_def)

        # 3) Wrist singularity |q5| soft barrier on both arms.
        w_q5 = opt_cfg.w_q5_barrier * inv_m
        loss_q5 = 0.0
        for col_q5 in (4, 10):
            q5_vals = q_mat[:, col_q5]
            q5_abs = np.abs(q5_vals)
            deficit = np.maximum(0.0, q5_margin - q5_abs)
            loss_q5 += w_q5 * float(np.sum(deficit * deficit)) / (q5_margin * q5_margin)
            df_dq[:, col_q5] += -(2.0 * w_q5 / (q5_margin * q5_margin)) * deficit * np.sign(q5_vals)

        # 4) Active-set min_sigma manipulability barrier.
        w_sig = opt_cfg.w_singularity * inv_m
        sig_thr = opt_cfg.sigma_soft_margin
        loss_sig = 0.0
        for k in range(m_opt):
            q1_k = q_mat[k, :6]
            q2_k = q_mat[k, 6:]
            j1 = closed_chain.rob1.jacobian_geometric(q1_k, closed_chain._flange1_tool, char_length_m=1.0)
            j2 = closed_chain.rob2.jacobian_geometric(q2_k, closed_chain.cfg.laser_head, char_length_m=1.0)
            s1 = float(np.linalg.svd(j1, compute_uv=False)[-1])
            s2 = float(np.linalg.svd(j2, compute_uv=False)[-1])
            for arm_idx, s_val, rob, tool, q_arm in (
                (0, s1, closed_chain.rob1, closed_chain._flange1_tool, q1_k),
                (6, s2, closed_chain.rob2, closed_chain.cfg.laser_head, q2_k),
            ):
                if s_val < sig_thr:
                    def_s = sig_thr - s_val
                    loss_sig += w_sig * (def_s * def_s) / (sig_thr * sig_thr)
                    eps_q = 1e-3
                    for j_idx in range(6):
                        qp = q_arm.copy()
                        qp[j_idx] += eps_q
                        jp = rob.jacobian_geometric(qp, tool, char_length_m=1.0)
                        sp = float(np.linalg.svd(jp, compute_uv=False)[-1])
                        ds_dq = (sp - s_val) / eps_q
                        df_dq[k, arm_idx + j_idx] += -(2.0 * w_sig / (sig_thr * sig_thr)) * def_s * ds_dq

        # 5) Gravity deviation barrier (exact derivative of acos(cos(gx)cos(gy))).
        gx = r_mat[:, 7]
        gy = r_mat[:, 8]
        cos_g = np.clip(np.cos(gx) * np.cos(gy), -1.0 + 1e-12, 1.0 - 1e-12)
        gam = np.arccos(cos_g)
        gam_def = np.maximum(0.0, gam - grav_soft)
        w_g = opt_cfg.w_gravity * inv_m
        loss_grav = w_g * float(np.sum((gam_def / grav_soft) ** 2 + 0.04 * (gam / grav_soft) ** 2))
        dloss_dgam = (2.0 * w_g / (grav_soft * grav_soft)) * (gam_def + 0.04 * gam)
        inv_sin = 1.0 / np.sqrt(np.maximum(1.0 - cos_g * cos_g, 1e-12))
        df_dr[:, 7] += dloss_dgam * inv_sin * np.sin(gx) * np.cos(gy)
        df_dr[:, 8] += dloss_dgam * inv_sin * np.cos(gx) * np.sin(gy)

        # 6) Tilt and mild Stage I anchor regularization.
        w_t = opt_cfg.w_tilt_reg * inv_m
        loss_tilt = w_t * float(np.sum(r_mat[:, 5] ** 2 + r_mat[:, 6] ** 2))
        df_dr[:, 5] += 2.0 * w_t * r_mat[:, 5]
        df_dr[:, 6] += 2.0 * w_t * r_mat[:, 6]

        w_anc = opt_cfg.w_anchor_reg * inv_m
        r_diff = (r_mat - r_anchor) / scale
        loss_anc = w_anc * float(np.sum(r_diff * r_diff))
        df_dr += (2.0 * w_anc / scale) * r_diff

        # 7) Active-set 4-class 3D collision clearance barrier (steep extra wall below 6 mm).
        loss_col = 0.0
        w_c = w_collision / n_col
        hard_margin = 6.0
        for idx_k in col_idx_list:
            q_k = q_mat[idx_k]
            rep = checker.check_state(q_k[:6], q_k[6:], active_weld_pt_part=samples_opt[idx_k].pos_mm)
            d_mm = rep.min_clearance_mm
            if d_mm < col_margin:
                def_c = col_margin - d_mm
                loss_col += w_c * (def_c * def_c) / (col_margin * col_margin)
                dloss_dd = -(2.0 * w_c / (col_margin * col_margin)) * def_c
                if d_mm < hard_margin:
                    def_h = hard_margin - d_mm
                    loss_col += 25.0 * w_c * (def_h * def_h) / (hard_margin * hard_margin)
                    dloss_dd += -(50.0 * w_c / (hard_margin * hard_margin)) * def_h
                # Local active-set finite difference wrt r_k only for tight stations.
                for ch in range(9):
                    r_p = r_mat[idx_k].copy()
                    r_p[ch] += fd_eps_r[ch]
                    _, tf1_p, ttcp2_p = closed_chain.redundancy_to_world_targets(
                        samples_opt[idx_k], grasp_tf, r_p
                    )
                    q1_p, ok1_p, _ = fast_ik1.solve_branch(
                        tf1_p, dp_result.branch1_id, ref_q=q_k[:6], require_continuous_unwrap=True
                    )
                    q2_p, ok2_p, _ = fast_ik2.solve_branch(
                        ttcp2_p, dp_result.branch2_id, ref_q=q_k[6:], require_continuous_unwrap=True
                    )
                    if q1_p is None or q2_p is None or not ok1_p or not ok2_p:
                        continue
                    rep_p = checker.check_state(q1_p, q2_p, active_weld_pt_part=samples_opt[idx_k].pos_mm)
                    dd_dr = (rep_p.min_clearance_mm - d_mm) / fd_eps_r[ch]
                    df_dr[idx_k, ch] += dloss_dd * dd_dr

        # Chain rule: dF / dR = (dq / dr)^T @ dF / dQ + dF / dR_local; dF / dC = B^T @ dF / dR.
        for k in range(m_opt):
            df_dr[k] += dq_dr_list[k].T @ df_dq[k]
        grad_ctrl = (b_opt.T @ df_dr) * scale
        total_loss = loss_smooth + loss_lim + loss_q5 + loss_sig + loss_grav + loss_tilt + loss_anc + loss_col
        return float(total_loss), grad_ctrl.ravel()

    x0 = (c0_clipped / scale).ravel()
    res = minimize(
        _obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": int(opt_cfg.max_iter), "ftol": 1e-6},
    )
    return res.x.reshape(k_ctrl, 9) * scale


def refine_trajectory_continuous(
    seam: SeamCurve,
    grasp_transform: np.ndarray,
    dp_result: GlobalDPResult,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    config: ContinuousOptConfig | None = None,
) -> DualTrajectory:
    """Refine a Stage I DP path into a dense C2 quasi-periodic 12-DOF continuous trajectory."""
    opt_cfg = ContinuousOptConfig() if config is None else config
    grasp_tf = np.asarray(grasp_transform, dtype=np.float64)
    if not dp_result.feasible:
        return DualTrajectory(
            segment_type="weld",
            seam_id=seam.seam_id,
            s_grid=dp_result.s_grid.copy(),
            q_traj_rad=dp_result.q_traj_rad.copy(),
            r_traj=dp_result.r_traj.copy(),
            conf1=dp_result.conf1,
            conf2=dp_result.conf2,
            closed=seam.closed,
            winding_k1=dp_result.winding_k1,
            feasible=False,
        )

    c_seam = ContinuousSeam(seam, start_index=dp_result.start_index)
    fast_ik1 = FastRobotIK(closed_chain.rob1, closed_chain._flange1_tool)
    fast_ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)

    # Separate linear 2*pi*k*s winding from periodic angular channels for closed seams.
    r_dp_per = dp_result.r_traj.copy()
    linear_winding_r = np.zeros(2, dtype=np.float64)
    q_winding_vec = np.zeros(12, dtype=np.float64)
    if seam.closed:
        k_phi = int(round(float(dp_result.r_traj[-1, 3] - dp_result.r_traj[0, 3]) / _TWO_PI))
        k_psi = int(round(float(dp_result.r_traj[-1, 4] - dp_result.r_traj[0, 4]) / _TWO_PI))
        linear_winding_r[0] = k_phi * _TWO_PI
        linear_winding_r[1] = k_psi * _TWO_PI
        r_dp_per[:, 3] -= linear_winding_r[0] * dp_result.s_grid
        r_dp_per[:, 4] -= linear_winding_r[1] * dp_result.s_grid
        # Quantize joint winding vector strictly to integer multiples of 2*pi.
        q_winding_vec = np.round((dp_result.q_traj_rad[-1] - dp_result.q_traj_rad[0]) / _TWO_PI) * _TWO_PI

    c0 = _fit_initial_ctrl_pts(dp_result.s_grid, r_dp_per, opt_cfg.num_ctrl_pts, closed=seam.closed)
    s_opt = np.linspace(0.0, 1.0, opt_cfg.opt_eval_pts, endpoint=not seam.closed)
    r_anchor = _build_bspline_basis(s_opt, opt_cfg.num_ctrl_pts, closed=seam.closed) @ c0
    if seam.closed:
        r_anchor[:, 3] += linear_winding_r[0] * s_opt
        r_anchor[:, 4] += linear_winding_r[1] * s_opt

    # Primary L-BFGS-B refinement pass.
    c_opt = _run_lbfgs_pass(
        c_seam,
        grasp_tf,
        closed_chain,
        checker,
        fast_ik1,
        fast_ik2,
        dp_result,
        c0,
        r_anchor,
        linear_winding_r,
        q_winding_vec,
        opt_cfg,
        w_collision=opt_cfg.w_collision,
    )
    traj, hotspot_s = _evaluate_dense_trajectory(
        c_seam,
        grasp_tf,
        closed_chain,
        checker,
        fast_ik1,
        fast_ik2,
        dp_result,
        c_opt,
        linear_winding_r,
        opt_cfg,
    )

    # Automatic single-pass collision barrier escalation only when clearance itself is violated.
    if traj.min_clearance_mm < opt_cfg.min_clearance_mm:
        # Warm-start escalation from the tighter of c_opt and Stage I c0 so collisions unwind rapidly.
        c_esc_start = c0 if traj.min_clearance_mm <= 0.0 else c_opt
        c_esc = _run_lbfgs_pass(
            c_seam,
            grasp_tf,
            closed_chain,
            checker,
            fast_ik1,
            fast_ik2,
            dp_result,
            c_esc_start,
            r_anchor,
            linear_winding_r,
            q_winding_vec,
            opt_cfg,
            w_collision=opt_cfg.w_collision * opt_cfg.escalate_collision_factor,
            extra_col_s=hotspot_s,
        )
        traj_esc, _ = _evaluate_dense_trajectory(
            c_seam,
            grasp_tf,
            closed_chain,
            checker,
            fast_ik1,
            fast_ik2,
            dp_result,
            c_esc,
            linear_winding_r,
            opt_cfg,
        )
        if traj_esc.feasible and (not traj.feasible or traj_esc.min_clearance_mm > traj.min_clearance_mm):
            traj = traj_esc
        elif not traj.feasible and traj_esc.min_clearance_mm > traj.min_clearance_mm:
            traj = traj_esc

    return traj
