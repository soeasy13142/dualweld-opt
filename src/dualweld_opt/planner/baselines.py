"""Ablation baselines (B0-B3) and full-cycle dual-arm planning dispatcher."""

from __future__ import annotations

import math

import numpy as np

from dualweld_opt.collision.scene import DualArmCollisionChecker
from dualweld_opt.geometry.weldments import WeldmentAsset
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import (
    _R_X_PI,
    inv_tf,
    make_tf,
    rot_to_so3_vec,
    rot_z,
)
from dualweld_opt.models import DualTrajectory, SeamCurve, SeamSample
from dualweld_opt.planner.continuous_opt import (
    ContinuousOptConfig,
    _compute_kinematic_metrics,
    refine_trajectory_continuous,
)
from dualweld_opt.planner.global_dp import (
    ContinuousSeam,
    DPPlannerConfig,
    FastRobotIK,
    solve_global_dp,
)
from dualweld_opt.planner.transition_rrt import plan_12dof_transition

VALID_METHODS = (
    "b0_single_arm",
    "b1_decoupled_gravity",
    "b2_local_clik",
    "b3_stage1_dp",
    "ours",
)

_TWO_PI = 2.0 * math.pi
_MIN_SIGMA_GATE = 0.03
_MAX_TRACK_POS_ERR_MM = 0.05
_MAX_TRACK_ORI_ERR_DEG = 0.05
_DEFAULT_EVAL_PTS = 180
_AUX_NOMINAL_SPEED_MM_S = 120.0


def _rotation_align_a_to_b(a_unit: np.ndarray, b_unit: np.ndarray) -> np.ndarray:
    """Shortest-arc SO(3) rotation mapping unit vector ``a_unit`` onto ``b_unit``."""
    a = np.asarray(a_unit, dtype=np.float64)
    b = np.asarray(b_unit, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    v = np.cross(a, b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c < -1.0 + 1e-10:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a[0])) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    s = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + s + (s @ s) / (1.0 + c)


def _evaluate_weld_telemetry(
    q_traj: np.ndarray,
    s_grid: np.ndarray,
    samples: list[SeamSample],
    t_part_tcp2_des_list: list[np.ndarray],
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    r_traj: np.ndarray | None = None,
    branch1_id: int = 0,
    branch2_id: int = 0,
    branch_consistent: bool = True,
    sweep_max_joint_step_deg: float = 1.5,
    sweep_max_seam_step_mm: float = 3.0,
) -> DualTrajectory:
    """Compute exact closed-chain, gravity, singularity, collision, and smoothness telemetry."""
    m = len(samples)
    seam_pts = np.vstack([s.pos_mm for s in samples])
    world_part_poses = np.empty((m, 4, 4), dtype=np.float64)
    world_tcp2_poses = np.empty((m, 4, 4), dtype=np.float64)

    lo1 = np.deg2rad(np.asarray(closed_chain.cfg.rob1.joint_lower_deg, dtype=np.float64))
    hi1 = np.deg2rad(np.asarray(closed_chain.cfg.rob1.joint_upper_deg, dtype=np.float64))
    lo2 = np.deg2rad(np.asarray(closed_chain.cfg.rob2.joint_lower_deg, dtype=np.float64))
    hi2 = np.deg2rad(np.asarray(closed_chain.cfg.rob2.joint_upper_deg, dtype=np.float64))

    max_pos_err = 0.0
    max_ori_err = 0.0
    min_sigma = math.inf
    min_abs_q5 = math.inf
    grav_devs: list[float] = []
    q5_signs1: set[int] = set()
    q5_signs2: set[int] = set()

    for k in range(m):
        q1 = q_traj[k, :6]
        q2 = q_traj[k, 6:]
        t_part_act = closed_chain.rob1.fk_flange(q1) @ grasp_tf
        t_tcp2_act = closed_chain.rob2.fk_tcp(q2, closed_chain.cfg.laser_head)
        world_part_poses[k] = t_part_act
        world_tcp2_poses[k] = t_tcp2_act

        t_rel_act = inv_tf(t_part_act) @ t_tcp2_act
        t_rel_des = t_part_tcp2_des_list[k]
        pos_err = float(np.linalg.norm(t_rel_act[:3, 3] - t_rel_des[:3, 3]))
        ori_err = math.degrees(
            float(np.linalg.norm(rot_to_so3_vec(t_rel_des[:3, :3].T @ t_rel_act[:3, :3])))
        )
        max_pos_err = max(max_pos_err, pos_err)
        max_ori_err = max(max_ori_err, ori_err)

        sig1, _, q5_1 = closed_chain.rob1.manipulability_metrics(q1, closed_chain._flange1_tool)
        sig2, _, q5_2 = closed_chain.rob2.manipulability_metrics(q2, closed_chain.cfg.laser_head)
        min_sigma = min(min_sigma, sig1, sig2)
        min_abs_q5 = min(min_abs_q5, q5_1, q5_2)
        q5_signs1.add(1 if float(q1[4]) >= 0.0 else -1)
        q5_signs2.add(1 if float(q2[4]) >= 0.0 else -1)

        grav_devs.append(closed_chain.gravity_deviation_deg(q1, samples[k], grasp_tf))

    q1_all = q_traj[:, :6]
    q2_all = q_traj[:, 6:]
    in_limits = (
        bool(np.all(np.isfinite(q_traj)))
        and bool(np.all(q1_all >= lo1 - 1e-6))
        and bool(np.all(q1_all <= hi1 + 1e-6))
        and bool(np.all(q2_all >= lo2 - 1e-6))
        and bool(np.all(q2_all <= hi2 + 1e-6))
    )
    max_grav = float(max(grav_devs))
    rms_grav = float(np.sqrt(np.mean(np.square(grav_devs))))

    sweep_rep = checker.verify_trajectory_clearance(
        q_traj,
        active_weld_pts_part=seam_pts,
        max_joint_step_deg=sweep_max_joint_step_deg,
        max_seam_step_mm=sweep_max_seam_step_mm,
    )

    rms_acc, rms_jerk = _compute_kinematic_metrics(
        q_traj,
        s_grid,
        seam.total_length_mm,
        closed_chain.cfg.process.weld_speed_mm_s,
        closed=seam.closed,
    )

    winding_k1 = 0
    closure_ok = True
    if seam.closed:
        if float(np.max(np.abs(q2_all[-1] - q2_all[0]))) > math.radians(0.05):
            closure_ok = False
        tp0, tp1 = world_part_poses[0], world_part_poses[-1]
        if float(np.linalg.norm(tp1[:3, 3] - tp0[:3, 3])) >= _MAX_TRACK_POS_ERR_MM:
            closure_ok = False
        if (
            math.degrees(float(np.linalg.norm(rot_to_so3_vec(tp0[:3, :3].T @ tp1[:3, :3]))))
            >= _MAX_TRACK_ORI_ERR_DEG
        ):
            closure_ok = False
        tt0, tt1 = world_tcp2_poses[0], world_tcp2_poses[-1]
        if float(np.linalg.norm(tt1[:3, 3] - tt0[:3, 3])) >= _MAX_TRACK_POS_ERR_MM:
            closure_ok = False
        if (
            math.degrees(float(np.linalg.norm(rot_to_so3_vec(tt0[:3, :3].T @ tt1[:3, :3]))))
            >= _MAX_TRACK_ORI_ERR_DEG
        ):
            closure_ok = False
        if closure_ok:
            winding_k1 = int(round(float(q1_all[-1, 5] - q1_all[0, 5]) / _TWO_PI))

    feasible = (
        in_limits
        and branch_consistent
        and closure_ok
        and len(q5_signs1) == 1
        and len(q5_signs2) == 1
        and (not sweep_rep.is_collision)
        and (max_pos_err < _MAX_TRACK_POS_ERR_MM)
        and (max_ori_err < _MAX_TRACK_ORI_ERR_DEG)
        and (max_grav <= closed_chain.cfg.process.max_gravity_dev_deg + 1e-4)
        and (min_abs_q5 >= closed_chain.cfg.process.min_q5_deg - 1e-3)
        and (min_sigma >= _MIN_SIGMA_GATE)
    )

    conf1 = closed_chain.rob1.compute_confdata(q1_all[0], branch1_id).as_tuple()
    conf2 = closed_chain.rob2.compute_confdata(q2_all[0], branch2_id).as_tuple()
    return DualTrajectory(
        segment_type="weld",
        seam_id=seam.seam_id,
        s_grid=s_grid,
        q_traj_rad=q_traj,
        seam_points_part_mm=seam_pts,
        world_part_poses=world_part_poses,
        world_tcp2_poses=world_tcp2_poses,
        r_traj=r_traj,
        conf1=conf1,
        conf2=conf2,
        closed=seam.closed,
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


def _sample_desired_part_tcp2(sample: SeamSample, psi_rad: float = 0.0) -> np.ndarray:
    r_part_seam = np.column_stack([sample.tangent, sample.binormal, sample.pool_normal])
    r_part_tcp2 = r_part_seam @ _R_X_PI @ rot_z(psi_rad)
    return make_tf(r_part_tcp2, np.asarray(sample.pos_mm, dtype=np.float64))


def _solve_b0_single_arm(
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    num_eval_pts: int = _DEFAULT_EVAL_PTS,
) -> tuple[DualTrajectory, int, int]:
    """B0: Hold workpiece stationary at best shared-workspace pose; ROB_2 tracks alone."""
    c_seam = ContinuousSeam(seam, start_index=0)
    s_eval = np.linspace(0.0, 1.0, num_eval_pts, endpoint=True)
    samples = c_seam.sample_grid(s_eval)
    probe_idx = np.linspace(0, num_eval_pts - 1, 24, dtype=int)
    probe_samples = [samples[int(i)] for i in probe_idx]

    fast_ik1 = FastRobotIK(closed_chain.rob1, closed_chain._flange1_tool)
    fast_ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)

    # Align the seam's mean pool_normal to world +Z: optimal stationary pose for PA gravity.
    mean_n = np.mean(seam.pool_normals, axis=0)
    mean_n /= max(float(np.linalg.norm(mean_n)), 1e-12)
    r_align = _rotation_align_a_to_b(mean_n, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    centroid_part = np.mean(seam.points_mm, axis=0)

    # Search shared-workspace centers and yaw angles for the strongest stationary workpiece pose.
    # Screen cheaply with analytical IK first, then evaluate 4-class collision on top candidates.
    probe_coarse = probe_samples[::2]
    ik_candidates: list[tuple[tuple[int, float], np.ndarray, int, int, float]] = []
    for xw in (-120.0, 0.0, 120.0):
        for yw in (-120.0, 0.0, 120.0):
            for zw in (940.0, 1060.0):
                p_center_w = np.array([xw, yw, zw], dtype=np.float64)
                for phi_deg in (-90.0, 0.0, 90.0, 180.0):
                    r_wp = rot_z(math.radians(phi_deg)) @ r_align
                    t_wp = make_tf(r_wp, p_center_w - r_wp @ centroid_part)
                    t_fl1 = t_wp @ inv_tf(grasp_tf)
                    sols1 = fast_ik1.solve_all_branches(t_fl1)
                    for b1, q1_fix, ok1, q5_1 in sols1:
                        if not ok1 or q5_1 < 5.0:
                            continue
                        for b2 in range(8):
                            for psi_deg in (-120.0, -60.0, 0.0, 60.0, 120.0, 180.0):
                                psi_rad = math.radians(psi_deg)
                                ok_cnt = 0
                                min_q5 = q5_1
                                ref2: np.ndarray | None = None
                                for sp in probe_coarse:
                                    t_tcp2 = t_wp @ _sample_desired_part_tcp2(sp, psi_rad)
                                    q2, ok2, q5_2 = fast_ik2.solve_branch(
                                        t_tcp2,
                                        b2,
                                        ref_q=ref2,
                                        require_continuous_unwrap=ref2 is not None,
                                    )
                                    if q2 is None or not ok2:
                                        continue
                                    ok_cnt += 1
                                    ref2 = q2
                                    min_q5 = min(min_q5, q5_2)
                                if ok_cnt > 0:
                                    ik_candidates.append(((ok_cnt, min_q5), q1_fix.copy(), b1, b2, psi_rad))

    ik_candidates.sort(key=lambda item: item[0], reverse=True)
    # Score up to 48 diverse high-coverage IK candidates with full 4-class collision checks.
    selected_cands: list[tuple[np.ndarray, int, int, float]] = []
    seen_buckets: set[tuple[int, int, int]] = set()
    for _, q1_fix, b1, b2, psi_rad in ik_candidates:
        bucket = (b1, b2, round(math.degrees(psi_rad) / 60.0))
        if bucket in seen_buckets and len(selected_cands) < 32:
            continue
        seen_buckets.add(bucket)
        selected_cands.append((q1_fix, b1, b2, psi_rad))
        if len(selected_cands) >= 48:
            break

    best_cfg: tuple[tuple[int, int, float, float], np.ndarray, int, int, float] | None = None
    for q1_fix, b1, b2, psi_rad in selected_cands:
        t_wp = closed_chain.rob1.fk_flange(q1_fix) @ grasp_tf
        ok_cnt = 0
        clear_cnt = 0
        min_clr = math.inf
        min_q5 = abs(math.degrees(float(q1_fix[4])))
        ref2 = None
        for sp in probe_samples:
            t_tcp2 = t_wp @ _sample_desired_part_tcp2(sp, psi_rad)
            q2, ok2, q5_2 = fast_ik2.solve_branch(
                t_tcp2,
                b2,
                ref_q=ref2,
                require_continuous_unwrap=ref2 is not None,
            )
            if q2 is None or not ok2:
                continue
            ok_cnt += 1
            ref2 = q2
            min_q5 = min(min_q5, q5_2)
            rep = checker.check_state(q1_fix, q2, active_weld_pt_part=sp.pos_mm)
            min_clr = min(min_clr, rep.min_clearance_mm)
            if not rep.is_collision:
                clear_cnt += 1
        if ok_cnt == 0:
            continue
        if not math.isfinite(min_clr):
            min_clr = -1000.0
        rank = (clear_cnt, ok_cnt, min_clr, min_q5)
        if best_cfg is None or rank > best_cfg[0]:
            best_cfg = (rank, q1_fix, b1, b2, psi_rad)

    if best_cfg is None:
        q_zero = np.zeros((num_eval_pts, 12), dtype=np.float64)
        des_list = [_sample_desired_part_tcp2(sp, 0.0) for sp in samples]
        traj = _evaluate_weld_telemetry(
            q_zero, s_eval, samples, des_list, seam, grasp_tf, closed_chain, checker, branch_consistent=False
        )
        return traj, 0, 0

    _, q1_fixed, b1_best, b2_best, psi_best = best_cfg
    t_wp_fixed = closed_chain.rob1.fk_flange(q1_fixed) @ grasp_tf
    des_list = [_sample_desired_part_tcp2(sp, psi_best) for sp in samples]

    q_traj = np.empty((num_eval_pts, 12), dtype=np.float64)
    q_traj[:, :6] = q1_fixed[None, :]
    ref2: np.ndarray | None = None
    branch_consistent = True

    for k, sp in enumerate(samples):
        t_tcp2 = t_wp_fixed @ des_list[k]
        q2, ok2, _ = fast_ik2.solve_branch(
            t_tcp2, b2_best, ref_q=ref2, require_continuous_unwrap=ref2 is not None
        )
        if q2 is not None and ok2:
            q_traj[k, 6:] = q2
            ref2 = q2
            continue
        # Fallback: choose nearest in-limit branch if primary branch drops out; mark branch switch.
        branch_consistent = False
        best_alt: tuple[float, np.ndarray] | None = None
        for b_alt, q_alt, ok_alt, _ in fast_ik2.solve_all_branches(t_tcp2, ref_q=ref2):
            if not ok_alt:
                continue
            dist = 0.0 if ref2 is None else float(np.linalg.norm(q_alt - ref2))
            if best_alt is None or dist < best_alt[0]:
                best_alt = (dist, q_alt)
        if best_alt is not None:
            q_traj[k, 6:] = best_alt[1]
            ref2 = best_alt[1]
        elif ref2 is not None:
            q_traj[k, 6:] = ref2
        else:
            q_traj[k, 6:] = np.zeros(6, dtype=np.float64)

    traj = _evaluate_weld_telemetry(
        q_traj,
        s_eval,
        samples,
        des_list,
        seam,
        grasp_tf,
        closed_chain,
        checker,
        branch1_id=b1_best,
        branch2_id=b2_best,
        branch_consistent=branch_consistent,
    )
    return traj, b1_best, b2_best


def _solve_b1_decoupled_gravity(
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    num_eval_pts: int = _DEFAULT_EVAL_PTS,
) -> tuple[DualTrajectory, int, int]:
    """B1: ROB_1 independently aligns pool_normal -> +Z; ROB_2 tracks nearest IK."""
    c_seam = ContinuousSeam(seam, start_index=0)
    s_eval = np.linspace(0.0, 1.0, num_eval_pts, endpoint=True)
    samples = c_seam.sample_grid(s_eval)

    fast_ik1 = FastRobotIK(closed_chain.rob1, closed_chain._flange1_tool)
    fast_ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)

    # Phase 1: ROB_1 chooses its own best center/branch ignoring ROB_2 completely.
    best_r1: tuple[float, float, float, float, int, np.ndarray] | None = None
    probe_s = np.linspace(0.0, 1.0, 19, endpoint=True)
    probe_samples = c_seam.sample_grid(probe_s)
    for xw, yw, zw in ((0.0, 0.0, 1020.0), (0.0, -80.0, 1020.0), (0.0, 80.0, 1020.0), (0.0, 0.0, 1120.0)):
        for phi_deg in (0.0, 90.0, -90.0, 180.0):
            phi_rad = math.radians(phi_deg)
            for b1 in range(8):
                qs1: list[np.ndarray] = []
                ref1: np.ndarray | None = None
                ok_all = True
                min_q5_1 = math.inf
                for sp in probe_samples:
                    r_vec = np.array([xw, yw, zw, phi_rad, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    _, tf1, _ = closed_chain.redundancy_to_world_targets(sp, grasp_tf, r_vec)
                    q1, ok1, q5_1 = fast_ik1.solve_branch(
                        tf1, b1, ref_q=ref1, require_continuous_unwrap=ref1 is not None
                    )
                    if q1 is None or not ok1:
                        ok_all = False
                        break
                    qs1.append(q1)
                    ref1 = q1
                    min_q5_1 = min(min_q5_1, q5_1)
                if not ok_all or min_q5_1 < 5.0:
                    continue
                arr1 = np.vstack(qs1)
                # ROB_1 optimizes strictly its own motion & joint-limit margin (ignoring ROB_2).
                motion = float(np.sum(np.diff(arr1, axis=0) ** 2))
                margin = float(np.min(np.minimum(arr1 - fast_ik1.lo, fast_ik1.hi - arr1)))
                score = 4.0 * margin + 0.05 * min_q5_1 - 0.1 * motion - 0.005 * abs(phi_deg)
                if best_r1 is None or score > best_r1[0]:
                    best_r1 = (score, xw, yw, zw, b1, np.array([phi_rad], dtype=np.float64))

    if best_r1 is None:
        xw_b, yw_b, zw_b, b1_b, phi_b = 0.0, 0.0, 1020.0, 0, 0.0
    else:
        _, xw_b, yw_b, zw_b, b1_b, phi_arr = best_r1
        phi_b = float(phi_arr[0])

    q1_traj = np.empty((num_eval_pts, 6), dtype=np.float64)
    r_traj = np.empty((num_eval_pts, 9), dtype=np.float64)
    ref1 = None
    branch_consistent = True
    for k, sp in enumerate(samples):
        r_vec = np.array([xw_b, yw_b, zw_b, phi_b, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        _, tf1, _ = closed_chain.redundancy_to_world_targets(sp, grasp_tf, r_vec)
        q1, ok1, _ = fast_ik1.solve_branch(
            tf1, b1_b, ref_q=ref1, require_continuous_unwrap=ref1 is not None
        )
        if q1 is None or not ok1:
            branch_consistent = False
            alt = [
                (0.0 if ref1 is None else float(np.linalg.norm(qa - ref1)), qa)
                for _, qa, oka, _ in fast_ik1.solve_all_branches(tf1, ref_q=ref1)
                if oka
            ]
            q1 = min(alt, key=lambda item: item[0])[1] if alt else (ref1.copy() if ref1 is not None else np.zeros(6))
        q1_traj[k] = q1
        ref1 = q1
        r_traj[k] = r_vec

    # Phase 2: ROB_2 picks the best feasible start pose (psi, branch2) at s=0 only (no global lookahead),
    # then tracks nearest in-limit IK solution per sample.
    start_cands2: list[tuple[bool, float, float, int, np.ndarray]] = []
    for psi_deg in (0.0, 60.0, -60.0, 120.0, -120.0, 180.0):
        psi_rad = math.radians(psi_deg)
        r0_p = r_traj[0].copy()
        r0_p[4] = psi_rad
        _, _, t_tcp2_0 = closed_chain.redundancy_to_world_targets(samples[0], grasp_tf, r0_p)
        for b2, q2, ok2, q5_2 in fast_ik2.solve_all_branches(t_tcp2_0):
            if not ok2:
                continue
            rep0 = checker.check_state(q1_traj[0], q2, active_weld_pt_part=samples[0].pos_mm)
            start_cands2.append((not rep0.is_collision, rep0.min_clearance_mm, q5_2, b2, q2))
    if start_cands2:
        start_cands2.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _, _, _, b2_cur, q2_cur = start_cands2[0]
        # Recover the matching psi_init from the chosen start pose.
        t_part_0 = closed_chain.rob1.fk_flange(q1_traj[0]) @ grasp_tf
        t_tcp2_0_act = closed_chain.rob2.fk_tcp(q2_cur, closed_chain.cfg.laser_head)
        r_rel_0 = (inv_tf(t_part_0) @ t_tcp2_0_act)[:3, :3]
        r_seam_0 = np.column_stack([samples[0].tangent, samples[0].binormal, samples[0].pool_normal])
        r_z_psi = _R_X_PI.T @ r_seam_0.T @ r_rel_0
        psi_init = math.atan2(float(r_z_psi[1, 0]), float(r_z_psi[0, 0]))
    else:
        b2_cur, q2_cur, psi_init = 0, np.zeros(6, dtype=np.float64), 0.0
        branch_consistent = False

    b2_init = b2_cur
    q2_traj = np.empty((num_eval_pts, 6), dtype=np.float64)
    q2_traj[0] = q2_cur
    r_traj[0, 4] = psi_init
    des_list = [_sample_desired_part_tcp2(sp, psi_init) for sp in samples]

    for k in range(1, num_eval_pts):
        r_k = r_traj[k].copy()
        r_k[4] = psi_init
        r_traj[k] = r_k
        _, _, t_tcp2_k = closed_chain.redundancy_to_world_targets(samples[k], grasp_tf, r_k)
        q2_same, ok_same, _ = fast_ik2.solve_branch(
            t_tcp2_k, b2_cur, ref_q=q2_traj[k - 1], require_continuous_unwrap=True
        )
        if q2_same is not None and ok_same and float(np.max(np.abs(q2_same - q2_traj[k - 1]))) < math.radians(45.0):
            q2_traj[k] = q2_same
            continue
        # Fall back to nearest in-limit IK across all 8 branches (classic decoupled tracker).
        alts = [
            (float(np.linalg.norm(qa - q2_traj[k - 1])), ba, qa)
            for ba, qa, oka, _ in fast_ik2.solve_all_branches(t_tcp2_k, ref_q=q2_traj[k - 1])
            if oka
        ]
        if alts:
            _, b_new, q_new = min(alts, key=lambda item: item[0])
            if b_new != b2_init:
                branch_consistent = False
            b2_cur = b_new
            q2_traj[k] = q_new
        else:
            branch_consistent = False
            q2_traj[k] = q2_same if q2_same is not None else q2_traj[k - 1].copy()

    q_traj = np.hstack([q1_traj, q2_traj])
    traj = _evaluate_weld_telemetry(
        q_traj,
        s_eval,
        samples,
        des_list,
        seam,
        grasp_tf,
        closed_chain,
        checker,
        r_traj=r_traj,
        branch1_id=b1_b,
        branch2_id=b2_init,
        branch_consistent=branch_consistent,
    )
    return traj, b1_b, b2_init


def _nullspace_gradient(
    q: np.ndarray,
    sample: SeamSample,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Gradient of H(q) = manipulability + joint-limit centering + mild gravity alignment."""
    q1 = q[:6]
    q2 = q[6:]
    mid = 0.5 * (lo + hi)
    half = np.maximum(0.5 * (hi - lo), 1e-6)
    norm_q = (q - mid) / half
    # Joint-limit centering gradient: d/dq [-0.5 * ||(q - mid)/half||^2].
    grad_lim = -norm_q / half

    # Manipulability gradient (log Yoshikawa manipulability via small central/forward FD).
    eps = 1e-3
    grad_man = np.zeros(12, dtype=np.float64)
    _, w1_0, _ = closed_chain.rob1.manipulability_metrics(q1, closed_chain._flange1_tool)
    _, w2_0, _ = closed_chain.rob2.manipulability_metrics(q2, closed_chain.cfg.laser_head)
    f1_0 = math.log(max(w1_0, 1e-12))
    f2_0 = math.log(max(w2_0, 1e-12))
    for j in range(6):
        q1_p = q1.copy()
        q1_p[j] += eps
        _, w1_p, _ = closed_chain.rob1.manipulability_metrics(q1_p, closed_chain._flange1_tool)
        grad_man[j] = (math.log(max(w1_p, 1e-12)) - f1_0) / eps

        q2_p = q2.copy()
        q2_p[j] += eps
        _, w2_p, _ = closed_chain.rob2.manipulability_metrics(q2_p, closed_chain.cfg.laser_head)
        grad_man[6 + j] = (math.log(max(w2_p, 1e-12)) - f2_0) / eps

    # Analytic gravity-alignment gradient wrt ROB_1 joints: d/dq1 (e_z . n_world).
    grad_grav = np.zeros(12, dtype=np.float64)
    t_part = closed_chain.rob1.fk_flange(q1) @ grasp_tf
    n_world = t_part[:3, :3] @ np.asarray(sample.pool_normal, dtype=np.float64)
    j1_rot = closed_chain.rob1.jacobian_geometric(q1, closed_chain._flange1_tool, char_length_m=1.0)[3:, :]
    # d(e_z . n)/dq = e_z . (omega x n) = (n x e_z) . omega.
    axis_g = np.cross(n_world, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    grad_grav[:6] = axis_g @ j1_rot

    return 0.6 * grad_lim + 0.12 * grad_man + 0.8 * grad_grav


def _infer_arm_branch_and_q5_sign(robot, q_rad: np.ndarray) -> tuple[int, int]:
    """Return ``(branch_id, q5_sign)`` matching ``RobotKinematics.solve_ik_8branch``."""
    qk = robot._to_kin(q_rad)
    t_0_wrist = robot._t_base_world @ robot.fk_link_frames(q_rad)[5]
    wx, wy = float(t_0_wrist[0, 3]), float(t_0_wrist[1, 3])
    r_w = wx * math.cos(float(qk[0])) + wy * math.sin(float(qk[0]))
    branch_s = 0 if r_w >= 0.0 else 1

    theta3 = math.atan2(
        math.sin(float(qk[2]) - robot._phi34),
        math.cos(float(qk[2]) - robot._phi34),
    )
    branch_e = 0 if math.cos(theta3) >= 0.0 else 1

    q5_wrapped = math.atan2(math.sin(float(qk[4])), math.cos(float(qk[4])))
    branch_w = 0 if q5_wrapped >= 0.0 else 1
    q5_sign = 1 if float(q_rad[4]) >= 0.0 else -1
    return (branch_s << 2) | (branch_e << 1) | branch_w, q5_sign


def _check_branch_consistency(
    q_traj: np.ndarray,
    closed_chain: DualArmClosedChain,
    *,
    branch1_id: int | None = None,
    branch2_id: int | None = None,
) -> bool:
    """Return True iff both arms preserve a single IK branch and q5 sign across ``q_traj``."""
    if q_traj.shape[0] == 0:
        return False
    b1_set: set[int] = set()
    b2_set: set[int] = set()
    s1_set: set[int] = set()
    s2_set: set[int] = set()
    for k in range(q_traj.shape[0]):
        b1, s1 = _infer_arm_branch_and_q5_sign(closed_chain.rob1, q_traj[k, :6])
        b2, s2 = _infer_arm_branch_and_q5_sign(closed_chain.rob2, q_traj[k, 6:])
        b1_set.add(b1)
        b2_set.add(b2)
        s1_set.add(s1)
        s2_set.add(s2)
    if len(b1_set) != 1 or len(b2_set) != 1 or len(s1_set) != 1 or len(s2_set) != 1:
        return False
    if branch1_id is not None and next(iter(b1_set)) != int(branch1_id):
        return False
    if branch2_id is not None and next(iter(b2_set)) != int(branch2_id):
        return False
    return True


def _solve_b2_local_clik(
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    num_eval_pts: int = _DEFAULT_EVAL_PTS,
) -> tuple[DualTrajectory, int, int]:
    """B2: Relative-Jacobian damped-pseudoinverse CLIK with nullspace gradient projection."""
    c_seam = ContinuousSeam(seam, start_index=0)
    s_eval = np.linspace(0.0, 1.0, num_eval_pts, endpoint=True)
    samples = c_seam.sample_grid(s_eval)

    fast_ik1 = FastRobotIK(closed_chain.rob1, closed_chain._flange1_tool)
    fast_ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)
    lo = np.concatenate([fast_ik1.lo, fast_ik2.lo])
    hi = np.concatenate([fast_ik1.hi, fast_ik2.hi])

    # Valid single-point initialization at s=0 (no global full-seam DP lookahead).
    q0: np.ndarray | None = None
    b1_init = 0
    b2_init = 0
    psi_init = 0.0
    best_q0_clr = -math.inf
    for xw, yw, zw in ((0.0, 0.0, 1020.0), (0.0, -80.0, 1040.0), (0.0, 80.0, 1040.0), (0.0, 0.0, 1120.0)):
        for phi_deg in (0.0, 90.0, -90.0, 180.0):
            phi_rad = math.radians(phi_deg)
            r_base = np.array([xw, yw, zw, phi_rad, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            _, tf1_0, _ = closed_chain.redundancy_to_world_targets(samples[0], grasp_tf, r_base)
            sols1 = [(b1, q1, q5) for b1, q1, ok, q5 in fast_ik1.solve_all_branches(tf1_0) if ok and q5 >= 10.0]
            if not sols1:
                continue
            for psi_deg in (0.0, 60.0, -60.0, 120.0, -120.0, 180.0):
                psi_rad = math.radians(psi_deg)
                r0 = r_base.copy()
                r0[4] = psi_rad
                _, _, ttcp2_0 = closed_chain.redundancy_to_world_targets(samples[0], grasp_tf, r0)
                sols2 = [(b2, q2, q5) for b2, q2, ok, q5 in fast_ik2.solve_all_branches(ttcp2_0) if ok and q5 >= 10.0]
                for b1, q1, _ in sols1:
                    for b2, q2, _ in sols2:
                        rep0 = checker.check_state(q1, q2, active_weld_pt_part=samples[0].pos_mm)
                        if not rep0.is_collision and rep0.min_clearance_mm > best_q0_clr:
                            best_q0_clr = rep0.min_clearance_mm
                            q0 = np.concatenate([q1, q2])
                            b1_init, b2_init, psi_init = b1, b2, psi_rad
            if q0 is not None and best_q0_clr >= 20.0:
                break
        if q0 is not None and best_q0_clr >= 20.0:
            break

    if q0 is None:
        q0 = np.zeros(12, dtype=np.float64)

    des_list = [_sample_desired_part_tcp2(sp, psi_init) for sp in samples]
    q_traj = np.empty((num_eval_pts, 12), dtype=np.float64)
    q_traj[0] = q0
    eye12 = np.eye(12, dtype=np.float64)
    eye6 = np.eye(6, dtype=np.float64)
    lam = 0.025
    alpha_null = 0.08
    max_sub_step = 0.12

    q_cur = q0.copy()
    for k in range(1, num_eval_pts):
        t_rel_des = des_list[k]
        for it in range(16):
            q1, q2 = q_cur[:6], q_cur[6:]
            t_part_act = closed_chain.rob1.fk_flange(q1) @ grasp_tf
            t_tcp2_act = closed_chain.rob2.fk_tcp(q2, closed_chain.cfg.laser_head)
            t_rel_act = inv_tf(t_part_act) @ t_tcp2_act

            # Express relative pose tracking error in world frame matching relative_jacobian().
            e_pos_part_m = (t_rel_des[:3, 3] - t_rel_act[:3, 3]) * 1e-3
            e_ori_part = rot_to_so3_vec(t_rel_des[:3, :3] @ t_rel_act[:3, :3].T)
            r_wp = t_part_act[:3, :3]
            e_twist = np.concatenate([r_wp @ e_pos_part_m, r_wp @ e_ori_part])

            err_pos = float(np.linalg.norm(e_pos_part_m))
            err_ori = float(np.linalg.norm(e_ori_part))
            if err_pos < 1e-5 and err_ori < 1e-4 and it >= 1:
                break

            j_rel = closed_chain.relative_jacobian(q1, q2)
            grad_h = (
                _nullspace_gradient(q_cur, samples[k], grasp_tf, closed_chain, lo, hi)
                if it < 3
                else None
            )
            # Active-set clamping: freeze saturated joints pushing further past their soft bounds
            # and re-solve the reduced DLS step so remaining free joints compensate closed-chain error.
            active = np.zeros(12, dtype=bool)
            dq = np.zeros(12, dtype=np.float64)
            bound_tol = 1e-6
            for _ in range(4):
                j_eff = j_rel.copy()
                if np.any(active):
                    j_eff[:, active] = 0.0
                jjt = j_eff @ j_eff.T + (lam * lam) * eye6
                j_pinv = j_eff.T @ np.linalg.solve(jjt, eye6)
                dq_task = j_pinv @ (0.85 * e_twist)

                # Inject nullspace gradient projection on initial iterations, then polish exact pose.
                if grad_h is not None:
                    grad_eff = grad_h.copy()
                    if np.any(active):
                        grad_eff[active] = 0.0
                    null_proj = eye12 - j_pinv @ j_eff
                    dq_null = null_proj @ (alpha_null * grad_eff)
                    dq = dq_task + dq_null
                else:
                    dq = dq_task

                if np.any(active):
                    dq[active] = 0.0
                pushing_out = (
                    ((q_cur <= lo + bound_tol) & (dq < -1e-12))
                    | ((q_cur >= hi - bound_tol) & (dq > 1e-12))
                ) & (~active)
                if not np.any(pushing_out):
                    break
                active |= pushing_out

            max_d = float(np.max(np.abs(dq)))
            if max_d > max_sub_step:
                dq *= max_sub_step / max_d
            q_cur = np.clip(q_cur + dq, lo, hi)
        q_traj[k] = q_cur

    branch_ok = _check_branch_consistency(
        q_traj,
        closed_chain,
        branch1_id=b1_init,
        branch2_id=b2_init,
    )
    traj = _evaluate_weld_telemetry(
        q_traj,
        s_eval,
        samples,
        des_list,
        seam,
        grasp_tf,
        closed_chain,
        checker,
        branch1_id=b1_init,
        branch2_id=b2_init,
        branch_consistent=branch_ok,
    )
    return traj, b1_init, b2_init


def _eval_stage1_dp_dense(
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    dp_res,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    num_eval_pts: int = _DEFAULT_EVAL_PTS,
) -> DualTrajectory:
    """Evaluate Stage I DP piecewise-linear redundancy path on the dense Stage II grid."""
    if not dp_res.feasible:
        return DualTrajectory(
            segment_type="weld",
            seam_id=seam.seam_id,
            s_grid=dp_res.s_grid.copy(),
            q_traj_rad=dp_res.q_traj_rad.copy(),
            r_traj=dp_res.r_traj.copy(),
            conf1=dp_res.conf1,
            conf2=dp_res.conf2,
            closed=seam.closed,
            winding_k1=dp_res.winding_k1,
            feasible=False,
        )
    c_seam = ContinuousSeam(seam, start_index=dp_res.start_index)
    s_eval = np.linspace(0.0, 1.0, num_eval_pts, endpoint=True)
    samples = c_seam.sample_grid(s_eval)
    r_eval = np.column_stack([np.interp(s_eval, dp_res.s_grid, dp_res.r_traj[:, c]) for c in range(9)])
    ik1 = FastRobotIK(closed_chain.rob1, closed_chain._flange1_tool)
    ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)

    q_eval = np.empty((num_eval_pts, 12), dtype=np.float64)
    des_list: list[np.ndarray] = []
    ref1 = dp_res.q_traj_rad[0, :6].copy()
    ref2 = dp_res.q_traj_rad[0, 6:].copy()
    branch_ok = True
    for k, sp in enumerate(samples):
        t_part, tf1, ttcp2 = closed_chain.redundancy_to_world_targets(sp, grasp_tf, r_eval[k])
        des_list.append(inv_tf(t_part) @ ttcp2)
        q1_k, ok1, _ = ik1.solve_branch(tf1, dp_res.branch1_id, ref_q=ref1, require_continuous_unwrap=True)
        q2_k, ok2, _ = ik2.solve_branch(ttcp2, dp_res.branch2_id, ref_q=ref2, require_continuous_unwrap=True)
        if q1_k is None or q2_k is None or not ok1 or not ok2:
            branch_ok = False
        q_eval[k, :6] = ref1 if q1_k is None else q1_k
        q_eval[k, 6:] = ref2 if q2_k is None else q2_k
        ref1, ref2 = q_eval[k, :6], q_eval[k, 6:]

    return _evaluate_weld_telemetry(
        q_eval,
        s_eval,
        samples,
        des_list,
        seam,
        grasp_tf,
        closed_chain,
        checker,
        r_traj=r_eval,
        branch1_id=dp_res.branch1_id,
        branch2_id=dp_res.branch2_id,
        branch_consistent=branch_ok,
    )


def _find_retracted_pose(
    q_weld: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    branch2_id: int,
) -> np.ndarray:
    """Compute a safe collision-free laser-off retract/approach pose near ``q_weld``."""
    ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)
    q1 = q_weld[:6].copy()
    q2 = q_weld[6:].copy()
    t_tcp2 = closed_chain.rob2.fk_tcp(q2, closed_chain.cfg.laser_head)

    # First try retreating along the negative laser beam axis (-Z_tcp2), then world +Z lift.
    for dist_mm in (80.0, 60.0, 45.0, 30.0):
        t_ret = t_tcp2.copy()
        t_ret[:3, 3] = t_tcp2[:3, 3] - dist_mm * t_tcp2[:3, 2]
        q2_ret, ok2, q5_2 = ik2.solve_branch(t_ret, branch2_id, ref_q=q2, require_continuous_unwrap=True)
        if q2_ret is None or not ok2 or q5_2 < closed_chain.cfg.process.min_q5_deg:
            continue
        q_cand = np.concatenate([q1, q2_ret])
        if not checker.verify_trajectory_clearance(
            np.vstack([q_weld, q_cand]), max_joint_step_deg=1.5
        ).is_collision:
            return q_cand

    for lift_mm in (90.0, 60.0, 40.0):
        t_ret = t_tcp2.copy()
        t_ret[2, 3] += lift_mm
        q2_ret, ok2, q5_2 = ik2.solve_branch(t_ret, branch2_id, ref_q=q2, require_continuous_unwrap=True)
        if q2_ret is None or not ok2 or q5_2 < closed_chain.cfg.process.min_q5_deg:
            continue
        q_cand = np.concatenate([q1, q2_ret])
        if not checker.verify_trajectory_clearance(
            np.vstack([q_weld, q_cand]), max_joint_step_deg=1.5
        ).is_collision:
            return q_cand

    # Last fallback: keep ROB_2 pulled slightly back in joint space toward midpoint if collision-free.
    q2_park = np.array([0.0, -0.35, -0.35, 0.0, 0.65, 0.0], dtype=np.float64)
    q_cand = np.concatenate([q1, q2_park])
    if not checker.check_state(q1, q2_park).is_collision:
        return q_cand
    return q_weld.copy()


def _find_safe_unwind_q2(
    q1_goal: np.ndarray,
    q2_pref: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    branch2_id: int,
) -> np.ndarray:
    """Return ``q2_pref`` if collision-free against ``q1_goal``, else a lifted/parked ``q2``."""
    if not checker.check_state(q1_goal, q2_pref).is_collision:
        return q2_pref.copy()
    ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)
    t_pref = closed_chain.rob2.fk_tcp(q2_pref, closed_chain.cfg.laser_head)
    for lift_mm in (100.0, 180.0, 260.0):
        t_up = t_pref.copy()
        t_up[2, 3] += lift_mm
        q2_up, ok2, _ = ik2.solve_branch(t_up, branch2_id, ref_q=q2_pref, require_continuous_unwrap=True)
        if q2_up is not None and ok2 and not checker.check_state(q1_goal, q2_up).is_collision:
            return q2_up
    q2_park = np.array([0.0, -0.4, -0.4, 0.0, 0.7, 0.0], dtype=np.float64)
    return q2_park


def _build_aux_trajectory(
    segment_type: str,
    seam_id: str,
    q_traj: np.ndarray,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    branch1_id: int,
    branch2_id: int,
) -> DualTrajectory:
    n = q_traj.shape[0]
    s_grid = np.linspace(0.0, 1.0, n, endpoint=True)
    world_part_poses = np.empty((n, 4, 4), dtype=np.float64)
    world_tcp2_poses = np.empty((n, 4, 4), dtype=np.float64)
    min_sigma = math.inf
    min_abs_q5 = math.inf
    for k in range(n):
        world_part_poses[k] = closed_chain.rob1.fk_flange(q_traj[k, :6]) @ grasp_tf
        world_tcp2_poses[k] = closed_chain.rob2.fk_tcp(q_traj[k, 6:], closed_chain.cfg.laser_head)
        sig1, _, q5_1 = closed_chain.rob1.manipulability_metrics(q_traj[k, :6], closed_chain._flange1_tool)
        sig2, _, q5_2 = closed_chain.rob2.manipulability_metrics(q_traj[k, 6:], closed_chain.cfg.laser_head)
        min_sigma = min(min_sigma, sig1, sig2)
        min_abs_q5 = min(min_abs_q5, q5_1, q5_2)

    sweep_rep = checker.verify_trajectory_clearance(q_traj, max_joint_step_deg=1.5)
    # Estimate smooth auxiliary duration from max joint angular displacement (~1 rad/s nominal).
    arc_len = float(np.sum(np.linalg.norm(np.diff(q_traj, axis=0), axis=1)))
    equiv_len_mm = max(arc_len * _AUX_NOMINAL_SPEED_MM_S, 12.0)
    rms_acc, rms_jerk = _compute_kinematic_metrics(
        q_traj, s_grid, equiv_len_mm, _AUX_NOMINAL_SPEED_MM_S, closed=False
    )
    lo = np.deg2rad(
        np.concatenate([closed_chain.cfg.rob1.joint_lower_deg, closed_chain.cfg.rob2.joint_lower_deg])
    )
    hi = np.deg2rad(
        np.concatenate([closed_chain.cfg.rob1.joint_upper_deg, closed_chain.cfg.rob2.joint_upper_deg])
    )
    in_limits = bool(np.all(q_traj >= lo[None, :] - 1e-6) and np.all(q_traj <= hi[None, :] + 1e-6))
    winding_k1 = int(round(float(q_traj[-1, 5] - q_traj[0, 5]) / _TWO_PI))
    return DualTrajectory(
        segment_type=segment_type,  # type: ignore[arg-type]
        seam_id=seam_id,
        s_grid=s_grid,
        q_traj_rad=q_traj,
        world_part_poses=world_part_poses,
        world_tcp2_poses=world_tcp2_poses,
        conf1=closed_chain.rob1.compute_confdata(q_traj[0, :6], branch1_id).as_tuple(),
        conf2=closed_chain.rob2.compute_confdata(q_traj[0, 6:], branch2_id).as_tuple(),
        closed=False,
        winding_k1=winding_k1,
        min_clearance_mm=sweep_rep.min_clearance_mm,
        min_sigma=min_sigma,
        min_abs_q5_deg=min_abs_q5,
        rms_acc_rad_s2=rms_acc,
        rms_jerk_rad_s3=rms_jerk,
        feasible=in_limits and (not sweep_rep.is_collision),
    )


def _safe_transition_segment(
    segment_type: str,
    seam_id: str,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    branch1_id: int,
    branch2_id: int,
    *,
    seed: int,
) -> DualTrajectory:
    lo = np.deg2rad(
        np.concatenate([closed_chain.cfg.rob1.joint_lower_deg, closed_chain.cfg.rob2.joint_lower_deg])
    )
    hi = np.deg2rad(
        np.concatenate([closed_chain.cfg.rob1.joint_upper_deg, closed_chain.cfg.rob2.joint_upper_deg])
    )
    in_lim_s = bool(np.all(q_start >= lo - 1e-5) and np.all(q_start <= hi + 1e-5))
    in_lim_g = bool(np.all(q_goal >= lo - 1e-5) and np.all(q_goal <= hi + 1e-5))
    if (
        in_lim_s
        and in_lim_g
        and not checker.check_state(q_start[:6], q_start[6:]).is_collision
        and not checker.check_state(q_goal[:6], q_goal[6:]).is_collision
    ):
        q_path = plan_12dof_transition(q_start, q_goal, closed_chain, checker, seed=seed)
    else:
        n_lin = max(2, math.ceil(float(np.max(np.abs(np.rad2deg(q_goal - q_start)))) / 1.5) + 1)
        alphas = np.linspace(0.0, 1.0, n_lin, dtype=np.float64)
        q_path = q_start[None, :] + alphas[:, None] * (q_goal - q_start)[None, :]
    return _build_aux_trajectory(
        segment_type, seam_id, q_path, grasp_tf, closed_chain, checker, branch1_id, branch2_id
    )


def plan_weldment_full_cycle(
    weldment: WeldmentAsset,
    seams: list[SeamCurve],
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    method: str = "ours",
    seed: int = 42,
    dp_config: DPPlannerConfig | None = None,
    opt_config: ContinuousOptConfig | None = None,
) -> list[DualTrajectory]:
    """Plan a full multi-segment dual-arm welding cycle for a chosen method/baseline.

    Supported ``method`` values:
        ``"b0_single_arm"``, ``"b1_decoupled_gravity"``, ``"b2_local_clik"``,
        ``"b3_stage1_dp"``, ``"ours"``.
    """
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {VALID_METHODS}")
    if not seams:
        raise ValueError("seams must contain at least one SeamCurve")

    dp_cfg = DPPlannerConfig() if dp_config is None else dp_config
    opt_cfg = ContinuousOptConfig() if opt_config is None else opt_config
    grasp_tf = np.asarray(weldment.grasp_transform, dtype=np.float64)
    num_eval_pts = int(opt_cfg.num_eval_pts)

    # First solve the weld segment(s) with the requested planner.
    weld_items: list[tuple[SeamCurve, DualTrajectory, int, int]] = []
    for seam in seams:
        if method == "b0_single_arm":
            w_traj, b1, b2 = _solve_b0_single_arm(
                seam, grasp_tf, closed_chain, checker, num_eval_pts=num_eval_pts
            )
        elif method == "b1_decoupled_gravity":
            w_traj, b1, b2 = _solve_b1_decoupled_gravity(
                seam, grasp_tf, closed_chain, checker, num_eval_pts=num_eval_pts
            )
        elif method == "b2_local_clik":
            w_traj, b1, b2 = _solve_b2_local_clik(
                seam, grasp_tf, closed_chain, checker, num_eval_pts=num_eval_pts
            )
        elif method == "b3_stage1_dp":
            dp_res = solve_global_dp(seam, grasp_tf, closed_chain, checker, config=dp_cfg)
            w_traj = _eval_stage1_dp_dense(
                seam, grasp_tf, dp_res, closed_chain, checker, num_eval_pts=num_eval_pts
            )
            b1, b2 = dp_res.branch1_id, dp_res.branch2_id
        else:
            dp_res = solve_global_dp(seam, grasp_tf, closed_chain, checker, config=dp_cfg)
            w_traj = refine_trajectory_continuous(
                seam, grasp_tf, dp_res, closed_chain, checker, config=opt_cfg
            )
            b1, b2 = dp_res.branch1_id, dp_res.branch2_id
        weld_items.append((seam, w_traj, b1, b2))

    # Assemble complete cycle segments: approach -> weld -> retract -> [unwind] -> [transition ...].
    segments: list[DualTrajectory] = []
    q_prev_end: np.ndarray | None = None
    prev_b1 = 0
    prev_b2 = 0

    for idx, (seam, w_traj, b1, b2) in enumerate(weld_items):
        if w_traj.q_traj_rad.shape[0] < 2:
            segments.append(w_traj)
            continue

        q_w_start = w_traj.q_traj_rad[0]
        q_w_end = w_traj.q_traj_rad[-1]
        q_app = _find_retracted_pose(q_w_start, closed_chain, checker, b2)
        q_ret = _find_retracted_pose(q_w_end, closed_chain, checker, b2)

        if q_prev_end is not None:
            segments.append(
                _safe_transition_segment(
                    "transition",
                    f"{seams[idx - 1].seam_id}_to_{seam.seam_id}",
                    q_prev_end,
                    q_app,
                    grasp_tf,
                    closed_chain,
                    checker,
                    prev_b1,
                    prev_b2,
                    seed=seed + 100 + idx,
                )
            )

        if float(np.max(np.abs(q_w_start - q_app))) > 1e-6:
            segments.append(
                _safe_transition_segment(
                    "approach",
                    seam.seam_id,
                    q_app,
                    q_w_start,
                    grasp_tf,
                    closed_chain,
                    checker,
                    b1,
                    b2,
                    seed=seed + 10 * idx,
                )
            )

        segments.append(w_traj)

        if float(np.max(np.abs(q_ret - q_w_end))) > 1e-6:
            segments.append(
                _safe_transition_segment(
                    "retract",
                    seam.seam_id,
                    q_w_end,
                    q_ret,
                    grasp_tf,
                    closed_chain,
                    checker,
                    b1,
                    b2,
                    seed=seed + 10 * idx + 1,
                )
            )

        q_after = q_ret
        # Post-weld safe unwind returning ROB_1 J4/J6 back to initial range after 360 deg winding or large drift.
        if seam.closed and (
            w_traj.winding_k1 != 0
            or abs(float(w_traj.q_traj_rad[-1, 5] - w_traj.q_traj_rad[0, 5])) > 0.75 * np.pi
        ):
            q1_unwind = q_w_start[:6].copy()
            q2_unwind = _find_safe_unwind_q2(q1_unwind, q_ret[6:], closed_chain, checker, b2)
            q_unwind_goal = np.concatenate([q1_unwind, q2_unwind])
            segments.append(
                _safe_transition_segment(
                    "unwind",
                    seam.seam_id,
                    q_ret,
                    q_unwind_goal,
                    grasp_tf,
                    closed_chain,
                    checker,
                    b1,
                    b2,
                    seed=seed + 10 * idx + 2,
                )
            )
            q_after = q_unwind_goal

        q_prev_end = q_after
        prev_b1, prev_b2 = b1, b2

    return segments
