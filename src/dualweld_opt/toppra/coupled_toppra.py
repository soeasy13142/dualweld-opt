"""Deterministic 12-DOF coupled TOPP-RA solver with bottleneck attribution.

Formulation
-----------
Given a geometric joint-space path ``q(s) in R^12`` parameterized on ``s in [s0, s1]``
(and, for ``segment_type == "weld"``, the corresponding seam curve ``p_seam(s) in R^3``),
the solver finds the time-optimal squared pseudo-velocity profile ``u(s) = s_dot(s)^2 >= 0``
subject to:

- 12-axis velocity limits: ``|q'_k(s)| * sqrt(u) <= v_max[k]``
- Relative laser TCP speed cap (weld segments only): ``||p'_seam(s)|| * sqrt(u) <= v_weld``
- 12-axis acceleration limits: ``|q'_k(s) * s_ddot + q''_k(s) * u| <= a_max[k]``
- Boundary rest conditions: ``u(s0) = 0``, ``u(s1) = 0``

Algorithm (Exact Controllability-Set Backward + Greedy Forward Pass)
--------------------------------------------------------------------
1. Build C2 cubic splines for ``q(s)`` (linear-detrended periodic spline when ``closed``
   and wrap-smooth, otherwise ``not-a-knot``; linear for 2-point segments) and subdivide
   coarse intervals so short approaches/transitions get smooth velocity profiles.
2. At every sample, compute exact upper bound ``u_feas[i] <= min(u_vel, u_proc, u_curv)``
   via analytical pairwise intersection of the 12-axis acceleration bounds so that
   ``max_k a_min_k(u) <= min_k a_max_k(u)`` holds strictly (eliminating empty acceleration
   intervals at extreme curvature spikes without NaNs or negative ``u``).
3. Backward pass (Fourier-Motzkin projection of 2-variable linear inequalities): compute
   exact controllable upper envelope ``u_ctrl[i]`` such that there exists ``u_{i+1}`` in
   ``[0, u_ctrl[i+1]]`` satisfying all 12-axis acceleration bounds at ``s_i``, midpoint
   ``s_{i+1/2}``, and ``s_{i+1}``. Because ``(u_i, u_{i+1}) = (0, 0)`` is always feasible,
   the controllable set is guaranteed to be a non-empty closed interval ``[0, u_ctrl[i]]``.
4. Forward pass from ``u[0] = 0``: greedily choose the largest feasible ``u[i+1]`` in
   ``[0, u_ctrl[i+1]]`` satisfying all 12-axis interval inequalities.
5. Integrate exact piecewise-linear-``u`` segment times
   ``dt_i = 2 * ds_i / (sqrt(u_i) + sqrt(u_{i+1}))`` and attribute the tightest active
   constraint at every node.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline

from dualweld_opt.models import CellConfig, DualTrajectory, ToppResult

_TWO_PI = 2.0 * math.pi
_DEFAULT_MAX_DS_FRAC = 0.01
_MIN_RESAMPLED_PTS = 81
_VEL_EPS = 1e-12
_CURV_EPS = 1e-12
_ZERO_MOTION_EPS = 1e-12
_BACKWARD_SAFETY_SHRINK = 1e-7
_CONST_SPEED_RETENTION_RATIO = 0.95
_CLOSURE_TOL_RAD = 1e-2
_CLOSURE_TOL_MM = 1e-2
_SLOPE_MATCH_RATIO = 0.5
_MAX_U_FALLBACK = 1e12

_AXIS_VEL_LABELS: tuple[str, ...] = tuple(
    [f"ROB1_J{j}_Vel" for j in range(1, 7)] + [f"ROB2_J{j}_Vel" for j in range(1, 7)]
)
_AXIS_ACC_LABELS: tuple[str, ...] = tuple(
    [f"ROB1_J{j}_Acc" for j in range(1, 7)] + [f"ROB2_J{j}_Acc" for j in range(1, 7)]
)


def _build_eval_grid(s_in: np.ndarray) -> np.ndarray:
    """Keep all original waypoints while subdividing coarse intervals for smooth integration."""
    span = float(s_in[-1] - s_in[0])
    if span <= 0.0:
        raise ValueError("s_grid must span a strictly positive interval")

    diffs = np.diff(s_in)
    max_ds = span * _DEFAULT_MAX_DS_FRAC
    if s_in.shape[0] >= _MIN_RESAMPLED_PTS and float(np.max(diffs)) <= max_ds * 1.5:
        return s_in.copy()

    pieces: list[np.ndarray] = []
    for i in range(s_in.shape[0] - 1):
        n_sub = max(1, int(math.ceil(float(diffs[i]) / max_ds)))
        seg = np.linspace(float(s_in[i]), float(s_in[i + 1]), n_sub + 1, endpoint=True)
        pieces.append(seg[:-1] if i < s_in.shape[0] - 2 else seg)
    return np.concatenate(pieces)


def _should_use_periodic_joint_spline(s_in: np.ndarray, q_in: np.ndarray, closed: bool) -> bool:
    """Use linear-detrended periodic spline only when closure and endpoint slopes match cleanly."""
    if not closed or s_in.shape[0] < 5:
        return False
    delta = q_in[-1] - q_in[0]
    winding = np.round(delta / _TWO_PI)
    residual = delta - winding * _TWO_PI
    if float(np.max(np.abs(residual))) > _CLOSURE_TOL_RAD:
        return False

    span = float(s_in[-1] - s_in[0])
    q_det = q_in - ((s_in - s_in[0]) / span)[:, None] * delta[None, :]
    d_start = (q_det[1] - q_det[0]) / max(float(s_in[1] - s_in[0]), 1e-12)
    d_end = (q_det[-1] - q_det[-2]) / max(float(s_in[-1] - s_in[-2]), 1e-12)
    denom = max(float(np.linalg.norm(d_start)), float(np.linalg.norm(d_end)), 1e-6)
    return float(np.linalg.norm(d_end - d_start)) <= _SLOPE_MATCH_RATIO * denom


def _evaluate_joint_derivatives(
    s_in: np.ndarray,
    q_in: np.ndarray,
    s_eval: np.ndarray,
    s_mid: np.ndarray,
    *,
    closed: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact spline first/second derivatives ``q'`` and ``q''`` at nodes and midpoints."""
    n = s_in.shape[0]
    if n == 2:
        slope = (q_in[1] - q_in[0]) / float(s_in[1] - s_in[0])
        qp = np.broadcast_to(slope[None, :], (s_eval.shape[0], q_in.shape[1])).copy()
        qpp = np.zeros_like(qp)
        qp_m = np.broadcast_to(slope[None, :], (s_mid.shape[0], q_in.shape[1])).copy()
        qpp_m = np.zeros_like(qp_m)
        return qp, qpp, qp_m, qpp_m

    if n == 3:
        cs = CubicSpline(s_in, q_in, axis=0, bc_type="natural")
        return cs(s_eval, 1), cs(s_eval, 2), cs(s_mid, 1), cs(s_mid, 2)

    if _should_use_periodic_joint_spline(s_in, q_in, closed):
        span = float(s_in[-1] - s_in[0])
        delta = q_in[-1] - q_in[0]
        slope_lin = delta / span
        q_det = q_in - ((s_in - s_in[0]) / span)[:, None] * delta[None, :]
        q_det[-1] = q_det[0]  # Exact floating-point closure required by scipy periodic spline.
        cs = CubicSpline(s_in, q_det, axis=0, bc_type="periodic")
        return (
            cs(s_eval, 1) + slope_lin[None, :],
            cs(s_eval, 2),
            cs(s_mid, 1) + slope_lin[None, :],
            cs(s_mid, 2),
        )

    cs = CubicSpline(s_in, q_in, axis=0, bc_type="not-a-knot")
    return cs(s_eval, 1), cs(s_eval, 2), cs(s_mid, 1), cs(s_mid, 2)


def _evaluate_seam_curve(
    s_in: np.ndarray,
    pts_in: np.ndarray,
    s_eval: np.ndarray,
    *,
    closed: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate resampled seam coordinates (mm) and ``||p'_seam(s)||`` (mm per unit ``s``)."""
    n = s_in.shape[0]
    if n == 2:
        slope = (pts_in[1] - pts_in[0]) / float(s_in[1] - s_in[0])
        t = ((s_eval - s_in[0]) / float(s_in[1] - s_in[0]))[:, None]
        p_eval = pts_in[0][None, :] + t * (pts_in[1] - pts_in[0])[None, :]
        dp_ds = np.full(s_eval.shape[0], float(np.linalg.norm(slope)), dtype=np.float64)
        return p_eval, dp_ds

    if n == 3:
        cs = CubicSpline(s_in, pts_in, axis=0, bc_type="natural")
    elif closed and n >= 5 and float(np.linalg.norm(pts_in[-1] - pts_in[0])) <= _CLOSURE_TOL_MM:
        pts_per = pts_in.copy()
        pts_per[-1] = pts_per[0]
        d_start = (pts_per[1] - pts_per[0]) / max(float(s_in[1] - s_in[0]), 1e-12)
        d_end = (pts_per[-1] - pts_per[-2]) / max(float(s_in[-1] - s_in[-2]), 1e-12)
        denom = max(float(np.linalg.norm(d_start)), float(np.linalg.norm(d_end)), 1e-6)
        if float(np.linalg.norm(d_end - d_start)) <= _SLOPE_MATCH_RATIO * denom:
            cs = CubicSpline(s_in, pts_per, axis=0, bc_type="periodic")
        else:
            cs = CubicSpline(s_in, pts_in, axis=0, bc_type="not-a-knot")
    else:
        cs = CubicSpline(s_in, pts_in, axis=0, bc_type="not-a-knot")

    p_eval = cs(s_eval)
    dp_ds = np.linalg.norm(cs(s_eval, 1), axis=1)
    return p_eval, dp_ds


def _compute_pointwise_u_feasible(
    qp: np.ndarray,
    qpp: np.ndarray,
    dp_ds: np.ndarray | None,
    v_max_rad: np.ndarray,
    a_max_rad: np.ndarray,
    v_weld_target: float | None,
) -> np.ndarray:
    """Compute exact maximum ``u >= 0`` at each node with non-empty 12-axis acceleration bounds.

    Solves analytically across all joints ``k``:
    - Velocity bound: ``|q'_k| * sqrt(u) <= v_max[k]``
    - Process speed bound (weld only): ``||p'_seam|| * sqrt(u) <= v_weld_target``
    - Curvature bound when ``|q'_k| <= eps``: ``|q''_k| * u <= a_max[k]``
    - Pairwise acceleration consistency when ``|q'_j|, |q'_k| > eps``:
      ``max_j (-q''_j/q'_j * u - a_max[j]/|q'_j|) <= min_k (-q''_k/q'_k * u + a_max[k]/|q'_k|)``
    """
    n_pts = qp.shape[0]
    u_feas = np.full(n_pts, _MAX_U_FALLBACK, dtype=np.float64)

    # 12-axis joint velocity envelope.
    abs_qp = np.abs(qp)
    vel_active = abs_qp > _VEL_EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        u_vel_all = np.where(vel_active, (v_max_rad[None, :] / abs_qp) ** 2, _MAX_U_FALLBACK)
    u_feas = np.minimum(u_feas, np.min(u_vel_all, axis=1))

    # Optional relative laser TCP weld speed envelope.
    if dp_ds is not None and v_weld_target is not None:
        proc_active = dp_ds > _VEL_EPS
        with np.errstate(divide="ignore", invalid="ignore"):
            u_proc = np.where(proc_active, (v_weld_target / dp_ds) ** 2, _MAX_U_FALLBACK)
        u_feas = np.minimum(u_feas, u_proc)

    # Curvature-only bound on joints with near-zero path slope q'_k.
    abs_qpp = np.abs(qpp)
    curv_only = (~vel_active) & (abs_qpp > _CURV_EPS)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_curv_all = np.where(curv_only, a_max_rad[None, :] / abs_qpp, _MAX_U_FALLBACK)
    u_feas = np.minimum(u_feas, np.min(u_curv_all, axis=1))

    # Exact pairwise linear inequality intersection across active joints (Review Focus #4).
    for i in range(n_pts):
        act = vel_active[i]
        if int(np.count_nonzero(act)) < 2:
            continue
        qp_a = qp[i, act]
        qpp_a = qpp[i, act]
        a_a = a_max_rad[act]
        alpha = -qpp_a / qp_a
        beta = a_a / np.abs(qp_a)
        # Require (alpha_j - alpha_k) * u <= beta_j + beta_k for all active pairs (j, k).
        diff_alpha = alpha[:, None] - alpha[None, :]
        sum_beta = beta[:, None] + beta[None, :]
        pos = diff_alpha > 1e-12
        if np.any(pos):
            u_pair = float(np.min(sum_beta[pos] / diff_alpha[pos]))
            if u_pair < u_feas[i]:
                u_feas[i] = max(0.0, u_pair)

    return np.maximum(np.nan_to_num(u_feas, nan=0.0, posinf=_MAX_U_FALLBACK, neginf=0.0), 0.0)


def _interval_inequalities_normalized(
    qp0: np.ndarray,
    qpp0: np.ndarray,
    qpm: np.ndarray,
    qppm: np.ndarray,
    qp1: np.ndarray,
    qpp1: np.ndarray,
    ds: float,
    a_max_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 36 normalized linear constraints ``|p_n[r] * u_i + q_n[r] * u_{i+1}| <= 1.0``.

    Enforces all 12 joint acceleration bounds at ``s_i``, midpoint ``s_{i+1/2}``
    (with ``u_mid = 0.5 * (u_i + u_{i+1})``), and ``s_{i+1}`` using exact constant
    pseudo-acceleration ``c_i = (u_{i+1} - u_i) / (2 * ds)``.
    """
    inv_2ds = 1.0 / (2.0 * ds)
    inv_a = 1.0 / a_max_rad

    p0 = (-qp0 * inv_2ds + qpp0) * inv_a
    q0 = (qp0 * inv_2ds) * inv_a

    pm = (-qpm * inv_2ds + 0.5 * qppm) * inv_a
    qm = (qpm * inv_2ds + 0.5 * qppm) * inv_a

    p1 = (-qp1 * inv_2ds) * inv_a
    q1 = (qp1 * inv_2ds + qpp1) * inv_a

    return np.concatenate((p0, pm, p1)), np.concatenate((q0, qm, q1))


def _backward_controllable_u(
    u_feas: np.ndarray,
    qp: np.ndarray,
    qpp: np.ndarray,
    qp_mid: np.ndarray,
    qpp_mid: np.ndarray,
    ds: np.ndarray,
    a_max_rad: np.ndarray,
) -> np.ndarray:
    """Compute exact controllable upper envelope ``u_ctrl`` with ``u_ctrl[-1] = 0.0``."""
    n = u_feas.shape[0]
    u_ctrl = np.zeros(n, dtype=np.float64)
    a_safe = a_max_rad * (1.0 - _BACKWARD_SAFETY_SHRINK)

    for i in range(n - 2, -1, -1):
        u_i_cap = float(u_feas[i])
        u_next_cap = float(u_ctrl[i + 1])
        if u_i_cap <= 0.0:
            u_ctrl[i] = 0.0
            continue

        p_n, q_n = _interval_inequalities_normalized(
            qp[i],
            qpp[i],
            qp_mid[i],
            qpp_mid[i],
            qp[i + 1],
            qpp[i + 1],
            float(ds[i]),
            a_safe,
        )
        abs_q = np.abs(q_n)
        abs_p = np.abs(p_n)

        q_tol = 1e-12 / max(u_next_cap, 1.0)
        p_tol = 1e-12 / max(u_i_cap, 1.0)

        # Rows independent of u_{i+1} directly tighten u_i.
        direct = (abs_q <= q_tol) & (abs_p > p_tol)
        if np.any(direct):
            u_i_cap = min(u_i_cap, float(np.min(1.0 / abs_p[direct])))

        # Rows depending on u_{i+1}: alpha * u_i - beta <= u_{i+1} <= alpha * u_i + beta.
        act = abs_q > q_tol
        if np.any(act):
            alpha_act = -p_n[act] / q_n[act]
            beta_act = 1.0 / abs_q[act]

            m = alpha_act.shape[0]
            alpha_lo = np.empty(m + 1, dtype=np.float64)
            beta_lo = np.empty(m + 1, dtype=np.float64)
            alpha_hi = np.empty(m + 1, dtype=np.float64)
            beta_hi = np.empty(m + 1, dtype=np.float64)

            alpha_lo[0] = 0.0
            beta_lo[0] = 0.0
            alpha_lo[1:] = alpha_act
            beta_lo[1:] = -beta_act

            alpha_hi[0] = 0.0
            beta_hi[0] = u_next_cap
            alpha_hi[1:] = alpha_act
            beta_hi[1:] = beta_act

            # Fourier-Motzkin projection eliminating u_{i+1}:
            # (alpha_lo[l] - alpha_hi[h]) * u_i <= beta_hi[h] - beta_lo[l].
            diff_a = alpha_lo[:, None] - alpha_hi[None, :]
            diff_b = beta_hi[None, :] - beta_lo[:, None]
            pos = diff_a > 1e-12
            if np.any(pos):
                u_proj = float(np.min(np.maximum(diff_b[pos], 0.0) / diff_a[pos]))
                if u_proj < u_i_cap:
                    u_i_cap = u_proj

        u_ctrl[i] = max(0.0, u_i_cap)

    return u_ctrl


def _forward_optimal_u(
    u_ctrl: np.ndarray,
    qp: np.ndarray,
    qpp: np.ndarray,
    qp_mid: np.ndarray,
    qpp_mid: np.ndarray,
    ds: np.ndarray,
    a_max_rad: np.ndarray,
) -> np.ndarray:
    """Greedily integrate maximum feasible ``u[i+1] in [0, u_ctrl[i+1]]`` from ``u[0] = 0.0``."""
    n = u_ctrl.shape[0]
    u = np.zeros(n, dtype=np.float64)

    for i in range(n - 1):
        u_i = float(u[i])
        u_lo = 0.0
        u_hi = float(u_ctrl[i + 1])
        if u_hi <= 0.0:
            u[i + 1] = 0.0
            continue

        p_n, q_n = _interval_inequalities_normalized(
            qp[i],
            qpp[i],
            qp_mid[i],
            qpp_mid[i],
            qp[i + 1],
            qpp[i + 1],
            float(ds[i]),
            a_max_rad,
        )
        abs_q = np.abs(q_n)
        q_tol = 1e-12 / max(u_hi, 1.0)
        act = abs_q > q_tol
        if np.any(act):
            center = -(p_n[act] * u_i) / q_n[act]
            half_w = 1.0 / abs_q[act]
            u_lo = max(u_lo, float(np.max(center - half_w)))
            u_hi = min(u_hi, float(np.min(center + half_w)))

        if u_lo <= u_hi:
            u[i + 1] = float(np.clip(u_hi, 0.0, u_ctrl[i + 1]))
        else:
            # Tiny floating-point rounding fallback at extreme curvature spikes.
            u[i + 1] = float(np.clip(0.5 * (u_lo + u_hi), 0.0, u_ctrl[i + 1]))

    u[-1] = 0.0
    return u


def _attribute_bottlenecks(
    q_vel_rad_s: np.ndarray,
    q_acc_rad_s2: np.ndarray,
    rel_tcp_speed_mm_s: np.ndarray,
    v_max_rad: np.ndarray,
    a_max_rad: np.ndarray,
    v_weld_target: float | None,
) -> list[str]:
    """Return the tightest normalized-utilization constraint label at every sample."""
    util_vel = np.abs(q_vel_rad_s) / v_max_rad[None, :]
    util_acc = np.abs(q_acc_rad_s2) / a_max_rad[None, :]

    if v_weld_target is not None:
        util_laser = (rel_tcp_speed_mm_s / v_weld_target)[:, None]
        all_utils = np.hstack((util_laser, util_vel, util_acc))
        label_table = ("Laser_ConstSpeed", *_AXIS_VEL_LABELS, *_AXIS_ACC_LABELS)
    else:
        all_utils = np.hstack((util_vel, util_acc))
        label_table = (*_AXIS_VEL_LABELS, *_AXIS_ACC_LABELS)

    best_idx = np.argmax(all_utils, axis=1)
    return [label_table[int(idx)] for idx in best_idx]


def solve_coupled_toppra(
    traj: DualTrajectory,
    cfg: CellConfig,
    *,
    weld_speed_mm_s: float | None = None,
    conservative_scale: float = 1.0,
) -> ToppResult:
    """Solve 12-DOF coupled time-optimal path parameterization for one trajectory segment.

    Args:
        traj: Input 12-DOF dual-arm trajectory segment.
        cfg: Workcell configuration carrying 12-axis velocity/acceleration limits and default
            laser weld speed.
        weld_speed_mm_s: Optional nominal relative laser seam speed (mm/s). Ignored for
            non-weld segments (``approach``, ``retract``, ``transition``, ``unwind``). When
            omitted on a ``weld`` segment, defaults to ``cfg.process.weld_speed_mm_s``.
        conservative_scale: Positive multiplicative scaling factor applied to all 12-axis
            velocity and acceleration limits (and active weld speed target). Use ``< 1.0``
            for conservative baseline comparisons (e.g., ``0.6``).

    Returns:
        ``ToppResult`` containing resampled ``s_grid``, strictly increasing ``t_grid``,
        phase-plane states, 12-axis velocities/accelerations, relative TCP speed, per-sample
        bottleneck attribution labels, constant-speed retention percentage, and total time.
    """
    if not math.isfinite(conservative_scale) or conservative_scale <= 0.0:
        raise ValueError(f"conservative_scale must be finite and > 0, got {conservative_scale}")
    if weld_speed_mm_s is not None and (not math.isfinite(weld_speed_mm_s) or weld_speed_mm_s <= 0.0):
        raise ValueError(f"weld_speed_mm_s must be finite and > 0, got {weld_speed_mm_s}")

    s_in = np.asarray(traj.s_grid, dtype=np.float64)
    q_in = np.asarray(traj.q_traj_rad, dtype=np.float64)
    if s_in.ndim != 1 or s_in.shape[0] < 2 or not np.all(np.isfinite(s_in)):
        raise ValueError("traj.s_grid must be a finite 1D array with at least 2 points")
    if np.any(np.diff(s_in) <= 0.0):
        raise ValueError("traj.s_grid must be strictly increasing")
    if q_in.ndim != 2 or q_in.shape != (s_in.shape[0], 12) or not np.all(np.isfinite(q_in)):
        raise ValueError(f"traj.q_traj_rad must have finite shape ({s_in.shape[0]}, 12), got {q_in.shape}")

    if traj.segment_type == "weld" and traj.seam_points_part_mm is None:
        raise ValueError("weld segment requires seam_points_part_mm to enforce laser weld speed cap")
    is_weld = traj.segment_type == "weld"
    v_weld_target: float | None = None
    pts_in: np.ndarray | None = None
    if is_weld:
        pts_in = np.asarray(traj.seam_points_part_mm, dtype=np.float64)
        if pts_in.shape != (s_in.shape[0], 3) or not np.all(np.isfinite(pts_in)):
            raise ValueError(
                f"traj.seam_points_part_mm must have finite shape ({s_in.shape[0]}, 3), got {pts_in.shape}"
            )
        base_speed = cfg.process.weld_speed_mm_s if weld_speed_mm_s is None else float(weld_speed_mm_s)
        v_weld_target = base_speed * conservative_scale

    v_max_rad = (
        np.deg2rad(
            np.asarray([*cfg.rob1.vel_limit_deg_s, *cfg.rob2.vel_limit_deg_s], dtype=np.float64)
        )
        * conservative_scale
    )
    a_max_rad = (
        np.deg2rad(
            np.asarray([*cfg.rob1.acc_limit_deg_s2, *cfg.rob2.acc_limit_deg_s2], dtype=np.float64)
        )
        * conservative_scale
    )

    s_eval = _build_eval_grid(s_in)
    ds = np.diff(s_eval)
    s_mid = 0.5 * (s_eval[:-1] + s_eval[1:])

    qp, qpp, qp_mid, qpp_mid = _evaluate_joint_derivatives(
        s_in, q_in, s_eval, s_mid, closed=traj.closed
    )

    p_eval: np.ndarray | None = None
    dp_ds: np.ndarray | None = None
    if is_weld and pts_in is not None:
        p_eval, dp_ds = _evaluate_seam_curve(s_in, pts_in, s_eval, closed=traj.closed)

    # Degenerate zero-motion trajectory guard.
    max_motion = float(np.max(np.abs(qp)))
    max_seam_motion = 0.0 if dp_ds is None else float(np.max(dp_ds))
    if max_motion <= _ZERO_MOTION_EPS and max_seam_motion <= _ZERO_MOTION_EPS:
        n = s_eval.shape[0]
        zeros_1d = np.zeros(n, dtype=np.float64)
        zeros_2d = np.zeros((n, 12), dtype=np.float64)
        return ToppResult(
            segment_type=traj.segment_type,
            seam_id=traj.seam_id,
            s_grid=s_eval,
            t_grid=zeros_1d,
            s_dot=zeros_1d.copy(),
            s_ddot=zeros_1d.copy(),
            q_vel_rad_s=zeros_2d,
            q_acc_rad_s2=zeros_2d.copy(),
            rel_tcp_speed_mm_s=zeros_1d.copy(),
            bottleneck_labels=_attribute_bottlenecks(
                zeros_2d, zeros_2d, zeros_1d, v_max_rad, a_max_rad, v_weld_target
            ),
            const_speed_retention_pct=0.0,
            total_time_s=0.0,
            target_weld_speed_mm_s=v_weld_target,
        )

    u_feas = _compute_pointwise_u_feasible(qp, qpp, dp_ds, v_max_rad, a_max_rad, v_weld_target)
    u_ctrl = _backward_controllable_u(u_feas, qp, qpp, qp_mid, qpp_mid, ds, a_max_rad)
    u = _forward_optimal_u(u_ctrl, qp, qpp, qp_mid, qpp_mid, ds, a_max_rad)

    s_dot = np.sqrt(np.maximum(u, 0.0))
    # Right-continuous piecewise-constant pseudo-acceleration matches u_{i+1} = u_i + 2 ds_i c_i
    # exactly (preserving true active Acc peaks at bang-bang switch points).
    c_seg = np.diff(u) / (2.0 * ds)
    s_ddot = np.empty_like(s_eval)
    s_ddot[:-1] = c_seg
    s_ddot[-1] = c_seg[-1]

    # Exact time integration for piecewise-linear u(s).
    v_sum = s_dot[:-1] + s_dot[1:]
    dt = np.zeros_like(ds)
    moving = v_sum > 0.0
    dt[moving] = (2.0 * ds[moving]) / v_sum[moving]
    t_grid = np.empty_like(s_eval)
    t_grid[0] = 0.0
    np.cumsum(dt, out=t_grid[1:])
    total_time_s = float(t_grid[-1])

    q_vel_rad_s = qp * s_dot[:, None]
    q_acc_rad_s2 = qp * s_ddot[:, None] + qpp * u[:, None]

    if dp_ds is not None and p_eval is not None and v_weld_target is not None:
        rel_tcp_speed_mm_s = dp_ds * s_dot
        ds_mm = np.linalg.norm(np.diff(p_eval, axis=0), axis=1)
        total_len_mm = float(np.sum(ds_mm))
        if total_len_mm > 0.0:
            v_mid_mm_s = 0.5 * (rel_tcp_speed_mm_s[:-1] + rel_tcp_speed_mm_s[1:])
            kept_len_mm = float(np.sum(ds_mm[v_mid_mm_s >= _CONST_SPEED_RETENTION_RATIO * v_weld_target]))
            const_speed_retention_pct = float(np.clip(100.0 * kept_len_mm / total_len_mm, 0.0, 100.0))
        else:
            const_speed_retention_pct = 0.0
    else:
        rel_tcp_speed_mm_s = np.zeros_like(s_eval)
        const_speed_retention_pct = 0.0

    bottleneck_labels = _attribute_bottlenecks(
        q_vel_rad_s, q_acc_rad_s2, rel_tcp_speed_mm_s, v_max_rad, a_max_rad, v_weld_target
    )

    return ToppResult(
        segment_type=traj.segment_type,
        seam_id=traj.seam_id,
        s_grid=s_eval,
        t_grid=t_grid,
        s_dot=s_dot,
        s_ddot=s_ddot,
        q_vel_rad_s=q_vel_rad_s,
        q_acc_rad_s2=q_acc_rad_s2,
        rel_tcp_speed_mm_s=rel_tcp_speed_mm_s,
        bottleneck_labels=bottleneck_labels,
        const_speed_retention_pct=const_speed_retention_pct,
        total_time_s=total_time_s,
        target_weld_speed_mm_s=v_weld_target,
    )


def solve_full_cycle_toppra(
    segments: list[DualTrajectory],
    cfg: CellConfig,
    *,
    weld_speed_mm_s: float | None = None,
    conservative_scale: float = 1.0,
) -> list[ToppResult]:
    """Run coupled TOPP-RA across all full-cycle segments.

    Applies ``weld_speed_mm_s`` only to ``segment_type == "weld"`` segments; auxiliary
    segments (``approach``, ``retract``, ``transition``, ``unwind``) lift the laser speed
    cap and run pure 12-DOF time-optimal TOPP-RA.
    """
    return [
        solve_coupled_toppra(
            seg,
            cfg,
            weld_speed_mm_s=weld_speed_mm_s if seg.segment_type == "weld" else None,
            conservative_scale=conservative_scale,
        )
        for seg in segments
    ]
