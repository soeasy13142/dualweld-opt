"""Stage I global graph dynamic programming for 12-DOF dual-arm closed chains."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline

from dualweld_opt.collision.primitives import Capsule, capsule_capsule_distance_batch
from dualweld_opt.collision.scene import DualArmCollisionChecker
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import (
    RobotKinematics,
    inv_tf,
    make_tf,
    rot_x,
    rot_y,
    rot_z,
    tool_transform,
)
from dualweld_opt.models import SeamCurve, SeamSample, ToolSpec

_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi
_R_Y_NEG_90 = rot_y(-_HALF_PI)
_LIMIT_TOL_RAD = 1e-9
_REACH_TOL_REL = 1e-9
_SINGULAR_SIN_Q5_TOL = 1e-7

# Scaling vector normalizing 9-D redundancy deltas for DP edge costs and regularization.
REDUNDANCY_SCALE = np.array([150.0, 150.0, 150.0, 0.5, 0.5, 0.25, 0.25, 0.1, 0.1], dtype=np.float64)


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % _TWO_PI - math.pi


def _wrap_pi_arr(angle_rad: np.ndarray) -> np.ndarray:
    return (angle_rad + math.pi) % _TWO_PI - math.pi


def _unit_vec(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if math.isfinite(norm) and norm > 1e-12:
        return vec / norm
    fb_norm = float(np.linalg.norm(fallback))
    if math.isfinite(fb_norm) and fb_norm > 1e-12:
        return fallback / fb_norm
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _fit_joint_to_limits(
    q_val: float,
    lo: float,
    hi: float,
    target: float,
) -> tuple[float, bool]:
    k_min = math.ceil((lo - _LIMIT_TOL_RAD - q_val) / _TWO_PI)
    k_max = math.floor((hi + _LIMIT_TOL_RAD - q_val) / _TWO_PI)
    if k_min <= k_max:
        k_pref = round((target - q_val) / _TWO_PI)
        k_best = min(max(k_pref, k_min), k_max)
        return float(np.clip(q_val + k_best * _TWO_PI, lo, hi)), True
    return _wrap_pi(q_val), False


def _optimal_winding_shift(q_col: np.ndarray, lo: float, hi: float) -> tuple[int, float]:
    """Return integer turn shift ``k`` maximizing symmetric joint margin inside ``[lo, hi]``."""
    q_min = float(np.min(q_col))
    q_max = float(np.max(q_col))
    k_min = math.ceil((lo - q_min) / _TWO_PI) - 1
    k_max = math.floor((hi - q_max) / _TWO_PI) + 1
    best_k = 0
    best_margin = -math.inf
    for k in range(k_min, k_max + 1):
        shift = k * _TWO_PI
        margin = min((q_min + shift) - lo, hi - (q_max + shift))
        if margin > best_margin:
            best_margin = margin
            best_k = k
    return best_k, best_margin


def _center_closed_q1_trajectory(
    q1_traj: np.ndarray,
    lo1: np.ndarray,
    hi1: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Shift multi-turn joints J4/J6 by integer 2*pi turns to maximize limit margin."""
    out = q1_traj.copy()
    for j in (3, 5):
        k_shift, margin = _optimal_winding_shift(out[:, j], float(lo1[j]), float(hi1[j]))
        out[:, j] += k_shift * _TWO_PI
        if margin < -_LIMIT_TOL_RAD:
            return out, False
    return out, True


class ContinuousSeam:
    """C2 spline interpolator over a SeamCurve supporting cyclic start-index shifts."""

    def __init__(self, seam: SeamCurve, start_index: int = 0) -> None:
        self.seam = seam
        self.closed = seam.closed
        n = len(seam.samples)
        if n < 4:
            raise ValueError(f"SeamCurve requires >= 4 samples, got {n}")
        if self.closed:
            self.start_index = int(start_index) % n
            idx = (np.arange(n) + self.start_index) % n
            pts = seam.points_mm[idx]
            tan = seam.tangents[idx]
            nrm = seam.pool_normals[idx]
            dih = seam.dihedrals_rad[idx]
            crv = seam.curvatures_inv_mm[idx]

            # Build normalized arc parameter [0, 1] matching rotated cyclic spacing.
            ds = np.linalg.norm(np.vstack([np.diff(pts, axis=0), pts[:1] - pts[-1:]]), axis=1)
            s_ext = np.zeros(n + 1, dtype=np.float64)
            s_ext[1:] = np.cumsum(ds)
            total = float(s_ext[-1])
            if total <= 1e-9:
                raise ValueError("Closed seam arc length must be positive")
            s_ext /= total

            self._sp_pos = make_interp_spline(s_ext, np.vstack([pts, pts[:1]]), k=3, bc_type="periodic")
            self._sp_tan = make_interp_spline(s_ext, np.vstack([tan, tan[:1]]), k=3, bc_type="periodic")
            self._sp_nrm = make_interp_spline(s_ext, np.vstack([nrm, nrm[:1]]), k=3, bc_type="periodic")
            self._sp_dih = make_interp_spline(s_ext, np.append(dih, dih[0]), k=3, bc_type="periodic")
            self._sp_crv = make_interp_spline(s_ext, np.append(crv, crv[0]), k=3, bc_type="periodic")
        else:
            self.start_index = 0
            s_grid = np.array([s.s_norm for s in seam.samples], dtype=np.float64)
            self._sp_pos = make_interp_spline(s_grid, seam.points_mm, k=3, bc_type="not-a-knot")
            self._sp_tan = make_interp_spline(s_grid, seam.tangents, k=3, bc_type="not-a-knot")
            self._sp_nrm = make_interp_spline(s_grid, seam.pool_normals, k=3, bc_type="not-a-knot")
            self._sp_dih = make_interp_spline(s_grid, seam.dihedrals_rad, k=3, bc_type="not-a-knot")
            self._sp_crv = make_interp_spline(s_grid, seam.curvatures_inv_mm, k=3, bc_type="not-a-knot")

        # Anchor fallback normal for degenerate orthogonalizations.
        self._fb_tan = seam.tangents[self.start_index]
        self._fb_nrm = seam.pool_normals[self.start_index]

    def sample_at(self, s_norm: float) -> SeamSample:
        """Evaluate an exact right-handed orthonormal SeamSample at ``s_norm in [0, 1]``."""
        s = float(np.clip(s_norm, 0.0, 1.0))
        if self.closed and math.isclose(s, 1.0, abs_tol=1e-12):
            s = 0.0
        pos = np.asarray(self._sp_pos(s), dtype=np.float64)
        tan = _unit_vec(np.asarray(self._sp_tan(s), dtype=np.float64), self._fb_tan)
        nrm_raw = np.asarray(self._sp_nrm(s), dtype=np.float64)
        nrm_proj = nrm_raw - float(np.dot(nrm_raw, tan)) * tan
        nrm = _unit_vec(nrm_proj, self._fb_nrm)
        binorm = _unit_vec(np.cross(nrm, tan), np.array([0.0, 1.0, 0.0], dtype=np.float64))
        nrm = _unit_vec(np.cross(tan, binorm), nrm)
        return SeamSample(
            s_mm=float(s_norm) * self.seam.total_length_mm,
            s_norm=float(np.clip(s_norm, 0.0, 1.0)),
            pos_mm=pos,
            tangent=tan,
            binormal=binorm,
            pool_normal=nrm,
            dihedral_rad=float(self._sp_dih(s)),
            curvature_inv_mm=max(0.0, float(self._sp_crv(s))),
        )

    def sample_grid(self, s_grid: np.ndarray) -> list[SeamSample]:
        return [self.sample_at(float(s)) for s in s_grid]


class FastRobotIK:
    """Zero-SVD analytical single-branch Pieper IK matching RobotKinematics exactly."""

    def __init__(self, rob: RobotKinematics, tool: ToolSpec) -> None:
        self.rob = rob
        self.tool = tool
        self.d1 = rob.d1
        self.a1 = rob.a1
        self.a2 = rob.a2
        self.a3 = rob.a3
        self.d4 = rob.d4
        self.d6 = rob.d6
        self._l34 = math.hypot(self.d4, self.a3)
        self._phi34 = math.atan2(self.a3, self.d4)

        self.lo = np.deg2rad(np.asarray(rob.spec.joint_lower_deg, dtype=np.float64))
        self.hi = np.deg2rad(np.asarray(rob.spec.joint_upper_deg, dtype=np.float64))
        self._signs = np.asarray(rob.spec.joint_sign_override, dtype=np.float64)
        self._offsets = np.deg2rad(np.asarray(rob.spec.joint_offset_deg, dtype=np.float64))

        base_pos = np.asarray(rob.base.pos_mm, dtype=np.float64)
        self._t_world_base = make_tf(rot_z(math.radians(rob.base.rz_deg)), base_pos)
        self._t_base_world = inv_tf(self._t_world_base)
        self._t_tcp_flange = inv_tf(tool_transform(tool))

    def _to_ctrl(self, q_kin: np.ndarray) -> np.ndarray:
        return self._signs * (q_kin - self._offsets)

    def _to_kin(self, q_ctrl: np.ndarray) -> np.ndarray:
        return self._signs * q_ctrl + self._offsets

    def solve_branch(
        self,
        target_tcp: np.ndarray,
        branch_id: int,
        *,
        ref_q: np.ndarray | None = None,
        require_continuous_unwrap: bool = True,
    ) -> tuple[np.ndarray | None, bool, float]:
        """Solve one Pieper IK branch ``branch_id in 0..7``.

        Returns ``(q_rad, in_limits_and_continuous, abs_q5_deg)``.
        When ``target_tcp`` is unreachable, returns ``(None, False, 0.0)``.
        """
        branch_s = (branch_id >> 2) & 1
        branch_e = (branch_id >> 1) & 1
        branch_w = branch_id & 1

        t_0_flange = (self._t_base_world @ target_tcp) @ self._t_tcp_flange
        p_f = t_0_flange[:3, 3]
        r_f = t_0_flange[:3, :3]
        r_0_6p = r_f @ _R_Y_NEG_90
        p_w = p_f - self.d6 * r_f[:, 2]
        wx, wy, wz = float(p_w[0]), float(p_w[1]), float(p_w[2])

        if math.hypot(wx, wy) < 1e-9:
            q1 = 0.0 if branch_s == 0 else math.pi
        else:
            q1_front = math.atan2(wy, wx)
            q1 = q1_front if branch_s == 0 else _wrap_pi(q1_front + math.pi)

        r_w = wx * math.cos(q1) + wy * math.sin(q1)
        x_eff = r_w - self.a1
        z_eff = wz - self.d1
        d_sq = x_eff * x_eff + z_eff * z_eff

        denom = 2.0 * self.a2 * self._l34
        sin_t3 = (self.a2 * self.a2 + self._l34 * self._l34 - d_sq) / denom
        if abs(sin_t3) > 1.0 + _REACH_TOL_REL:
            return None, False, 0.0
        sin_t3 = float(np.clip(sin_t3, -1.0, 1.0))
        cos_mag = math.sqrt(max(0.0, 1.0 - sin_t3 * sin_t3))
        cos_t3 = cos_mag if branch_e == 0 else -cos_mag

        theta3 = math.atan2(sin_t3, cos_t3)
        q3 = _wrap_pi(theta3 + self._phi34)
        u = self._l34 * cos_t3
        v = self.a2 - self._l34 * sin_t3
        q2 = 0.0 if (u * u + v * v < 1e-12) else math.atan2(v * x_eff - u * z_eff, u * x_eff + v * z_eff)

        r_0_3 = rot_z(q1) @ rot_y(q2 + q3)
        m = r_0_3.T @ r_0_6p
        c5 = float(np.clip(m[0, 0], -1.0, 1.0))
        s5_mag = 0.5 * (
            math.hypot(float(m[1, 0]), float(m[2, 0]))
            + math.hypot(float(m[0, 1]), float(m[0, 2]))
        )

        ref_q4_kin = 0.0 if ref_q is None else _wrap_pi(float(self._to_kin(ref_q)[3]))
        if s5_mag < _SINGULAR_SIN_Q5_TOL:
            if c5 >= 0.0:
                q_sum = math.atan2(float(m[2, 1]), float(m[1, 1]))
                if branch_w == 0:
                    q4, q5, q6 = ref_q4_kin, 0.0, _wrap_pi(q_sum - ref_q4_kin)
                else:
                    q4, q5, q6 = _wrap_pi(ref_q4_kin + math.pi), 0.0, _wrap_pi(q_sum - ref_q4_kin - math.pi)
            else:
                q_diff = math.atan2(float(m[2, 1]), float(m[1, 1]))
                if branch_w == 0:
                    q4, q5, q6 = ref_q4_kin, math.pi, _wrap_pi(ref_q4_kin - q_diff)
                else:
                    q4, q5, q6 = _wrap_pi(ref_q4_kin + math.pi), -math.pi, _wrap_pi(ref_q4_kin + math.pi - q_diff)
        elif branch_w == 0:
            q4 = math.atan2(float(m[1, 0]), float(-m[2, 0]))
            q5 = math.atan2(s5_mag, c5)
            q6 = math.atan2(float(m[0, 1]), float(m[0, 2]))
        else:
            q4 = math.atan2(float(-m[1, 0]), float(m[2, 0]))
            q5 = math.atan2(-s5_mag, c5)
            q6 = math.atan2(float(-m[0, 1]), float(-m[0, 2]))

        q_ctrl_raw = self._to_ctrl(np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64))
        abs_q5_deg = abs(math.degrees(_wrap_pi(q5)))

        if ref_q is not None:
            cand = ref_q + _wrap_pi_arr(q_ctrl_raw - ref_q)
            if np.all(cand >= self.lo - _LIMIT_TOL_RAD) and np.all(cand <= self.hi + _LIMIT_TOL_RAD):
                return np.clip(cand, self.lo, self.hi), True, abs_q5_deg
            if require_continuous_unwrap:
                return cand, False, abs_q5_deg

        target_ref = np.zeros(6, dtype=np.float64) if ref_q is None else ref_q
        q_fit = np.empty(6, dtype=np.float64)
        all_ok = True
        for j in range(6):
            val_j, ok_j = _fit_joint_to_limits(
                float(q_ctrl_raw[j]),
                float(self.lo[j]),
                float(self.hi[j]),
                float(target_ref[j]),
            )
            q_fit[j] = val_j
            all_ok = all_ok and ok_j
        return q_fit, all_ok, abs_q5_deg

    def solve_all_branches(
        self,
        target_tcp: np.ndarray,
        *,
        ref_q: np.ndarray | None = None,
    ) -> list[tuple[int, np.ndarray, bool, float]]:
        out: list[tuple[int, np.ndarray, bool, float]] = []
        for branch_id in range(8):
            q, ok, abs_q5 = self.solve_branch(
                target_tcp,
                branch_id,
                ref_q=ref_q,
                require_continuous_unwrap=ref_q is not None,
            )
            if q is not None:
                out.append((branch_id, q, ok, abs_q5))
        return out


@dataclass(frozen=True, slots=True)
class DPPlannerConfig:
    """Configuration for Stage I global graph-DP redundancy search."""

    num_sections: int = 36
    xw_candidates_mm: tuple[float, ...] = (-120.0, 0.0, 120.0)
    yw_candidates_mm: tuple[float, ...] = (-180.0, -60.0, 60.0, 180.0)
    zw_candidates_mm: tuple[float, ...] = (940.0, 1080.0, 1200.0)
    phi_yaw_deg_candidates: tuple[float, ...] = (-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0)
    psi_torch_deg_candidates: tuple[float, ...] = (-150.0, -120.0, -60.0, 0.0, 60.0, 120.0, 150.0)
    alpha_work_deg_candidates: tuple[float, ...] = (-20.0, -10.0, 0.0, 10.0, 20.0)
    beta_travel_deg_candidates: tuple[float, ...] = (-15.0, 0.0, 15.0)
    top_k_per_section: int = 16
    max_anchors_to_try: int = 10
    max_mesh_checks_per_section: int = 96
    min_q5_deg: float = 5.0
    min_sigma: float = 0.03
    min_clearance_mm: float = 10.0
    max_joint_step_deg: float = 70.0
    w_dq_step: float = 2.5
    w_dr_step: float = 0.4
    w_singularity: float = 0.35
    w_clearance: float = 0.5
    w_joint_limit: float = 0.25
    w_tilt: float = 0.35
    w_work_center: float = 0.04
    w_branch_switch: float = 1e6
    w_q5_flip: float = 5e4


@dataclass(slots=True)
class GlobalDPResult:
    """Output of Stage I global graph-DP redundancy and IK-branch planner."""

    s_grid: np.ndarray
    r_traj: np.ndarray
    q_traj_rad: np.ndarray
    conf1: tuple[int, int, int, int]
    conf2: tuple[int, int, int, int]
    branch1_id: int
    branch2_id: int
    winding_k1: int
    start_index: int
    cost: float
    feasible: bool


@dataclass(slots=True)
class _AnchorCandidate:
    xw: float
    yw: float
    zw: float
    phi_rad: float
    branch1_id: int
    start_index: int
    score: float
    q1_ref_loop: np.ndarray


@dataclass(slots=True)
class _LayerNode:
    r_vec: np.ndarray
    q1: np.ndarray
    q2: np.ndarray
    clearance_mm: float
    node_cost: float


def _fast_arm_env_ok(
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    q1: np.ndarray,
    q2: np.ndarray,
    *,
    min_margin_mm: float = -0.5,
) -> bool:
    """Ultra-fast capsule-only rejection for arm-arm and floor/fence/pedestal collisions."""
    frames1 = closed_chain.rob1.fk_link_frames(q1)
    frames2 = closed_chain.rob2.fk_link_frames(q2)
    pts1 = [f[:3, 3] for f in frames1]
    pts2 = [f[:3, 3] for f in frames2]
    r1 = closed_chain.cfg.rob1.link_radii_mm
    r2 = closed_chain.cfg.rob2.link_radii_mm

    segs1 = ((pts1[1], pts1[2]), (pts1[2], pts1[3]), (pts1[3], pts1[4]), (pts1[4], pts1[5]), (pts1[5], pts1[6]), (pts1[6], pts1[6]))
    segs2 = ((pts2[1], pts2[2]), (pts2[2], pts2[3]), (pts2[3], pts2[4]), (pts2[4], pts2[5]), (pts2[5], pts2[6]), (pts2[6], pts2[6]))
    caps1 = [Capsule(p0, p1, float(rad), f"r1_{i}") for i, ((p0, p1), rad) in enumerate(zip(segs1, r1, strict=True))]
    caps2 = [Capsule(p0, p1, float(rad), f"r2_{i}") for i, ((p0, p1), rad) in enumerate(zip(segs2, r2, strict=True))]

    d_aa = capsule_capsule_distance_batch(caps1, caps2)
    if float(np.min(d_aa)) <= min_margin_mm:
        return False

    fx0, fx1 = checker.fence_x_mm
    fy0, fy1 = checker.fence_y_mm
    for cap in caps1[1:] + caps2[1:]:
        lo_z = min(float(cap.p0[2]), float(cap.p1[2])) - cap.radius_mm
        if lo_z <= min_margin_mm:
            return False
        lo_x = min(float(cap.p0[0]), float(cap.p1[0])) - cap.radius_mm
        hi_x = max(float(cap.p0[0]), float(cap.p1[0])) + cap.radius_mm
        lo_y = min(float(cap.p0[1]), float(cap.p1[1])) - cap.radius_mm
        hi_y = max(float(cap.p0[1]), float(cap.p1[1])) + cap.radius_mm
        if lo_x <= fx0 + min_margin_mm or hi_x >= fx1 - min_margin_mm:
            return False
        if lo_y <= fy0 + min_margin_mm or hi_y >= fy1 - min_margin_mm:
            return False
    return True


def _joint_limit_margin_penalty(q: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    margin = np.minimum(q - lo, hi - q)
    # Strong smooth penalty when closer than 20 deg (~0.35 rad) to any joint limit.
    thresh = math.radians(20.0)
    deficit = np.maximum(0.0, thresh - margin)
    return float(np.sum((deficit / thresh) ** 2))


def _evaluate_rob1_loop(
    c_seam: ContinuousSeam,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    fast_ik1: FastRobotIK,
    xw: float,
    yw: float,
    zw: float,
    phi_rad: float,
    branch1_id: int,
    n_probe: int,
    min_q5_deg: float,
) -> tuple[bool, np.ndarray | None, float, float]:
    """Trace ROB_1 continuously across ``n_probe`` seam sections for a fixed anchor and branch."""
    s_probe = np.linspace(0.0, 1.0, n_probe + 1 if c_seam.closed else n_probe, endpoint=True)
    qs: list[np.ndarray] = []
    ref: np.ndarray | None = None
    min_q5 = math.inf
    for s_val in s_probe:
        sample = c_seam.sample_at(float(s_val))
        r_vec = np.array([xw, yw, zw, phi_rad, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        _, t_fl1, _ = closed_chain.redundancy_to_world_targets(sample, grasp_tf, r_vec)
        q1, ok, abs_q5 = fast_ik1.solve_branch(
            t_fl1,
            branch1_id,
            ref_q=ref,
            require_continuous_unwrap=ref is not None,
        )
        if q1 is None or not ok or abs_q5 < min_q5_deg:
            return False, None, 0.0, -math.inf
        qs.append(q1)
        ref = q1
        if abs_q5 < min_q5:
            min_q5 = abs_q5

    arr = np.vstack(qs)
    arr, shift_ok = _center_closed_q1_trajectory(arr, fast_ik1.lo, fast_ik1.hi)
    if not shift_ok:
        return False, None, 0.0, -math.inf
    # Verify constant q5 sign across the loop.
    if not np.all(np.sign(arr[:, 4]) == np.sign(arr[0, 4])):
        return False, None, 0.0, -math.inf
    if c_seam.closed:
        # Enforce clean quasi-periodic ROB_1 return (mod 2*pi on J4/J6, exact on J1,J2,J3,J5).
        dq_end = arr[-1] - arr[0]
        for j in (0, 1, 2, 4):
            if abs(float(dq_end[j])) > math.radians(1.0):
                return False, None, 0.0, -math.inf
        for j in (3, 5):
            resid = abs(_wrap_pi(float(dq_end[j])))
            if resid > math.radians(1.0):
                return False, None, 0.0, -math.inf

    margin_rad = float(np.min(np.minimum(arr - fast_ik1.lo, fast_ik1.hi - arr)))
    return True, arr, min_q5, margin_rad


def _select_anchors(
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    fast_ik1: FastRobotIK,
    config: DPPlannerConfig,
    *,
    xw_grid: tuple[float, ...],
    yw_grid: tuple[float, ...],
    zw_grid: tuple[float, ...],
    phi_grid_deg: tuple[float, ...],
) -> list[_AnchorCandidate]:
    base_seam = ContinuousSeam(seam, start_index=0)
    n_probe = 18
    sweet_spot = np.array([0.0, 0.0, 1020.0], dtype=np.float64)
    anchors: list[_AnchorCandidate] = []

    for xw in xw_grid:
        for yw in yw_grid:
            for zw in zw_grid:
                center_dist = float(np.linalg.norm(np.array([xw, yw, zw]) - sweet_spot)) / 300.0
                for phi_deg in phi_grid_deg:
                    phi_rad = math.radians(phi_deg)
                    # Quick pre-check at s=0 before tracing all n_probe sections.
                    r0 = np.array([xw, yw, zw, phi_rad, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    _, tf0, _ = closed_chain.redundancy_to_world_targets(base_seam.sample_at(0.0), grasp_tf, r0)
                    init_sols = fast_ik1.solve_all_branches(tf0)
                    for b1, _, ok0, q5_0 in init_sols:
                        if not ok0 or q5_0 < config.min_q5_deg:
                            continue
                        ok, arr, min_q5, margin_rad = _evaluate_rob1_loop(
                            base_seam,
                            grasp_tf,
                            closed_chain,
                            fast_ik1,
                            xw,
                            yw,
                            zw,
                            phi_rad,
                            b1,
                            n_probe,
                            config.min_q5_deg,
                        )
                        if not ok or arr is None:
                            continue
                        # Higher score is better: prioritize q5 safety, limit margin, and cell center.
                        score = (
                            1.2 * min(min_q5, 35.0)
                            + 25.0 * min(margin_rad, math.radians(40.0))
                            - 3.5 * center_dist
                            - 0.02 * abs(phi_deg)
                        )
                        anchors.append(
                            _AnchorCandidate(
                                xw=xw,
                                yw=yw,
                                zw=zw,
                                phi_rad=phi_rad,
                                branch1_id=b1,
                                start_index=0,
                                score=score,
                                q1_ref_loop=arr,
                            )
                        )

    anchors.sort(key=lambda a: a.score, reverse=True)
    # Keep diverse anchors across (xw, yw, zw, phi, b1) so collision-avoiding alternatives survive.
    diverse: list[_AnchorCandidate] = []
    seen_buckets: set[tuple[int, int, int, int, int]] = set()
    for cand in anchors:
        bucket = (
            round(cand.xw / 120.0),
            round(cand.yw / 120.0),
            round(cand.zw / 120.0),
            round(math.degrees(cand.phi_rad) / 45.0),
            cand.branch1_id,
        )
        if bucket in seen_buckets:
            continue
        seen_buckets.add(bucket)
        diverse.append(cand)
        if len(diverse) >= config.max_anchors_to_try:
            break
    return diverse


def _optimize_start_index(
    seam: SeamCurve,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    fast_ik1: FastRobotIK,
    anchor: _AnchorCandidate,
    min_q5_deg: float,
) -> tuple[int, np.ndarray]:
    """For closed seams, pick the start index giving maximum ROB_1 J4/J6 winding margin."""
    if not seam.closed:
        return 0, anchor.q1_ref_loop

    n = len(seam.samples)
    step = max(1, n // 8)
    best_idx = 0
    best_score = -math.inf
    best_arr = anchor.q1_ref_loop

    for start_idx in range(0, n, step):
        c_seam = ContinuousSeam(seam, start_index=start_idx)
        ok, arr, min_q5, margin_rad = _evaluate_rob1_loop(
            c_seam,
            grasp_tf,
            closed_chain,
            fast_ik1,
            anchor.xw,
            anchor.yw,
            anchor.zw,
            anchor.phi_rad,
            anchor.branch1_id,
            18,
            min_q5_deg,
        )
        if not ok or arr is None:
            continue
        # Favor starting where J6 sits nearest the center of the winding stroke and curvature is low.
        q6_start_margin = min(
            float(arr[0, 5] - fast_ik1.lo[5]),
            float(fast_ik1.hi[5] - arr[0, 5]),
        )
        curv = seam.curvatures_inv_mm[start_idx]
        score = 15.0 * margin_rad + 4.0 * q6_start_margin + 0.2 * min(min_q5, 35.0) - 40.0 * curv
        if score > best_score:
            best_score = score
            best_idx = start_idx
            best_arr = arr
    return best_idx, best_arr


def _build_section_candidates(
    sample: SeamSample,
    grasp_tf: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    fast_ik1: FastRobotIK,
    fast_ik2: FastRobotIK,
    anchor: _AnchorCandidate,
    branch2_id: int,
    q1_ref: np.ndarray,
    q2_ref_hint: np.ndarray | None,
    config: DPPlannerConfig,
    *,
    local_offsets: list[tuple[float, float, float, float]],
) -> list[_LayerNode]:
    """Generate top-K valid collision-free (r, q1, q2) nodes for one seam section."""
    sweet_spot = np.array([0.0, 0.0, 1020.0], dtype=np.float64)
    pre_list: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    q5_sign1 = 1.0 if float(q1_ref[4]) >= 0.0 else -1.0

    for dxw, dyw, dzw, dphi_deg in local_offsets:
        xw = anchor.xw + dxw
        yw = anchor.yw + dyw
        zw = anchor.zw + dzw
        phi_rad = anchor.phi_rad + math.radians(dphi_deg)
        # Solve ROB_1 once per (xw, yw, zw, phi) offset because it is independent of torch pose.
        r_base = np.array([xw, yw, zw, phi_rad, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        _, t_fl1, _ = closed_chain.redundancy_to_world_targets(sample, grasp_tf, r_base)
        q1, ok1, abs_q5_1 = fast_ik1.solve_branch(
            t_fl1,
            anchor.branch1_id,
            ref_q=q1_ref,
            require_continuous_unwrap=True,
        )
        if q1 is None or not ok1 or abs_q5_1 < config.min_q5_deg:
            continue
        if (1.0 if float(q1[4]) >= 0.0 else -1.0) != q5_sign1:
            continue

        work_dist = float(np.linalg.norm(np.array([xw, yw, zw]) - sweet_spot)) / 300.0
        lim_pen1 = _joint_limit_margin_penalty(q1, fast_ik1.lo, fast_ik1.hi)

        for psi_deg in config.psi_torch_deg_candidates:
            psi_rad = math.radians(psi_deg)
            for alpha_deg in config.alpha_work_deg_candidates:
                alpha_rad = math.radians(alpha_deg)
                for beta_deg in config.beta_travel_deg_candidates:
                    beta_rad = math.radians(beta_deg)
                    r_vec = np.array(
                        [xw, yw, zw, phi_rad, psi_rad, alpha_rad, beta_rad, 0.0, 0.0],
                        dtype=np.float64,
                    )
                    _, _, t_tcp2 = closed_chain.redundancy_to_world_targets(sample, grasp_tf, r_vec)
                    q2, ok2, abs_q5_2 = fast_ik2.solve_branch(
                        t_tcp2,
                        branch2_id,
                        ref_q=q2_ref_hint,
                        require_continuous_unwrap=q2_ref_hint is not None,
                    )
                    if q2 is None or not ok2 or abs_q5_2 < config.min_q5_deg:
                        continue
                    if q2_ref_hint is not None:
                        if float(np.sign(q2[4])) != float(np.sign(q2_ref_hint[4])):
                            continue
                    # Fast capsule rejection before full triangle-mesh collision query.
                    if not _fast_arm_env_ok(closed_chain, checker, q1, q2):
                        continue

                    lim_pen2 = _joint_limit_margin_penalty(q2, fast_ik2.lo, fast_ik2.hi)
                    tilt_pen = (alpha_rad * alpha_rad + beta_rad * beta_rad) / (math.radians(15.0) ** 2)
                    q5_pen = (
                        max(0.0, 18.0 - abs_q5_1) / 18.0
                        + max(0.0, 18.0 - abs_q5_2) / 18.0
                    )
                    offset_pen = (dxw * dxw + dyw * dyw + dzw * dzw) / (150.0 * 150.0) + (dphi_deg / 45.0) ** 2
                    proxy_cost = (
                        config.w_joint_limit * (lim_pen1 + lim_pen2)
                        + config.w_tilt * tilt_pen
                        + config.w_work_center * work_dist
                        + 0.25 * q5_pen
                        + 0.15 * offset_pen
                    )
                    pre_list.append((proxy_cost, r_vec, q1, q2))

    if not pre_list:
        return []
    pre_list.sort(key=lambda item: item[0])

    nodes: list[_LayerNode] = []
    # Check full 4-class mesh clearance on pre-scored diverse candidates.
    # For open sections the first top_k candidates pass quickly; near tall ribs or acute
    # pockets we scan deeper into tilted alpha/beta poses until collision-free states are found.
    for proxy_cost, r_vec, q1, q2 in pre_list[: config.max_mesh_checks_per_section]:
        rep = checker.check_state(q1, q2, active_weld_pt_part=sample.pos_mm)
        if rep.is_collision:
            continue
        sig1, _, _ = closed_chain.rob1.manipulability_metrics(q1, closed_chain._flange1_tool)
        sig2, _, _ = closed_chain.rob2.manipulability_metrics(q2, closed_chain.cfg.laser_head)
        min_sig = min(sig1, sig2)
        if min_sig < config.min_sigma:
            continue

        clear_mm = rep.min_clearance_mm
        clear_pen = 0.0
        if clear_mm < config.min_clearance_mm:
            clear_pen = 40.0 + ((config.min_clearance_mm - clear_mm) / config.min_clearance_mm) ** 2 * 20.0
        elif clear_mm < 35.0:
            clear_pen = ((35.0 - clear_mm) / 35.0) ** 2

        sig_pen = max(0.0, 0.12 - min_sig) / 0.12
        node_cost = proxy_cost + config.w_clearance * clear_pen + config.w_singularity * sig_pen
        nodes.append(_LayerNode(r_vec=r_vec, q1=q1, q2=q2, clearance_mm=clear_mm, node_cost=node_cost))
        if len(nodes) >= config.top_k_per_section:
            break

    return nodes


def _run_viterbi_dag(
    layers: list[list[_LayerNode]],
    lo1: np.ndarray,
    hi1: np.ndarray,
    lo2: np.ndarray,
    hi2: np.ndarray,
    config: DPPlannerConfig,
    *,
    closed: bool,
) -> tuple[bool, list[int], float]:
    """Vectorized matrix Viterbi DP across layers enforcing smooth unwrap and closed return."""
    n_layers = len(layers)
    if any(len(layer) == 0 for layer in layers):
        return False, [], math.inf

    max_step_rad = math.radians(config.max_joint_step_deg)
    q_mats = [np.vstack([np.concatenate([node.q1, node.q2]) for node in layer]) for layer in layers]
    r_mats = [np.vstack([node.r_vec for node in layer]) for layer in layers]
    c_vecs = [np.array([node.node_cost for node in layer], dtype=np.float64) for layer in layers]

    # Precompute pairwise transition matrices between consecutive layers (vectorized NumPy).
    edge_mats: list[np.ndarray] = []
    for k in range(n_layers - 1):
        qa = q_mats[k]
        qb = q_mats[k + 1]
        ra = r_mats[k]
        rb = r_mats[k + 1]

        dq = qb[None, :, :] - qa[:, None, :]
        # Enforce strict joint continuity with zero 360-deg snaps and limit compliance.
        max_dq = np.max(np.abs(dq), axis=2)
        q5_flip = (np.sign(qa[:, 4])[:, None] != np.sign(qb[:, 4])[None, :]) | (
            np.sign(qa[:, 10])[:, None] != np.sign(qb[:, 10])[None, :]
        )
        dr_norm = (rb[None, :, :] - ra[:, None, :]) / REDUNDANCY_SCALE[None, None, :]
        e_cost = (
            config.w_dq_step * np.sum(dq * dq, axis=2)
            + config.w_dr_step * np.sum(dr_norm * dr_norm, axis=2)
            + config.w_q5_flip * q5_flip.astype(np.float64)
        )
        e_cost = np.where(max_dq <= max_step_rad, e_cost, math.inf)
        edge_mats.append(e_cost)

    if not closed:
        dp = c_vecs[0].copy()
        backptrs: list[np.ndarray] = []
        for k in range(n_layers - 1):
            total = dp[:, None] + edge_mats[k]
            bp = np.argmin(total, axis=0)
            dp = c_vecs[k + 1] + total[bp, np.arange(len(layers[k + 1]))]
            backptrs.append(bp)
        end_idx = int(np.argmin(dp))
        best_cost = float(dp[end_idx])
        if not math.isfinite(best_cost):
            return False, [], math.inf
        path = [end_idx]
        for k in range(n_layers - 2, -1, -1):
            path.append(int(backptrs[k][path[-1]]))
        path.reverse()
        return True, path, best_cost

    # Closed seam: evaluate exact cycle starting from each top candidate state at layer 0.
    start_candidates = np.argsort(c_vecs[0])[: min(10, len(layers[0]))]
    best_cost = math.inf
    best_path: list[int] = []
    q_last_mat = q_mats[-1]
    r_last_mat = r_mats[-1]

    for s0 in start_candidates:
        s0_i = int(s0)
        dp = np.full(len(layers[0]), math.inf, dtype=np.float64)
        dp[s0_i] = c_vecs[0][s0_i]
        backptrs = []
        for k in range(n_layers - 1):
            total = dp[:, None] + edge_mats[k]
            bp = np.argmin(total, axis=0)
            dp = c_vecs[k + 1] + total[bp, np.arange(len(layers[k + 1]))]
            backptrs.append(bp)

        # Closing edge from layer N-1 back to start state s0 (allowing 2*pi*k on ROB_1 J4/J6).
        q0 = q_mats[0][s0_i]
        r0 = r_mats[0][s0_i]
        dq_close = q0[None, :] - q_last_mat
        dq_close_eff = dq_close.copy()
        dq_close_eff[:, 3] = _wrap_pi_arr(dq_close[:, 3])
        dq_close_eff[:, 5] = _wrap_pi_arr(dq_close[:, 5])
        # Verify wrapped ROB_1 end state stays strictly within [-400, +400] deg.
        q1_end_cand = q_last_mat[:, :6] + dq_close_eff[:, :6]
        ok_close = (
            (np.max(np.abs(dq_close_eff), axis=1) <= max_step_rad)
            & np.all(q1_end_cand >= lo1[None, :] - _LIMIT_TOL_RAD, axis=1)
            & np.all(q1_end_cand <= hi1[None, :] + _LIMIT_TOL_RAD, axis=1)
            & np.all(q0[6:][None, :] >= lo2[None, :] - _LIMIT_TOL_RAD, axis=1)
            & np.all(q0[6:][None, :] <= hi2[None, :] + _LIMIT_TOL_RAD, axis=1)
            & (np.sign(q_last_mat[:, 4]) == np.sign(q0[4]))
            & (np.sign(q_last_mat[:, 10]) == np.sign(q0[10]))
        )
        dr_close = (r0[None, :] - r_last_mat) / REDUNDANCY_SCALE[None, :]
        # Wrap periodic angle deltas in r for phi/psi.
        dr_close[:, 3] = _wrap_pi_arr(r0[3] - r_last_mat[:, 3]) / REDUNDANCY_SCALE[3]
        dr_close[:, 4] = _wrap_pi_arr(r0[4] - r_last_mat[:, 4]) / REDUNDANCY_SCALE[4]
        close_cost = (
            config.w_dq_step * np.sum(dq_close_eff * dq_close_eff, axis=1)
            + config.w_dr_step * np.sum(dr_close * dr_close, axis=1)
        )
        close_cost = np.where(ok_close, close_cost, math.inf)
        total_cycle = dp + close_cost
        end_idx = int(np.argmin(total_cycle))
        cycle_cost = float(total_cycle[end_idx])
        if cycle_cost < best_cost:
            best_cost = cycle_cost
            path = [end_idx]
            for k in range(n_layers - 2, -1, -1):
                path.append(int(backptrs[k][path[-1]]))
            path.reverse()
            best_path = path

    if not best_path or not math.isfinite(best_cost):
        return False, [], math.inf
    return True, best_path, best_cost


def solve_global_dp(
    seam: SeamCurve,
    grasp_transform: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    config: DPPlannerConfig | None = None,
) -> GlobalDPResult:
    """Solve Stage I global 12-DOF redundancy & IK-branch planning via stratified graph DP."""
    cfg_dp = DPPlannerConfig() if config is None else config
    grasp_tf = np.asarray(grasp_transform, dtype=np.float64)
    if grasp_tf.shape != (4, 4):
        raise ValueError(f"Expected grasp_transform shape (4, 4), got {grasp_tf.shape}")

    fast_ik1 = FastRobotIK(closed_chain.rob1, closed_chain._flange1_tool)
    fast_ik2 = FastRobotIK(closed_chain.rob2, closed_chain.cfg.laser_head)

    # Phase A: Decoupled shared-workspace anchor & ROB_1 branch discovery.
    anchors = _select_anchors(
        seam,
        grasp_tf,
        closed_chain,
        fast_ik1,
        cfg_dp,
        xw_grid=cfg_dp.xw_candidates_mm,
        yw_grid=cfg_dp.yw_candidates_mm,
        zw_grid=cfg_dp.zw_candidates_mm,
        phi_grid_deg=cfg_dp.phi_yaw_deg_candidates,
    )
    if not anchors:
        # Broaden search envelope automatically for highly skewed or large weldments.
        anchors = _select_anchors(
            seam,
            grasp_tf,
            closed_chain,
            fast_ik1,
            cfg_dp,
            xw_grid=(-220.0, 0.0, 220.0),
            yw_grid=(-260.0, -130.0, 0.0, 130.0, 260.0),
            zw_grid=(820.0, 960.0, 1100.0, 1240.0),
            phi_grid_deg=tuple(float(a) for a in range(-150, 181, 30)),
        )

    n_sec = max(12, int(cfg_dp.num_sections))
    s_nodes = np.linspace(0.0, 1.0, n_sec, endpoint=not seam.closed)
    nominal_offsets = [(0.0, 0.0, 0.0, 0.0)]
    expanded_offsets = [
        (0.0, 0.0, 0.0, 0.0),
        (0.0, -80.0, 0.0, 0.0),
        (0.0, 80.0, 0.0, 0.0),
        (0.0, 0.0, -80.0, 0.0),
        (0.0, 0.0, 80.0, 0.0),
        (0.0, 0.0, 0.0, -30.0),
        (0.0, 0.0, 0.0, 30.0),
        (-80.0, 0.0, 40.0, 0.0),
        (80.0, 0.0, 40.0, 0.0),
    ]

    best_result: GlobalDPResult | None = None
    best_eval_score = math.inf
    extra_attempts_after_feasible = 0

    for anchor in anchors:
        if best_result is not None and extra_attempts_after_feasible >= 1:
            break
        start_idx, q1_loop_opt = _optimize_start_index(
            seam, grasp_tf, closed_chain, fast_ik1, anchor, cfg_dp.min_q5_deg
        )
        c_seam = ContinuousSeam(seam, start_index=start_idx)
        samples = c_seam.sample_grid(s_nodes)

        # Interpolate smooth ROB_1 unwrap reference along s_nodes (keeps optimal 2*pi winding).
        s_ref_grid = np.linspace(0.0, 1.0, len(q1_loop_opt), endpoint=True)
        q1_refs = np.column_stack([np.interp(s_nodes, s_ref_grid, q1_loop_opt[:, j]) for j in range(6)])

        # Rank ROB_2 branches once at this anchor (T_world_tcp2 does not depend on seam point!).
        branch2_scores: list[tuple[float, int, np.ndarray]] = []
        sample_mid = samples[len(samples) // 2]
        for b2 in range(8):
            best_b2_clear = -math.inf
            best_b2_q2: np.ndarray | None = None
            for psi_deg in cfg_dp.psi_torch_deg_candidates:
                for alpha_deg in (0.0, -20.0, 20.0):
                    r_test = np.array(
                        [
                            anchor.xw,
                            anchor.yw,
                            anchor.zw,
                            anchor.phi_rad,
                            math.radians(psi_deg),
                            math.radians(alpha_deg),
                            0.0,
                            0.0,
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    _, _, t_tcp2 = closed_chain.redundancy_to_world_targets(sample_mid, grasp_tf, r_test)
                    q2, ok2, abs_q5_2 = fast_ik2.solve_branch(t_tcp2, b2, require_continuous_unwrap=False)
                    if q2 is None or not ok2 or abs_q5_2 < cfg_dp.min_q5_deg:
                        continue
                    q1_mid = q1_refs[len(samples) // 2]
                    if not _fast_arm_env_ok(closed_chain, checker, q1_mid, q2):
                        continue
                    rep = checker.check_state(q1_mid, q2, active_weld_pt_part=sample_mid.pos_mm)
                    if rep.min_clearance_mm > best_b2_clear:
                        best_b2_clear = rep.min_clearance_mm
                        best_b2_q2 = q2
            if best_b2_q2 is not None and best_b2_clear > -5.0:
                branch2_scores.append((best_b2_clear, b2, best_b2_q2))

        branch2_scores.sort(key=lambda item: item[0], reverse=True)
        if not branch2_scores:
            continue

        # Phase B: Stratified DAG Viterbi DP for top branch pairs (b1, b2).
        for _, b2, q2_hint in branch2_scores[:3]:
            layers: list[list[_LayerNode]] = []
            layer_failed = False
            for k, sample in enumerate(samples):
                nodes = _build_section_candidates(
                    sample,
                    grasp_tf,
                    closed_chain,
                    checker,
                    fast_ik1,
                    fast_ik2,
                    anchor,
                    b2,
                    q1_refs[k],
                    q2_hint,
                    cfg_dp,
                    local_offsets=nominal_offsets,
                )
                if not nodes:
                    nodes = _build_section_candidates(
                        sample,
                        grasp_tf,
                        closed_chain,
                        checker,
                        fast_ik1,
                        fast_ik2,
                        anchor,
                        b2,
                        q1_refs[k],
                        q2_hint,
                        cfg_dp,
                        local_offsets=expanded_offsets,
                    )
                if not nodes:
                    # Retry without q2_hint lock in case another q2 sheet avoids local obstacles.
                    nodes = _build_section_candidates(
                        sample,
                        grasp_tf,
                        closed_chain,
                        checker,
                        fast_ik1,
                        fast_ik2,
                        anchor,
                        b2,
                        q1_refs[k],
                        None,
                        cfg_dp,
                        local_offsets=expanded_offsets,
                    )
                if not nodes:
                    layer_failed = True
                    break
                layers.append(nodes)

            if layer_failed:
                continue

            ok_dp, path, dp_cost = _run_viterbi_dag(
                layers,
                fast_ik1.lo,
                fast_ik1.hi,
                fast_ik2.lo,
                fast_ik2.hi,
                cfg_dp,
                closed=seam.closed,
            )
            if not ok_dp:
                continue

            r_list = [layers[k][path[k]].r_vec.copy() for k in range(n_sec)]
            q1_list = [layers[k][path[k]].q1.copy() for k in range(n_sec)]
            q2_list = [layers[k][path[k]].q2.copy() for k in range(n_sec)]
            s_out = s_nodes.copy()

            if seam.closed:
                # Explicitly append closed end state s=1.0 matching s=0.0 modulo 2*pi winding.
                r_end = r_list[0].copy()
                r_end[3] = r_list[-1][3] + _wrap_pi(float(r_list[0][3] - r_list[-1][3]))
                r_end[4] = r_list[-1][4] + _wrap_pi(float(r_list[0][4] - r_list[-1][4]))
                sample_0 = c_seam.sample_at(0.0)
                _, t_fl1_end, t_tcp2_end = closed_chain.redundancy_to_world_targets(sample_0, grasp_tf, r_end)
                q1_end_u, ok1_end, _ = fast_ik1.solve_branch(
                    t_fl1_end, anchor.branch1_id, ref_q=q1_list[-1], require_continuous_unwrap=True
                )
                q2_end_u, ok2_end, _ = fast_ik2.solve_branch(
                    t_tcp2_end, b2, ref_q=q2_list[-1], require_continuous_unwrap=True
                )
                if q1_end_u is None or q2_end_u is None or not ok1_end or not ok2_end:
                    continue
                # ROB_2 must return to exact initial angle with zero winding.
                if float(np.max(np.abs(q2_end_u - q2_list[0]))) > math.radians(0.1):
                    continue
                r_list.append(r_end)
                q1_list.append(q1_end_u)
                q2_list.append(q2_end_u)
                s_out = np.append(s_out, 1.0)

            r_traj = np.vstack(r_list)
            q1_arr = np.vstack(q1_list)
            q2_arr = np.vstack(q2_list)

            # Final explicit unwrap verification via public RobotKinematics method.
            q1_checked = [q1_arr[0].copy()]
            q2_checked = [q2_arr[0].copy()]
            unwrap_ok = True
            for k in range(1, len(s_out)):
                u1 = closed_chain.rob1.unwrap_joint_solution(q1_arr[k], q1_checked[-1])
                u2 = closed_chain.rob2.unwrap_joint_solution(q2_arr[k], q2_checked[-1])
                if u1 is None or u2 is None:
                    unwrap_ok = False
                    break
                q1_checked.append(u1)
                q2_checked.append(u2)
            if not unwrap_ok:
                continue

            q1_final, shift_ok = _center_closed_q1_trajectory(np.vstack(q1_checked), fast_ik1.lo, fast_ik1.hi)
            if not shift_ok:
                continue
            q2_final = np.vstack(q2_checked)
            q_traj = np.hstack([q1_final, q2_final])

            min_clear = min(layers[k][path[k]].clearance_mm for k in range(n_sec))
            winding_k1 = (
                int(round(float(q1_final[-1, 5] - q1_final[0, 5]) / _TWO_PI))
                if seam.closed
                else 0
            )
            conf1 = closed_chain.rob1.compute_confdata(q1_final[0], anchor.branch1_id).as_tuple()
            conf2 = closed_chain.rob2.compute_confdata(q2_final[0], b2).as_tuple()

            cand_res = GlobalDPResult(
                s_grid=s_out,
                r_traj=r_traj,
                q_traj_rad=q_traj,
                conf1=conf1,
                conf2=conf2,
                branch1_id=anchor.branch1_id,
                branch2_id=b2,
                winding_k1=winding_k1,
                start_index=start_idx,
                cost=dp_cost,
                feasible=True,
            )
            if dp_cost < best_eval_score:
                best_eval_score = dp_cost
                best_result = cand_res
            # Fast early return once a comfortably collision-free global solution is found.
            if best_result is not None and min_clear >= cfg_dp.min_clearance_mm:
                return best_result
            if best_result is not None and min_clear > 0.0:
                extra_attempts_after_feasible += 1
                if extra_attempts_after_feasible >= 2:
                    return best_result

    if best_result is not None:
        return best_result

    # Infeasible fallback payload keeping typed contract intact.
    s_fallback = np.linspace(0.0, 1.0, n_sec + (1 if seam.closed else 0), endpoint=True)
    return GlobalDPResult(
        s_grid=s_fallback,
        r_traj=np.zeros((len(s_fallback), 9), dtype=np.float64),
        q_traj_rad=np.zeros((len(s_fallback), 12), dtype=np.float64),
        conf1=(0, 0, 0, 0),
        conf2=(0, 0, 0, 0),
        branch1_id=0,
        branch2_id=0,
        winding_k1=0,
        start_index=0,
        cost=math.inf,
        feasible=False,
    )
