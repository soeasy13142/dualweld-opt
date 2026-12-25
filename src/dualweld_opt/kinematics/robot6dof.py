"""Analytical 6-DOF ABB kinematics, Pieper 8-branch IK, confdata, and geometric Jacobian."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from dualweld_opt.models import BasePose, RobotSpec, ToolSpec

_LIMIT_TOL_RAD = 1e-9
_SINGULAR_SIN_Q5_TOL = 1e-7
_REACH_TOL_REL = 1e-9
_TWO_PI = 2.0 * math.pi
_HALF_PI = 0.5 * math.pi


def _wrap_pi(angle_rad: float) -> float:
    return (angle_rad + math.pi) % _TWO_PI - math.pi


def rot_x(theta_rad: float) -> np.ndarray:
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(theta_rad: float) -> np.ndarray:
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(theta_rad: float) -> np.ndarray:
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


_R_Y_POS_90 = rot_y(_HALF_PI)
_R_Y_NEG_90 = rot_y(-_HALF_PI)
_R_X_PI = rot_x(math.pi)


def skew(vec: np.ndarray) -> np.ndarray:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)


def make_tf(rot: np.ndarray, pos_mm: np.ndarray) -> np.ndarray:
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    tf[:3, 3] = pos_mm
    return tf


def inv_tf(tf: np.ndarray) -> np.ndarray:
    rot = tf[:3, :3]
    pos = tf[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot.T
    out[:3, 3] = -(rot.T @ pos)
    return out


def quat_wxyz_to_rot(quat_wxyz: tuple[float, float, float, float]) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Quaternion must be finite and non-zero, got {quat_wxyz}")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_so3_vec(rot: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> R^3 rotation vector, numerically stable near 0 and pi."""
    cos_a = float(np.clip(0.5 * (np.trace(rot) - 1.0), -1.0, 1.0))
    angle = math.acos(cos_a)
    vee = np.array(
        [
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-7:
        return 0.5 * vee
    sin_a = math.sin(angle)
    if abs(sin_a) > 1e-6:
        return (angle / (2.0 * sin_a)) * vee
    # Near pi: extract unit axis from the largest diagonal component of (R + I) / 2.
    sym = 0.5 * (rot + np.eye(3, dtype=np.float64))
    idx = int(np.argmax(np.diag(sym)))
    axis = np.zeros(3, dtype=np.float64)
    axis_val = math.sqrt(max(float(sym[idx, idx]), 0.0))
    if axis_val < 1e-12:
        return np.zeros(3, dtype=np.float64)
    axis[idx] = axis_val
    for j in range(3):
        if j != idx:
            axis[j] = 0.5 * (rot[idx, j] + rot[j, idx]) / (2.0 * axis_val)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return angle * (axis / axis_norm)


def tool_transform(tool: ToolSpec) -> np.ndarray:
    """Return 4x4 T_flange_tcp transform in millimeters."""
    rot = quat_wxyz_to_rot(tool.tcp_quat_wxyz)
    pos = np.asarray(tool.tcp_pos_mm, dtype=np.float64)
    return make_tf(rot, pos)


def _fit_joint_to_limits(
    q_val: float,
    lo: float,
    hi: float,
    target: float,
    tol: float = _LIMIT_TOL_RAD,
) -> tuple[float, bool]:
    k_min = math.ceil((lo - tol - q_val) / _TWO_PI)
    k_max = math.floor((hi + tol - q_val) / _TWO_PI)
    if k_min <= k_max:
        k_pref = round((target - q_val) / _TWO_PI)
        k_best = min(max(k_pref, k_min), k_max)
        q_fit = float(np.clip(q_val + k_best * _TWO_PI, lo, hi))
        return q_fit, True
    return _wrap_pi(q_val), False


@dataclass(frozen=True, slots=True)
class ABBConfData:
    """ABB RAPID confdata quadrant/configuration record [cf1, cf4, cf6, cfx]."""

    cf1: int
    cf4: int
    cf6: int
    cfx: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.cf1, self.cf4, self.cf6, self.cfx)


@dataclass(frozen=True, slots=True)
class IKSolution:
    """Single analytical IK branch candidate with limits and singularity metrics."""

    q_rad: np.ndarray
    conf: ABBConfData
    branch_id: int
    in_limits: bool
    min_sigma: float
    abs_q5_deg: float


class RobotKinematics:
    """Heterogeneous 6-DOF spherical-wrist industrial robot following ABB zero pose.

    Zero-pose convention (``q_model = 0``):
    - J1 rotates about ``+Z`` at base origin ``[0, 0, 0]``.
    - J2 is at ``[a1, 0, d1]`` in frame 1 and rotates about ``+Y`` (tilting toward ``+X``).
    - J3 is at ``[0, 0, a2]`` in frame 2 and rotates about ``+Y`` (tilting toward ``-Z``).
    - J4 is at ``[0, 0, a3]`` in frame 3 and rotates about ``+X``.
    - J5 (wrist center) is at ``[d4, 0, 0]`` in frame 4 and rotates about ``+Y``.
    - J6 (flange ``tool0``) is at ``[d6, 0, 0]`` in frame 5 and rotates about ``+X``,
      followed by ``Ry(+90 deg)`` so flange ``+Z`` aligns with robot ``+X``.

    Calibration mapping between controller joint angle ``q_ctrl`` and kinematic model angle
    ``q_model``: ``q_model[i] = sign[i] * q_ctrl[i] + offset[i]``.
    """

    def __init__(self, spec: RobotSpec, base: BasePose | None = None) -> None:
        self.spec = spec
        self.base = BasePose(pos_mm=(0.0, 0.0, 0.0), rz_deg=0.0) if base is None else base

        dh = spec.dh_mm
        self.d1 = float(dh["d1"])
        self.a1 = float(dh["a1"])
        self.a2 = float(dh["a2"])
        self.a3 = float(dh["a3"])
        self.d4 = float(dh["d4"])
        self.d6 = float(dh["d6"])

        self._l34 = math.hypot(self.d4, self.a3)
        self._phi34 = math.atan2(self.a3, self.d4)

        self._lo = np.deg2rad(np.asarray(spec.joint_lower_deg, dtype=np.float64))
        self._hi = np.deg2rad(np.asarray(spec.joint_upper_deg, dtype=np.float64))
        self._signs = np.asarray(spec.joint_sign_override, dtype=np.float64)
        self._offsets = np.deg2rad(np.asarray(spec.joint_offset_deg, dtype=np.float64))

        base_pos = np.asarray(self.base.pos_mm, dtype=np.float64)
        self._t_world_base = make_tf(rot_z(math.radians(self.base.rz_deg)), base_pos)
        self._t_base_world = inv_tf(self._t_world_base)

    def _validate_q(self, q_rad: np.ndarray) -> np.ndarray:
        q = np.asarray(q_rad, dtype=np.float64)
        if q.shape != (6,):
            raise ValueError(f"Expected joint vector of shape (6,), got {q.shape}")
        return q

    def _to_kin(self, q_ctrl: np.ndarray) -> np.ndarray:
        return self._signs * q_ctrl + self._offsets

    def _to_ctrl(self, q_kin: np.ndarray) -> np.ndarray:
        return self._signs * (q_kin - self._offsets)

    def fk_link_frames(self, q_rad: np.ndarray) -> list[np.ndarray]:
        """Return 7 world-frame 4x4 poses: [base, J1, J2, J3, J4, J5/wrist, J6/flange]."""
        qk = self._to_kin(self._validate_q(q_rad))

        t0 = self._t_world_base.copy()
        t1 = t0 @ make_tf(rot_z(float(qk[0])), np.zeros(3, dtype=np.float64))
        t2 = t1 @ make_tf(rot_y(float(qk[1])), np.array([self.a1, 0.0, self.d1], dtype=np.float64))
        t3 = t2 @ make_tf(rot_y(float(qk[2])), np.array([0.0, 0.0, self.a2], dtype=np.float64))
        t4 = t3 @ make_tf(rot_x(float(qk[3])), np.array([0.0, 0.0, self.a3], dtype=np.float64))
        t5 = t4 @ make_tf(rot_y(float(qk[4])), np.array([self.d4, 0.0, 0.0], dtype=np.float64))
        t6 = t5 @ make_tf(rot_x(float(qk[5])) @ _R_Y_POS_90, np.array([self.d6, 0.0, 0.0], dtype=np.float64))
        return [t0, t1, t2, t3, t4, t5, t6]

    def fk_flange(self, q_rad: np.ndarray) -> np.ndarray:
        """Return world-frame 4x4 flange (tool0) pose in millimeters."""
        return self.fk_link_frames(q_rad)[-1]

    def fk_tcp(self, q_rad: np.ndarray, tool: ToolSpec) -> np.ndarray:
        """Return world-frame 4x4 TCP pose in millimeters."""
        return self.fk_flange(q_rad) @ tool_transform(tool)

    def compute_confdata(self, q_rad: np.ndarray, branch_id: int) -> ABBConfData:
        """Compute ABB RAPID confdata quadrants [cf1, cf4, cf6, cfx]."""
        q = self._validate_q(q_rad)
        cf1 = math.floor((math.degrees(float(q[0])) + 1e-10) / 90.0)
        cf4 = math.floor((math.degrees(float(q[3])) + 1e-10) / 90.0)
        cf6 = math.floor((math.degrees(float(q[5])) + 1e-10) / 90.0)
        cfx = int(branch_id) & 0x7
        return ABBConfData(cf1=cf1, cf4=cf4, cf6=cf6, cfx=cfx)

    def unwrap_joint_solution(self, q_rad: np.ndarray, ref_q: np.ndarray) -> np.ndarray | None:
        """Continuously unwrap ``q_rad`` to the nearest 2*pi equivalent around ``ref_q``.

        Returns ``None`` if the continuous unwrap violates any joint soft limit
        (preventing discontinuous umbilical snaps across +/-180 deg).
        """
        q = self._validate_q(q_rad)
        ref = self._validate_q(ref_q)
        out = np.empty(6, dtype=np.float64)
        for i in range(6):
            cand = float(ref[i]) + _wrap_pi(float(q[i]) - float(ref[i]))
            if cand < self._lo[i] - _LIMIT_TOL_RAD or cand > self._hi[i] + _LIMIT_TOL_RAD:
                return None
            out[i] = float(np.clip(cand, self._lo[i], self._hi[i]))
        return out

    def jacobian_geometric(
        self,
        q_rad: np.ndarray,
        tool: ToolSpec,
        *,
        char_length_m: float = 1.0,
    ) -> np.ndarray:
        """Return world-frame normalized 6x6 geometric Jacobian in meters/rad.

        Rows 0..2 give TCP linear velocity (m/s per rad/s); rows 3..5 give
        TCP angular velocity scaled by ``char_length_m``.
        """
        if not math.isfinite(char_length_m) or char_length_m <= 0.0:
            raise ValueError(f"char_length_m must be finite and > 0, got {char_length_m}")
        frames = self.fk_link_frames(q_rad)
        t_tcp = frames[6] @ tool_transform(tool)
        p_tcp = t_tcp[:3, 3]

        # Frame carrying each joint axis and axis column index in that frame.
        axis_specs = (
            (0, 2),  # J1: +Z in frame 0 (base)
            (1, 1),  # J2: +Y in frame 1
            (2, 1),  # J3: +Y in frame 2
            (3, 0),  # J4: +X in frame 3
            (4, 1),  # J5: +Y in frame 4
            (5, 0),  # J6: +X in frame 5
        )
        # Point on each joint axis in world frame: J1 is at frame 0, J2..J6 at frames 2..6.
        origin_indices = (0, 2, 3, 4, 5, 5)

        jac = np.empty((6, 6), dtype=np.float64)
        for j, ((f_idx, col_idx), o_idx) in enumerate(zip(axis_specs, origin_indices, strict=True)):
            axis = frames[f_idx][:3, col_idx] * self._signs[j]
            lever_m = (p_tcp - frames[o_idx][:3, 3]) * 1e-3
            jac[:3, j] = np.cross(axis, lever_m)
            jac[3:, j] = axis * char_length_m
        return jac

    def manipulability_metrics(self, q_rad: np.ndarray, tool: ToolSpec) -> tuple[float, float, float]:
        """Return ``(min_sigma, yoshikawa_w, abs_q5_deg)`` at ``q_rad``."""
        qk = self._to_kin(self._validate_q(q_rad))
        jac = self.jacobian_geometric(q_rad, tool, char_length_m=1.0)
        sv = np.linalg.svd(jac, compute_uv=False)
        min_sigma = float(sv[-1])
        yoshikawa_w = float(np.prod(sv))
        abs_q5_deg = abs(math.degrees(_wrap_pi(float(qk[4]))))
        return min_sigma, yoshikawa_w, abs_q5_deg

    def solve_ik_8branch(
        self,
        target_tcp: np.ndarray,
        tool: ToolSpec,
        *,
        ref_q: np.ndarray | None = None,
    ) -> list[IKSolution]:
        """Solve closed-form Pieper 8-branch IK for ``target_tcp`` in the world frame."""
        target = np.asarray(target_tcp, dtype=np.float64)
        if target.shape != (4, 4):
            raise ValueError(f"Expected target_tcp shape (4, 4), got {target.shape}")

        ref_arr: np.ndarray | None = None
        ref_q4_kin = 0.0
        if ref_q is not None:
            ref_arr = self._validate_q(ref_q)
            ref_q4_kin = _wrap_pi(float(self._to_kin(ref_arr)[3]))

        t_0_tcp = self._t_base_world @ target
        t_0_flange = t_0_tcp @ inv_tf(tool_transform(tool))
        p_f = t_0_flange[:3, 3]
        r_f = t_0_flange[:3, :3]

        # Flange +Z aligns with frame-5 +X; peel off wrist offset d6 along approach axis.
        r_0_6p = r_f @ _R_Y_NEG_90
        p_w = p_f - self.d6 * r_f[:, 2]
        wx, wy, wz = float(p_w[0]), float(p_w[1]), float(p_w[2])

        if math.hypot(wx, wy) < 1e-9:
            q1_candidates = (0.0, math.pi)
        else:
            q1_front = math.atan2(wy, wx)
            q1_candidates = (q1_front, _wrap_pi(q1_front + math.pi))

        denom = 2.0 * self.a2 * self._l34
        solutions: list[IKSolution] = []

        for branch_s, q1 in enumerate(q1_candidates):
            r_w = wx * math.cos(q1) + wy * math.sin(q1)
            x_eff = r_w - self.a1
            z_eff = wz - self.d1
            d_sq = x_eff * x_eff + z_eff * z_eff

            sin_t3 = (self.a2 * self.a2 + self._l34 * self._l34 - d_sq) / denom
            if abs(sin_t3) > 1.0 + _REACH_TOL_REL:
                continue
            sin_t3 = float(np.clip(sin_t3, -1.0, 1.0))
            cos_mag = math.sqrt(max(0.0, 1.0 - sin_t3 * sin_t3))

            for branch_e, cos_t3 in enumerate((cos_mag, -cos_mag)):
                theta3 = math.atan2(sin_t3, cos_t3)
                q3 = _wrap_pi(theta3 + self._phi34)

                u = self._l34 * cos_t3
                v = self.a2 - self._l34 * sin_t3
                if u * u + v * v < 1e-12:
                    q2 = 0.0
                else:
                    q2 = math.atan2(v * x_eff - u * z_eff, u * x_eff + v * z_eff)

                r_0_3 = rot_z(q1) @ rot_y(q2 + q3)
                m = r_0_3.T @ r_0_6p

                c5 = float(np.clip(m[0, 0], -1.0, 1.0))
                s5_mag = 0.5 * (math.hypot(float(m[1, 0]), float(m[2, 0])) + math.hypot(float(m[0, 1]), float(m[0, 2])))

                if s5_mag < _SINGULAR_SIN_Q5_TOL:
                    # Exact wrist singularity: lock q4 to ref_q (or 0) on branch 0 and solve q6.
                    if c5 >= 0.0:
                        q_sum = math.atan2(float(m[2, 1]), float(m[1, 1]))
                        wrist_pairs = (
                            (ref_q4_kin, 0.0, _wrap_pi(q_sum - ref_q4_kin)),
                            (_wrap_pi(ref_q4_kin + math.pi), 0.0, _wrap_pi(q_sum - ref_q4_kin - math.pi)),
                        )
                    else:
                        q_diff = math.atan2(float(m[2, 1]), float(m[1, 1]))
                        wrist_pairs = (
                            (ref_q4_kin, math.pi, _wrap_pi(ref_q4_kin - q_diff)),
                            (_wrap_pi(ref_q4_kin + math.pi), -math.pi, _wrap_pi(ref_q4_kin + math.pi - q_diff)),
                        )
                else:
                    wrist_pairs = (
                        (
                            math.atan2(float(m[1, 0]), float(-m[2, 0])),
                            math.atan2(s5_mag, c5),
                            math.atan2(float(m[0, 1]), float(m[0, 2])),
                        ),
                        (
                            math.atan2(float(-m[1, 0]), float(m[2, 0])),
                            math.atan2(-s5_mag, c5),
                            math.atan2(float(-m[0, 1]), float(-m[0, 2])),
                        ),
                    )

                for branch_w, (q4, q5, q6) in enumerate(wrist_pairs):
                    branch_id = (branch_s << 2) | (branch_e << 1) | branch_w
                    q_kin = np.array([q1, q2, q3, q4, q5, q6], dtype=np.float64)
                    q_ctrl_raw = self._to_ctrl(q_kin)

                    q_out: np.ndarray | None = None
                    in_limits = True
                    if ref_arr is not None:
                        q_out = self.unwrap_joint_solution(q_ctrl_raw, ref_arr)
                    if q_out is None:
                        target_ref = np.zeros(6, dtype=np.float64) if ref_arr is None else ref_arr
                        q_fit = np.empty(6, dtype=np.float64)
                        all_ok = True
                        for j in range(6):
                            val_j, ok_j = _fit_joint_to_limits(
                                float(q_ctrl_raw[j]),
                                float(self._lo[j]),
                                float(self._hi[j]),
                                float(target_ref[j]),
                            )
                            q_fit[j] = val_j
                            all_ok = all_ok and ok_j
                        q_out = q_fit
                        in_limits = all_ok

                    min_sigma, _, abs_q5_deg = self.manipulability_metrics(q_out, tool)
                    conf = self.compute_confdata(q_out, branch_id)
                    solutions.append(
                        IKSolution(
                            q_rad=q_out,
                            conf=conf,
                            branch_id=branch_id,
                            in_limits=in_limits,
                            min_sigma=min_sigma,
                            abs_q5_deg=abs_q5_deg,
                        )
                    )

        return solutions
