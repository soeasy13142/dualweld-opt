"""12-DOF dual-arm closed-chain manifold kinematics and relative Jacobian."""

from __future__ import annotations

import math

import numpy as np

from dualweld_opt.kinematics.robot6dof import (
    _R_X_PI,
    RobotKinematics,
    inv_tf,
    make_tf,
    rot_to_so3_vec,
    rot_x,
    rot_y,
    rot_z,
    skew,
)
from dualweld_opt.models import CellConfig, SeamSample, ToolSpec


def _identity_tool(name: str = "tFlange") -> ToolSpec:
    return ToolSpec(
        name=name,
        tcp_pos_mm=(0.0, 0.0, 0.0),
        tcp_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        mass_kg=1.0,
        cog_mm=(0.0, 0.0, 0.0),
        standoff_mm=0.0,
    )


class DualArmClosedChain:
    """Closed-chain kinematics for workpiece-holding ROB_1 and laser-welding ROB_2."""

    def __init__(self, cfg: CellConfig) -> None:
        self.cfg = cfg
        self.rob1 = RobotKinematics(cfg.rob1, cfg.base1)
        self.rob2 = RobotKinematics(cfg.rob2, cfg.base2)
        self._flange1_tool = _identity_tool("tFlange1")

    def redundancy_to_world_targets(
        self,
        sample: SeamSample,
        grasp_transform: np.ndarray,
        r_vec: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map 9-D redundancy vector to exact ``(T_world_part, T_world_flange1, T_world_tcp2)``.

        Args:
            sample: Framed seam point in part coordinates (``[tangent, binormal, pool_normal]``).
            grasp_transform: 4x4 ``T_flange1_part`` placing the part on ROB_1's flange.
            r_vec: ``[xw, yw, zw, phi_yaw, psi_torch, alpha_work, beta_travel, gamma_x, gamma_y]``
                with positions in mm and angles in radians.
        """
        r = np.asarray(r_vec, dtype=np.float64)
        if r.shape != (9,):
            raise ValueError(f"Expected 9-D redundancy vector r_vec, got shape {r.shape}")
        g = np.asarray(grasp_transform, dtype=np.float64)
        if g.shape != (4, 4):
            raise ValueError(f"Expected grasp_transform shape (4, 4), got {g.shape}")

        xw, yw, zw, phi_yaw, psi_torch, alpha_work, beta_travel, gamma_x, gamma_y = (
            float(val) for val in r
        )

        # Part seam frame columns are [tangent, binormal, pool_normal] with det == +1.
        r_part_seam = np.column_stack([sample.tangent, sample.binormal, sample.pool_normal])
        # When gamma_x == gamma_y == 0, pool_normal maps identically onto world +Z (PA flat weld).
        r_world_seam = rot_z(phi_yaw) @ rot_x(gamma_x) @ rot_y(gamma_y)
        r_world_part = r_world_seam @ r_part_seam.T

        p_world_seam = np.array([xw, yw, zw], dtype=np.float64)
        p_world_part = p_world_seam - r_world_part @ np.asarray(sample.pos_mm, dtype=np.float64)
        t_world_part = make_tf(r_world_part, p_world_part)

        t_world_flange1 = t_world_part @ inv_tf(g)

        # Beam +Z points into the molten pool (-pool_normal) with work/travel tilt and torch spin.
        r_world_tcp2 = r_world_seam @ rot_x(alpha_work) @ rot_y(beta_travel) @ _R_X_PI @ rot_z(psi_torch)
        t_world_tcp2 = make_tf(r_world_tcp2, p_world_seam)

        return t_world_part, t_world_flange1, t_world_tcp2

    def relative_pose_error(
        self,
        q1_rad: np.ndarray,
        q2_rad: np.ndarray,
        sample: SeamSample,
        grasp_transform: np.ndarray,
        r_vec: np.ndarray,
    ) -> tuple[float, float]:
        """Return closed-chain relative ``(pos_err_mm, ori_err_deg)`` between part and laser TCP."""
        g = np.asarray(grasp_transform, dtype=np.float64)
        t_world_part_des, _, t_world_tcp2_des = self.redundancy_to_world_targets(sample, g, r_vec)
        t_part_tcp2_des = inv_tf(t_world_part_des) @ t_world_tcp2_des

        t_world_part_act = self.rob1.fk_flange(q1_rad) @ g
        t_world_tcp2_act = self.rob2.fk_tcp(q2_rad, self.cfg.laser_head)
        t_part_tcp2_act = inv_tf(t_world_part_act) @ t_world_tcp2_act

        pos_err_mm = float(np.linalg.norm(t_part_tcp2_act[:3, 3] - t_part_tcp2_des[:3, 3]))
        ori_vec = rot_to_so3_vec(t_part_tcp2_des[:3, :3].T @ t_part_tcp2_act[:3, :3])
        ori_err_deg = math.degrees(float(np.linalg.norm(ori_vec)))
        return pos_err_mm, ori_err_deg

    def relative_jacobian(self, q1_rad: np.ndarray, q2_rad: np.ndarray) -> np.ndarray:
        """Return 6x12 closed-chain relative Jacobian in the world frame (meters/rad).

        Maps ``[dq1; dq2]`` to the relative velocity twist of ``tcp2`` with respect to
        the workpiece held by ROB_1, evaluated instantaneously at ``p_tcp2``.
        """
        t1 = self.rob1.fk_flange(q1_rad)
        t2 = self.rob2.fk_tcp(q2_rad, self.cfg.laser_head)
        r_m = (t2[:3, 3] - t1[:3, 3]) * 1e-3

        j1 = self.rob1.jacobian_geometric(q1_rad, self._flange1_tool, char_length_m=1.0)
        j2 = self.rob2.jacobian_geometric(q2_rad, self.cfg.laser_head, char_length_m=1.0)

        # Shift ROB_1 twist from flange1 origin to the coincident weld point p_tcp2.
        j1_at_tcp2 = j1.copy()
        j1_at_tcp2[:3, :] = j1[:3, :] - skew(r_m) @ j1[3:, :]
        return np.hstack([-j1_at_tcp2, j2])

    def gravity_deviation_deg(
        self,
        q1_rad: np.ndarray,
        sample: SeamSample,
        grasp_transform: np.ndarray,
    ) -> float:
        """Return angular deviation (deg) of the world molten-pool normal from world +Z."""
        g = np.asarray(grasp_transform, dtype=np.float64)
        t_world_part = self.rob1.fk_flange(q1_rad) @ g
        n_world = t_world_part[:3, :3] @ np.asarray(sample.pool_normal, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_world))
        if n_norm < 1e-12:
            raise ValueError("sample.pool_normal must be non-zero")
        return math.degrees(
            math.atan2(math.hypot(float(n_world[0]), float(n_world[1])), float(n_world[2]))
        )
