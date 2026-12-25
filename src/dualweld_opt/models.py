"""Strongly typed configuration and runtime data contracts for DualWeld-Opt."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REQUIRED_DH_KEYS = frozenset({"d1", "a1", "a2", "a3", "d4", "d6"})
_QUAT_NORM_TOL = 1e-3

Float3 = tuple[float, float, float]
Float4 = tuple[float, float, float, float]
Float6 = tuple[float, float, float, float, float, float]
Int4 = tuple[int, int, int, int]
Int6 = tuple[int, int, int, int, int, int]


def _check_finite_tuple(values: tuple[float, ...], field_name: str) -> tuple[float, ...]:
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"{field_name}[{idx}] must be finite, got {val}")
    return values


class CapsuleSpec(BaseModel):
    """Collision capsule defined in a tool or link local frame (millimeters)."""

    model_config = ConfigDict(extra="forbid")

    p0_mm: Float3
    p1_mm: Float3
    radius_mm: float
    name: str

    @field_validator("p0_mm", "p1_mm")
    @classmethod
    def _validate_endpoints(cls, value: Float3) -> Float3:
        _check_finite_tuple(value, "capsule endpoint")
        return value

    @field_validator("radius_mm")
    @classmethod
    def _validate_radius(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"radius_mm must be finite and > 0, got {value}")
        return value


class RobotSpec(BaseModel):
    """Parametric 6-DOF spherical-wrist industrial robot specification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    dh_mm: dict[str, float]
    joint_lower_deg: Float6
    joint_upper_deg: Float6
    vel_limit_deg_s: Float6
    acc_limit_deg_s2: Float6
    link_radii_mm: Float6
    joint_sign_override: Int6 = (1, 1, 1, 1, 1, 1)
    joint_offset_deg: Float6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @field_validator("dh_mm")
    @classmethod
    def _validate_dh_mm(cls, value: dict[str, float]) -> dict[str, float]:
        missing = sorted(REQUIRED_DH_KEYS - set(value.keys()))
        if missing:
            raise ValueError(f"dh_mm is missing required keys: {missing}")
        for key, param in value.items():
            if not math.isfinite(param):
                raise ValueError(f"dh_mm[{key!r}] must be finite, got {param}")
        return value

    @field_validator("vel_limit_deg_s")
    @classmethod
    def _validate_vel_limits(cls, value: Float6) -> Float6:
        for idx, limit in enumerate(value):
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError(f"vel_limit_deg_s[{idx}] must be > 0, got {limit}")
        return value

    @field_validator("acc_limit_deg_s2")
    @classmethod
    def _validate_acc_limits(cls, value: Float6) -> Float6:
        for idx, limit in enumerate(value):
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError(f"acc_limit_deg_s2[{idx}] must be > 0, got {limit}")
        return value

    @field_validator("link_radii_mm")
    @classmethod
    def _validate_link_radii(cls, value: Float6) -> Float6:
        for idx, radius in enumerate(value):
            if not math.isfinite(radius) or radius <= 0.0:
                raise ValueError(f"link_radii_mm[{idx}] must be > 0, got {radius}")
        return value

    @field_validator("joint_sign_override")
    @classmethod
    def _validate_joint_signs(cls, value: Int6) -> Int6:
        for idx, sign in enumerate(value):
            if sign not in (-1, 1):
                raise ValueError(f"joint_sign_override[{idx}] must be -1 or 1, got {sign}")
        return value

    @field_validator("joint_offset_deg")
    @classmethod
    def _validate_joint_offsets(cls, value: Float6) -> Float6:
        _check_finite_tuple(value, "joint_offset_deg")
        return value

    @model_validator(mode="after")
    def _validate_joint_limits(self) -> RobotSpec:
        for idx, (lo, hi) in enumerate(zip(self.joint_lower_deg, self.joint_upper_deg, strict=True)):
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
                raise ValueError(
                    f"joint_lower_deg[{idx}] ({lo}) must be strictly less than "
                    f"joint_upper_deg[{idx}] ({hi})"
                )
        return self


class ToolSpec(BaseModel):
    """End-effector TCP, payload, and collision geometry specification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    tcp_pos_mm: Float3
    tcp_quat_wxyz: Float4
    mass_kg: float
    cog_mm: Float3
    standoff_mm: float = 0.0
    collision_capsules: list[CapsuleSpec] = Field(default_factory=list)

    @field_validator("tcp_pos_mm", "cog_mm")
    @classmethod
    def _validate_vec3(cls, value: Float3) -> Float3:
        _check_finite_tuple(value, "tool vector")
        return value

    @field_validator("tcp_quat_wxyz")
    @classmethod
    def _validate_quaternion(cls, value: Float4) -> Float4:
        _check_finite_tuple(value, "tcp_quat_wxyz")
        norm = math.sqrt(sum(c * c for c in value))
        if abs(norm - 1.0) > _QUAT_NORM_TOL:
            raise ValueError(
                f"tcp_quat_wxyz must be a unit quaternion (norm={norm:.6f}, tol={_QUAT_NORM_TOL})"
            )
        return value

    @field_validator("mass_kg")
    @classmethod
    def _validate_mass(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"mass_kg must be finite and > 0, got {value}")
        return value

    @field_validator("standoff_mm")
    @classmethod
    def _validate_standoff(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"standoff_mm must be finite and >= 0, got {value}")
        return value


class BasePose(BaseModel):
    """Robot base placement in the cell world frame."""

    model_config = ConfigDict(extra="forbid")

    pos_mm: Float3
    rz_deg: float

    @field_validator("pos_mm")
    @classmethod
    def _validate_pos(cls, value: Float3) -> Float3:
        _check_finite_tuple(value, "pos_mm")
        return value

    @field_validator("rz_deg")
    @classmethod
    def _validate_rz(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"rz_deg must be finite, got {value}")
        return value


class ProcessSpec(BaseModel):
    """High-speed laser welding process parameters and safety margins."""

    model_config = ConfigDict(extra="forbid")

    weld_speed_mm_s: float = 120.0
    max_gravity_dev_deg: float = 10.0
    min_q5_deg: float = 5.0
    tip_exclusion_radius_mm: float = 12.0
    zone_radius_mm: float = 0.4
    max_work_angle_deg: float = 20.0
    max_travel_angle_deg: float = 15.0

    @field_validator("weld_speed_mm_s")
    @classmethod
    def _validate_weld_speed(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"weld_speed_mm_s must be > 0, got {value}")
        return value

    @field_validator("min_q5_deg")
    @classmethod
    def _validate_min_q5(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"min_q5_deg must be > 0, got {value}")
        return value

    @field_validator("zone_radius_mm")
    @classmethod
    def _validate_zone_radius(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0 or value > 0.5:
            raise ValueError(f"zone_radius_mm must satisfy 0 < r <= 0.5, got {value}")
        return value

    @field_validator("max_gravity_dev_deg", "tip_exclusion_radius_mm", "max_work_angle_deg", "max_travel_angle_deg")
    @classmethod
    def _validate_non_negative(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"process margin must be finite and >= 0, got {value}")
        return value


class CellConfig(BaseModel):
    """Complete dual-arm MultiMove workcell specification."""

    model_config = ConfigDict(extra="forbid")

    rob1: RobotSpec
    rob2: RobotSpec
    base1: BasePose
    base2: BasePose
    gripper: ToolSpec
    laser_head: ToolSpec
    process: ProcessSpec
    acc_set_pct: tuple[int, int] = (60, 60)

    @field_validator("acc_set_pct")
    @classmethod
    def _validate_acc_set(cls, value: tuple[int, int]) -> tuple[int, int]:
        acc, ramp = value
        if not (1 <= acc <= 100 and 1 <= ramp <= 100):
            raise ValueError(f"acc_set_pct entries must be within [1, 100], got {value}")
        return value


class SeamSample(BaseModel):
    """Single framed sample along a 3D welding seam in the part frame."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    s_mm: float
    s_norm: float
    pos_mm: np.ndarray
    tangent: np.ndarray
    binormal: np.ndarray
    pool_normal: np.ndarray
    dihedral_rad: float
    curvature_inv_mm: float


class SeamCurve(BaseModel):
    """Arc-length parameterized C2 seam curve with Bishop parallel-transport frames."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    seam_id: str
    closed: bool
    total_length_mm: float
    samples: list[SeamSample]
    points_mm: np.ndarray
    tangents: np.ndarray
    binormals: np.ndarray
    pool_normals: np.ndarray
    dihedrals_rad: np.ndarray
    curvatures_inv_mm: np.ndarray


class CollisionReport(BaseModel):
    """Multi-body minimum clearance report across all 4 collision classes."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    is_collision: bool
    min_clearance_mm: float
    pair_name: str
    closest_pts_world: tuple[np.ndarray, np.ndarray]
    per_class_clearance_mm: dict[str, float]


class DualArmState(BaseModel):
    """Instantaneous 12-DOF dual-arm joint state with optional ABB confdata."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    q1_rad: np.ndarray
    q2_rad: np.ndarray
    conf1: Int4 | None = None
    conf2: Int4 | None = None


class DualTrajectory(BaseModel):
    """Joint-space 12-DOF trajectory segment with quality and safety telemetry."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    segment_type: Literal["weld", "approach", "retract", "transition", "unwind"]
    seam_id: str
    s_grid: np.ndarray
    q_traj_rad: np.ndarray
    seam_points_part_mm: np.ndarray | None = None
    world_part_poses: np.ndarray | None = None
    world_tcp2_poses: np.ndarray | None = None
    r_traj: np.ndarray | None = None
    conf1: Int4 | None = None
    conf2: Int4 | None = None
    closed: bool = False
    winding_k1: int = 0
    max_pos_err_mm: float = 0.0
    max_ori_err_deg: float = 0.0
    min_clearance_mm: float = 0.0
    min_sigma: float = 0.0
    min_abs_q5_deg: float = 0.0
    max_gravity_dev_deg: float = 0.0
    rms_gravity_dev_deg: float = 0.0
    rms_acc_rad_s2: float = 0.0
    rms_jerk_rad_s3: float = 0.0
    feasible: bool = True


class ToppResult(BaseModel):
    """Coupled 12-DOF TOPP-RA time-optimal parameterization and bottleneck attribution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    segment_type: str
    seam_id: str
    s_grid: np.ndarray
    t_grid: np.ndarray
    s_dot: np.ndarray
    s_ddot: np.ndarray
    q_vel_rad_s: np.ndarray
    q_acc_rad_s2: np.ndarray
    rel_tcp_speed_mm_s: np.ndarray
    bottleneck_labels: list[str]
    const_speed_retention_pct: float
    total_time_s: float
    target_weld_speed_mm_s: float | None = None


class BenchmarkMetrics(BaseModel):
    """Per-(case, method) ablation summary metrics."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    case_id: str
    method: str
    feasible: bool
    collision_free: bool
    min_clearance_mm: float
    max_gravity_dev_deg: float
    rms_gravity_dev_deg: float
    max_pos_err_mm: float
    max_ori_err_deg: float
    min_sigma: float
    min_abs_q5_deg: float
    rms_acc_rad_s2: float
    rms_jerk_rad_s3: float
    const_speed_retention_pct: float
    total_time_s: float
    solve_time_s: float
    vc_time_s: float | None = None
