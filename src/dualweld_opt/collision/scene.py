"""4-class 3D multi-body collision checker and continuous sweep verifier."""

from __future__ import annotations

import math

import numpy as np

from dualweld_opt.collision.primitives import (
    Capsule,
    TriangleMeshCache,
    capsule_cached_mesh_closest,
    capsule_capsule_closest_batch,
    segment_aabb_lower_bound_sq,
)
from dualweld_opt.geometry.weldments import WeldmentAsset
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import inv_tf
from dualweld_opt.models import CapsuleSpec, CellConfig, CollisionReport

COLLISION_CLASSES = ("arm_arm", "torch_part", "arm2_part", "env")

# Safety fence bounds in cell world frame (mm), matching a dual-arm IRB 2600 + 1600 cell.
_DEFAULT_FENCE_X_MM = (-1600.0, 1600.0)
_DEFAULT_FENCE_Y_MM = (-1800.0, 1800.0)


def _transform_point(tf: np.ndarray, pt: np.ndarray) -> np.ndarray:
    return tf[:3, :3] @ pt + tf[:3, 3]


def _make_tool_capsules(
    specs: list[CapsuleSpec],
    tf_world_flange: np.ndarray,
    prefix: str,
) -> list[Capsule]:
    rot = tf_world_flange[:3, :3]
    pos = tf_world_flange[:3, 3]
    out: list[Capsule] = []
    for spec in specs:
        p0 = rot @ np.asarray(spec.p0_mm, dtype=np.float64) + pos
        p1 = rot @ np.asarray(spec.p1_mm, dtype=np.float64) + pos
        out.append(Capsule(p0=p0, p1=p1, radius_mm=spec.radius_mm, name=f"{prefix}_{spec.name}"))
    return out


def _make_arm_link_capsules(
    frames: list[np.ndarray],
    radii_mm: tuple[float, float, float, float, float, float],
    prefix: str,
) -> list[Capsule]:
    """Build 6 link capsules from ``fk_link_frames`` output ``[base, J1, J2, J3, J4, J5, J6]``."""
    pts = [f[:3, 3] for f in frames]
    # Link 1 spans J1/base -> J2 shoulder; Link 6 is a flange-centered sphere.
    segments = (
        (pts[1], pts[2]),
        (pts[2], pts[3]),
        (pts[3], pts[4]),
        (pts[4], pts[5]),
        (pts[5], pts[6]),
        (pts[6], pts[6]),
    )
    return [
        Capsule(p0=p0, p1=p1, radius_mm=float(r), name=f"{prefix}_link{idx}")
        for idx, ((p0, p1), r) in enumerate(zip(segments, radii_mm, strict=True), start=1)
    ]


def _capsule_axis_plane_clearance(
    cap: Capsule,
    axis: int,
    bound: float,
    keep_above: bool,
    plane_name: str,
) -> tuple[float, str, np.ndarray, np.ndarray]:
    """Signed clearance between a capsule and an axis-aligned half-space boundary plane."""
    if keep_above:
        p_ext = cap.p0 if cap.p0[axis] <= cap.p1[axis] else cap.p1
        clearance = (float(p_ext[axis]) - cap.radius_mm) - bound
        pt_cap = p_ext.copy()
        pt_cap[axis] -= cap.radius_mm
    else:
        p_ext = cap.p0 if cap.p0[axis] >= cap.p1[axis] else cap.p1
        clearance = bound - (float(p_ext[axis]) + cap.radius_mm)
        pt_cap = p_ext.copy()
        pt_cap[axis] += cap.radius_mm

    pt_plane = p_ext.copy()
    pt_plane[axis] = bound
    return clearance, f"env:{cap.name}:{plane_name}", pt_cap, pt_plane


def _points_axis_plane_clearance(
    verts_world: np.ndarray,
    axis: int,
    bound: float,
    keep_above: bool,
    obj_name: str,
    plane_name: str,
) -> tuple[float, str, np.ndarray, np.ndarray]:
    """Signed clearance between mesh vertices and an axis-aligned boundary plane."""
    col = verts_world[:, axis]
    if keep_above:
        idx = int(np.argmin(col))
        clearance = float(col[idx]) - bound
    else:
        idx = int(np.argmax(col))
        clearance = bound - float(col[idx])

    pt_obj = verts_world[idx].copy()
    pt_plane = pt_obj.copy()
    pt_plane[axis] = bound
    return clearance, f"env:{obj_name}:{plane_name}", pt_obj, pt_plane


class DualArmCollisionChecker:
    """4-class 3D multi-body collision checker with cached part-local mesh queries."""

    def __init__(
        self,
        cfg: CellConfig,
        closed_chain: DualArmClosedChain,
        weldment: WeldmentAsset,
        *,
        fence_x_mm: tuple[float, float] = _DEFAULT_FENCE_X_MM,
        fence_y_mm: tuple[float, float] = _DEFAULT_FENCE_Y_MM,
    ) -> None:
        self.cfg = cfg
        self.closed_chain = closed_chain
        self.weldment = weldment
        self.fence_x_mm = fence_x_mm
        self.fence_y_mm = fence_y_mm

        self._grasp_tf = np.asarray(weldment.grasp_transform, dtype=np.float64)
        self._mesh_cache = TriangleMeshCache(
            weldment.mesh_combined.vertices,
            weldment.mesh_combined.faces,
        )
        self._tip_exclusion_radius_mm = float(cfg.process.tip_exclusion_radius_mm)

        # Static opposite-robot base pedestal cylinders mounted at Z = 0 up to shoulder height d1.
        b1 = np.asarray(cfg.base1.pos_mm, dtype=np.float64)
        b2 = np.asarray(cfg.base2.pos_mm, dtype=np.float64)
        self._pedestal_rob1 = Capsule(
            p0=np.array([b1[0], b1[1], 0.0], dtype=np.float64),
            p1=np.array([b1[0], b1[1], float(cfg.rob1.dh_mm["d1"])], dtype=np.float64),
            radius_mm=float(cfg.rob1.link_radii_mm[0]),
            name="pedestal_rob1",
        )
        self._pedestal_rob2 = Capsule(
            p0=np.array([b2[0], b2[1], 0.0], dtype=np.float64),
            p1=np.array([b2[0], b2[1], float(cfg.rob2.dh_mm["d1"])], dtype=np.float64),
            radius_mm=float(cfg.rob2.link_radii_mm[0]),
            name="pedestal_rob2",
        )
        self._env_planes = (
            (2, 0.0, True, "floor"),
            (0, float(fence_x_mm[0]), True, "fence_x_neg"),
            (0, float(fence_x_mm[1]), False, "fence_x_pos"),
            (1, float(fence_y_mm[0]), True, "fence_y_neg"),
            (1, float(fence_y_mm[1]), False, "fence_y_pos"),
        )

    def _check_capsules_vs_part(
        self,
        caps_world: list[Capsule],
        t_world_part: np.ndarray,
        t_part_world: np.ndarray,
        cls_name: str,
        *,
        exclude_center: np.ndarray | None = None,
        exclude_radius_mm: float = 0.0,
    ) -> tuple[float, str, np.ndarray, np.ndarray]:
        rot_pw = t_part_world[:3, :3]
        pos_pw = t_part_world[:3, 3]
        rot_wp = t_world_part[:3, :3]
        pos_wp = t_world_part[:3, 3]
        bmin = self._mesh_cache.bbox_min
        bmax = self._mesh_cache.bbox_max

        # Transform capsules to part-local frame and order closest-first by AABB lower bound
        # so subsequent capsules skip narrow-phase math when they cannot beat best_dist.
        candidates: list[tuple[float, Capsule, np.ndarray, np.ndarray]] = []
        for cap in caps_world:
            p0_loc = rot_pw @ cap.p0 + pos_pw
            p1_loc = rot_pw @ cap.p1 + pos_pw
            lb_mm = math.sqrt(segment_aabb_lower_bound_sq(p0_loc, p1_loc, bmin, bmax)) - cap.radius_mm
            candidates.append((lb_mm, cap, p0_loc, p1_loc))
        candidates.sort(key=lambda item: item[0])

        best_dist = math.inf
        best_pair = f"{cls_name}:none:weldment"
        best_pa = np.zeros(3, dtype=np.float64)
        best_pb = np.zeros(3, dtype=np.float64)

        for lb_mm, cap, p0_loc, p1_loc in candidates:
            if lb_mm >= best_dist:
                break
            dist, pt_cap_loc, pt_mesh_loc = capsule_cached_mesh_closest(
                p0_loc,
                p1_loc,
                cap.radius_mm,
                self._mesh_cache,
                exclude_center=exclude_center,
                exclude_radius_mm=exclude_radius_mm,
                upper_bound_mm=best_dist,
            )
            if dist < best_dist:
                best_dist = dist
                best_pair = f"{cls_name}:{cap.name}:weldment"
                best_pa = rot_wp @ pt_cap_loc + pos_wp
                best_pb = rot_wp @ pt_mesh_loc + pos_wp

        return best_dist, best_pair, best_pa, best_pb

    def _check_env(
        self,
        rob1_links: list[Capsule],
        gripper_caps: list[Capsule],
        rob2_links: list[Capsule],
        laser_caps: list[Capsule],
        t_world_part: np.ndarray,
        t_part_world: np.ndarray,
    ) -> tuple[float, str, np.ndarray, np.ndarray]:
        best_dist = math.inf
        best_pair = "env:none:none"
        best_pa = np.zeros(3, dtype=np.float64)
        best_pb = np.zeros(3, dtype=np.float64)

        # Exclude static base-mounted Link 1 against the floor at Z=0 so valid poses never false-trigger.
        rob1_active = rob1_links[1:] + gripper_caps
        rob2_active = rob2_links[1:] + laser_caps

        for cap in rob1_active + rob2_active:
            for axis, bound, keep_above, plane_name in self._env_planes:
                d, pair, pa, pb = _capsule_axis_plane_clearance(cap, axis, bound, keep_above, plane_name)
                if d < best_dist:
                    best_dist, best_pair, best_pa, best_pb = d, pair, pa, pb

        # Still check base turret Link 1 against the outer safety fence walls.
        for cap in (rob1_links[0], rob2_links[0]):
            for axis, bound, keep_above, plane_name in self._env_planes[1:]:
                d, pair, pa, pb = _capsule_axis_plane_clearance(cap, axis, bound, keep_above, plane_name)
                if d < best_dist:
                    best_dist, best_pair, best_pa, best_pb = d, pair, pa, pb

        # Opposite robot pedestals against all active links/tools, plus each robot's own pedestal
        # against distal links (Links 3-6) and tools (excluding Link 2 attached at the shoulder).
        pedestal_checks = (
            (rob1_active, self._pedestal_rob2),
            (rob2_active, self._pedestal_rob1),
            (rob1_links[2:] + gripper_caps, self._pedestal_rob1),
            (rob2_links[2:] + laser_caps, self._pedestal_rob2),
        )
        for group, pedestal in pedestal_checks:
            d_mat, pa_mat, pb_mat = capsule_capsule_closest_batch(group, [pedestal])
            if d_mat.size > 0:
                idx = int(np.argmin(d_mat[:, 0]))
                d_val = float(d_mat[idx, 0])
                if d_val < best_dist:
                    best_dist = d_val
                    best_pair = f"env:{group[idx].name}:{pedestal.name}"
                    best_pa = pa_mat[idx, 0]
                    best_pb = pb_mat[idx, 0]

        # Moving weldment vertices vs floor and safety fence planes.
        rot_wp = t_world_part[:3, :3]
        pos_wp = t_world_part[:3, 3]
        verts_world = self._mesh_cache.vertices @ rot_wp.T + pos_wp
        for axis, bound, keep_above, plane_name in self._env_planes:
            d, pair, pa, pb = _points_axis_plane_clearance(
                verts_world, axis, bound, keep_above, "weldment", plane_name
            )
            if d < best_dist:
                best_dist, best_pair, best_pa, best_pb = d, pair, pa, pb

        # Moving weldment vs both stationary base pedestals (transformed into part-local frame).
        for pedestal in (self._pedestal_rob2, self._pedestal_rob1):
            ped_p0_loc = _transform_point(t_part_world, pedestal.p0)
            ped_p1_loc = _transform_point(t_part_world, pedestal.p1)
            d_wp, pt_ped_loc, pt_mesh_loc = capsule_cached_mesh_closest(
                ped_p0_loc,
                ped_p1_loc,
                pedestal.radius_mm,
                self._mesh_cache,
                upper_bound_mm=best_dist,
            )
            if d_wp < best_dist:
                best_dist = d_wp
                best_pair = f"env:weldment:{pedestal.name}"
                best_pa = _transform_point(t_world_part, pt_mesh_loc)
                best_pb = _transform_point(t_world_part, pt_ped_loc)

        return best_dist, best_pair, best_pa, best_pb

    def check_state(
        self,
        q1_rad: np.ndarray,
        q2_rad: np.ndarray,
        *,
        active_weld_pt_part: np.ndarray | None = None,
    ) -> CollisionReport:
        """Evaluate all 4 collision classes for a single 12-DOF state."""
        frames1 = self.closed_chain.rob1.fk_link_frames(q1_rad)
        frames2 = self.closed_chain.rob2.fk_link_frames(q2_rad)
        t_world_flange1 = frames1[6]
        t_world_flange2 = frames2[6]
        t_world_part = t_world_flange1 @ self._grasp_tf
        t_part_world = inv_tf(t_world_part)

        rob1_links = _make_arm_link_capsules(frames1, self.cfg.rob1.link_radii_mm, "rob1")
        rob2_links = _make_arm_link_capsules(frames2, self.cfg.rob2.link_radii_mm, "rob2")
        gripper_caps = _make_tool_capsules(
            self.cfg.gripper.collision_capsules, t_world_flange1, "rob1"
        )
        laser_caps = _make_tool_capsules(
            self.cfg.laser_head.collision_capsules, t_world_flange2, "rob2"
        )

        # Class 1: arm_arm (ROB_1 links + gripper vs ROB_2 links + laser head).
        group_a = rob1_links + gripper_caps
        group_b = rob2_links + laser_caps
        d_aa, pa_aa, pb_aa = capsule_capsule_closest_batch(group_a, group_b)
        flat_idx = int(np.argmin(d_aa))
        ia, ib = divmod(flat_idx, d_aa.shape[1])
        c_arm_arm = (
            float(d_aa[ia, ib]),
            f"arm_arm:{group_a[ia].name}:{group_b[ib].name}",
            pa_aa[ia, ib].copy(),
            pb_aa[ia, ib].copy(),
        )

        # Class 2: torch_part (laser head capsules vs weldment, excluding weld-pool sphere).
        excl_radius = self._tip_exclusion_radius_mm if active_weld_pt_part is not None else 0.0
        c_torch_part = self._check_capsules_vs_part(
            laser_caps,
            t_world_part,
            t_part_world,
            "torch_part",
            exclude_center=active_weld_pt_part,
            exclude_radius_mm=excl_radius,
        )

        # Class 3: arm2_part (ROB_2 Links 1-6 vs weldment).
        c_arm2_part = self._check_capsules_vs_part(
            rob2_links,
            t_world_part,
            t_part_world,
            "arm2_part",
        )

        # Class 4: env (active links + tools + weldment vs floor, opposite pedestals, fence walls).
        c_env = self._check_env(
            rob1_links,
            gripper_caps,
            rob2_links,
            laser_caps,
            t_world_part,
            t_part_world,
        )

        results = {
            "arm_arm": c_arm_arm,
            "torch_part": c_torch_part,
            "arm2_part": c_arm2_part,
            "env": c_env,
        }
        per_class = {cls: val[0] for cls, val in results.items()}
        worst_cls = min(COLLISION_CLASSES, key=lambda cls: results[cls][0])
        min_clearance_mm, pair_name, pt_a, pt_b = results[worst_cls]

        return CollisionReport(
            is_collision=min_clearance_mm <= 0.0,
            min_clearance_mm=min_clearance_mm,
            pair_name=pair_name,
            closest_pts_world=(pt_a, pt_b),
            per_class_clearance_mm=per_class,
        )

    def verify_trajectory_clearance(
        self,
        q_traj_rad: np.ndarray,
        active_weld_pts_part: np.ndarray | None = None,
        *,
        max_joint_step_deg: float = 1.5,
        max_seam_step_mm: float = 3.0,
    ) -> CollisionReport:
        """Sweep a 12-DOF trajectory with dense linear interpolation between waypoints."""
        q_traj = np.asarray(q_traj_rad, dtype=np.float64)
        if q_traj.ndim != 2 or q_traj.shape[1] != 12 or q_traj.shape[0] < 1:
            raise ValueError(f"Expected q_traj_rad shape (N>=1, 12), got {q_traj.shape}")
        if not math.isfinite(max_joint_step_deg) or max_joint_step_deg <= 0.0:
            raise ValueError(f"max_joint_step_deg must be > 0, got {max_joint_step_deg}")
        if not math.isfinite(max_seam_step_mm) or max_seam_step_mm <= 0.0:
            raise ValueError(f"max_seam_step_mm must be > 0, got {max_seam_step_mm}")

        n_pts = q_traj.shape[0]
        weld_pts: np.ndarray | None = None
        if active_weld_pts_part is not None:
            weld_pts = np.asarray(active_weld_pts_part, dtype=np.float64)
            if weld_pts.shape != (n_pts, 3):
                raise ValueError(
                    f"Expected active_weld_pts_part shape ({n_pts}, 3), got {weld_pts.shape}"
                )

        if n_pts == 1:
            pt0 = None if weld_pts is None else weld_pts[0]
            return self.check_state(q_traj[0, :6], q_traj[0, 6:], active_weld_pt_part=pt0)

        worst_per_class = {cls: math.inf for cls in COLLISION_CLASSES}
        worst_report: CollisionReport | None = None

        def _record(rep: CollisionReport) -> None:
            nonlocal worst_report
            for cls in COLLISION_CLASSES:
                val = rep.per_class_clearance_mm[cls]
                if val < worst_per_class[cls]:
                    worst_per_class[cls] = val
            if worst_report is None or rep.min_clearance_mm < worst_report.min_clearance_mm:
                worst_report = rep

        for i in range(n_pts - 1):
            q_a = q_traj[i]
            q_b = q_traj[i + 1]
            max_dq_deg = float(np.max(np.abs(np.rad2deg(q_b - q_a))))
            steps_joint = math.ceil(max_dq_deg / max_joint_step_deg)

            steps_seam = 0
            p_a = p_b = None
            if weld_pts is not None:
                p_a = weld_pts[i]
                p_b = weld_pts[i + 1]
                seam_delta = float(np.linalg.norm(p_b - p_a))
                steps_seam = math.ceil(seam_delta / max_seam_step_mm)

            n_sub = max(1, steps_joint, steps_seam)
            for k in range(n_sub):
                alpha = k / n_sub
                q_mid = q_a + alpha * (q_b - q_a)
                pt_mid = None if (p_a is None or p_b is None) else (p_a + alpha * (p_b - p_a))
                _record(self.check_state(q_mid[:6], q_mid[6:], active_weld_pt_part=pt_mid))

        # Check final endpoint explicitly so it is never skipped.
        pt_last = None if weld_pts is None else weld_pts[-1]
        _record(self.check_state(q_traj[-1, :6], q_traj[-1, 6:], active_weld_pt_part=pt_last))

        assert worst_report is not None
        return CollisionReport(
            is_collision=worst_report.min_clearance_mm <= 0.0,
            min_clearance_mm=worst_report.min_clearance_mm,
            pair_name=worst_report.pair_name,
            closest_pts_world=worst_report.closest_pts_world,
            per_class_clearance_mm=worst_per_class,
        )
