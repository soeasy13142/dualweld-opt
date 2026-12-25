"""Unit and regression tests for Task 4: 4-class 3D collision & continuous sweep engine."""

from __future__ import annotations

import math

import numpy as np

from dualweld_opt.collision import (
    Capsule,
    DualArmCollisionChecker,
    capsule_capsule_distance_batch,
    capsule_mesh_distance,
)
from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    build_builtin_weldment,
    build_seam_curve,
    extract_seam_from_dual_mesh,
)
from dualweld_opt.kinematics import DualArmClosedChain
from dualweld_opt.models import CollisionReport, ToolSpec

EXPECTED_CLASSES = {"arm_arm", "torch_part", "arm2_part", "env"}


def _identity_tool() -> ToolSpec:
    return ToolSpec(
        name="tFlange1",
        tcp_pos_mm=(0.0, 0.0, 0.0),
        tcp_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
        mass_kg=1.0,
        cog_mm=(0.0, 0.0, 0.0),
        standoff_mm=0.0,
    )


def _extract_case2_seam():
    asset = build_builtin_weldment("case2_oblique_saddle45")
    loops = extract_seam_from_dual_mesh(asset.part_meshes[0], asset.part_meshes[1], closed_hint=True)
    pts, nrms, dihs = loops[0]
    seam = build_seam_curve(pts, nrms, dihs, closed=True, num_samples=120, seam_id="seam_0")
    return asset, seam


def test_capsule_capsule_exact_distance_and_penetration() -> None:
    caps_a = [
        Capsule(np.array([0.0, 0.0, 0.0]), np.array([100.0, 0.0, 0.0]), 10.0, "par_a"),
        Capsule(np.array([0.0, 0.0, 0.0]), np.array([100.0, 0.0, 0.0]), 15.0, "skew_a"),
        Capsule(np.array([0.0, 0.0, 0.0]), np.array([100.0, 0.0, 0.0]), 20.0, "pen_a"),
        Capsule(np.array([50.0, 50.0, 0.0]), np.array([50.0, 50.0, 0.0]), 12.0, "sphere_a"),
    ]
    caps_b = [
        # Parallel overlapping with centerline gap 35 mm -> surface gap 35 - 10 - 5 = 20 mm
        Capsule(np.array([20.0, 35.0, 0.0]), np.array([80.0, 35.0, 0.0]), 5.0, "par_overlap"),
        # Parallel shifted past endpoint: closest pair (100,0,0) and (130,40,0) -> center dist 50
        Capsule(np.array([130.0, 40.0, 0.0]), np.array([200.0, 40.0, 0.0]), 8.0, "par_offset"),
        # Skew crossing lines along Y at x=50, z=25 -> center dist 25
        Capsule(np.array([50.0, -40.0, 25.0]), np.array([50.0, 40.0, 25.0]), 7.0, "skew_b"),
        # Intersecting axes at (50,0,0) -> center dist 0, max penetration
        Capsule(np.array([50.0, -30.0, 0.0]), np.array([50.0, 30.0, 0.0]), 11.0, "cross_b"),
        # Collinear overlapping segment along X -> center dist 0
        Capsule(np.array([30.0, 0.0, 0.0]), np.array([120.0, 0.0, 0.0]), 6.0, "collinear_b"),
        # Degenerate point capsule
        Capsule(np.array([50.0, 50.0, 30.0]), np.array([50.0, 50.0, 30.0]), 10.0, "sphere_b"),
    ]

    d = capsule_capsule_distance_batch(caps_a, caps_b)
    assert d.shape == (len(caps_a), len(caps_b))

    # Row 0: par_a (r=10)
    assert abs(d[0, 0] - (35.0 - 10.0 - 5.0)) < 1e-6
    assert abs(d[0, 1] - (50.0 - 10.0 - 8.0)) < 1e-6
    assert abs(d[0, 2] - (25.0 - 10.0 - 7.0)) < 1e-6
    assert abs(d[0, 3] - (0.0 - 10.0 - 11.0)) < 1e-6
    assert abs(d[0, 4] - (0.0 - 10.0 - 6.0)) < 1e-6
    assert abs(d[0, 5] - (math.hypot(50.0, 30.0) - 10.0 - 10.0)) < 1e-6

    # Row 1: skew_a (r=15) vs skew_b (r=7) at center dist 25 -> 3.0 mm
    assert abs(d[1, 2] - 3.0) < 1e-6
    # Row 2: pen_a (r=20) vs skew_b (r=7) at center dist 25 -> -2.0 mm (penetration)
    assert abs(d[2, 2] - (-2.0)) < 1e-6
    assert abs(d[2, 3] - (-31.0)) < 1e-6
    # Row 3: sphere_a (r=12) vs sphere_b (r=10) at center dist 30 -> 8.0 mm
    assert abs(d[3, 5] - 8.0) < 1e-6
    # Sphere vs par_a: closest point on [0,100]x{0}x{0} is (50,0,0), center dist 50
    assert abs(d[3, 0] - (math.hypot(0.0, 15.0) - 12.0 - 5.0)) < 1e-6

    # Empty input matrix shapes
    assert capsule_capsule_distance_batch([], caps_b).shape == (0, len(caps_b))
    assert capsule_capsule_distance_batch(caps_a, []).shape == (len(caps_a), 0)

    # Verify capsule_mesh_distance exact value and exclude_center sphere filtering.
    # Fine grid plane on Z=0 so triangles right under origin have centroids inside radius 12 mm.
    xs = np.linspace(-30.0, 30.0, 21)
    ys = np.linspace(-30.0, 30.0, 21)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    faces = []
    nx = len(xs)
    for i in range(nx - 1):
        for j in range(nx - 1):
            idx = i * nx + j
            faces.append([idx, idx + 1, idx + nx + 1])
            faces.append([idx, idx + nx + 1, idx + nx])
    faces_arr = np.asarray(faces, dtype=np.int64)

    probe = Capsule(np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 20.0]), 5.0, "tip")
    d_raw = capsule_mesh_distance(probe, verts, faces_arr)
    assert abs(d_raw - (2.0 - 5.0)) < 1e-6  # penetrates Z=0 plane by 3 mm
    d_excl = capsule_mesh_distance(
        probe,
        verts,
        faces_arr,
        exclude_center=np.array([0.0, 0.0, 0.0]),
        exclude_radius_mm=12.0,
    )
    assert d_excl > (12.0 - 5.0) - 1.5  # nearest remaining triangle is beyond 12 mm hole


def test_torch_tip_exclusion_sphere_avoids_false_positive_at_weld_point() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset, seam = _extract_case2_seam()
    checker = DualArmCollisionChecker(cfg, chain, asset)
    flange_tool = _identity_tool()

    # Select the sample on the acute +X pocket side of the 45 deg oblique branch pipe.
    sample = max(seam.samples, key=lambda s: float(s.pos_mm[0]))

    # Nominal flat weld pose with 140 mm optical standoff: torch_part clearance must exceed 30 mm.
    valid_report: CollisionReport | None = None
    for z_w in (820.0, 860.0, 900.0):
        for phi in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0):
            for psi in np.linspace(-math.pi, math.pi, 9):
                r_vec = np.array([0.0, 0.0, z_w, phi, float(psi), 0.0, 0.0, 0.0, 0.0])
                _, t_fl1, t_tcp2 = chain.redundancy_to_world_targets(sample, asset.grasp_transform, r_vec)
                sols1 = [s for s in chain.rob1.solve_ik_8branch(t_fl1, flange_tool) if s.in_limits]
                sols2 = [s for s in chain.rob2.solve_ik_8branch(t_tcp2, cfg.laser_head) if s.in_limits]
                if not sols1 or not sols2:
                    continue
                rep = checker.check_state(
                    sols1[0].q_rad,
                    sols2[0].q_rad,
                    active_weld_pt_part=sample.pos_mm,
                )
                if rep.per_class_clearance_mm["torch_part"] > 30.0:
                    valid_report = rep
                    break
            if valid_report is not None:
                break
        if valid_report is not None:
            break

    assert valid_report is not None, "Expected a reachable nominal pose with torch_part clearance > 30 mm"
    assert set(valid_report.per_class_clearance_mm.keys()) == EXPECTED_CLASSES
    assert valid_report.per_class_clearance_mm["torch_part"] > 30.0

    # Tilt the laser head aggressively toward the 45 deg oblique branch pipe wall so the nozzle cone hits it.
    colliding_report: CollisionReport | None = None
    for alpha_deg in (-75.0, -60.0, -45.0, 45.0, 60.0, 75.0):
        for beta_deg in (-45.0, 0.0, 45.0):
            for phi in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0):
                r_vec = np.array(
                    [0.0, 0.0, 860.0, phi, 0.0, math.radians(alpha_deg), math.radians(beta_deg), 0.0, 0.0]
                )
                _, t_fl1, t_tcp2 = chain.redundancy_to_world_targets(sample, asset.grasp_transform, r_vec)
                sols1 = [s for s in chain.rob1.solve_ik_8branch(t_fl1, flange_tool) if s.in_limits]
                sols2 = [s for s in chain.rob2.solve_ik_8branch(t_tcp2, cfg.laser_head) if s.in_limits]
                if not sols1 or not sols2:
                    continue
                rep = checker.check_state(
                    sols1[0].q_rad,
                    sols2[0].q_rad,
                    active_weld_pt_part=sample.pos_mm,
                )
                if rep.is_collision and rep.pair_name.startswith("torch_part"):
                    colliding_report = rep
                    break
            if colliding_report is not None:
                break
        if colliding_report is not None:
            break

    assert colliding_report is not None, "Expected tilted laser head to hit 45 deg oblique branch pipe wall"
    assert colliding_report.is_collision is True
    assert colliding_report.per_class_clearance_mm["torch_part"] < 0.0
    assert colliding_report.pair_name.startswith("torch_part")
    p_a, p_b = colliding_report.closest_pts_world
    assert p_a.shape == (3,) and p_b.shape == (3,)
    assert np.all(np.isfinite(p_a)) and np.all(np.isfinite(p_b))


def test_arm_arm_and_env_collision_detection() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment("case1_ortho_saddle")
    checker = DualArmCollisionChecker(cfg, chain, asset)

    # 1) Crossed arms reaching straight into each other (weldment pitched away) -> arm_arm collision.
    # Exact coplanar crossing at J1=0 has centerline distance 0 -> min_clearance = -(85 + 110) = -195 mm.
    q1_cross = np.deg2rad([0.0, 35.0, -25.0, 0.0, -85.0, 0.0])
    q2_cross = np.deg2rad([0.0, 35.0, -25.0, 0.0, -70.0, 0.0])
    rep_arm = checker.check_state(q1_cross, q2_cross)
    assert set(rep_arm.per_class_clearance_mm.keys()) == EXPECTED_CLASSES
    assert rep_arm.is_collision is True
    assert rep_arm.per_class_clearance_mm["arm_arm"] < 0.0
    assert rep_arm.pair_name.startswith("arm_arm")
    p_a, p_b = rep_arm.closest_pts_world
    assert p_a.shape == (3,) and p_b.shape == (3,)
    assert np.all(np.isfinite(p_a)) and np.all(np.isfinite(p_b))
    assert np.allclose(p_a, p_b, atol=1e-6)
    assert abs(rep_arm.min_clearance_mm - (-195.0)) < 1e-4

    # Slight J1 offset yields non-zero centerline distance where ||p_b - p_a|| == |clearance|.
    q1_skew = np.deg2rad([5.0, 35.0, -25.0, 0.0, -85.0, 0.0])
    rep_arm_skew = checker.check_state(q1_skew, q2_cross)
    assert rep_arm_skew.is_collision is True
    assert rep_arm_skew.pair_name.startswith("arm_arm")
    sa, sb = rep_arm_skew.closest_pts_world
    assert abs(float(np.linalg.norm(sb - sa)) - abs(rep_arm_skew.min_clearance_mm)) < 1e-4

    # 2) Downward dive into the cell floor (Z = 0) with ROB_1 safely turned away -> env collision.
    q1_away = np.deg2rad([160.0, -35.0, -15.0, 0.0, -30.0, 0.0])
    q2_floor = np.deg2rad([0.0, 120.0, 30.0, 0.0, 20.0, 0.0])
    rep_floor = checker.check_state(q1_away, q2_floor)
    assert rep_floor.is_collision is True
    assert rep_floor.per_class_clearance_mm["env"] < 0.0
    assert rep_floor.pair_name.startswith("env:")
    assert "floor" in rep_floor.pair_name
    fa, fb = rep_floor.closest_pts_world
    assert np.all(np.isfinite(fa)) and np.all(np.isfinite(fb))
    assert abs(float(np.linalg.norm(fb - fa)) - abs(rep_floor.min_clearance_mm)) < 1e-4

    # 3) Horizontal outreach beyond cell safety fence wall (Y < -1800 mm, well above floor) -> env fence collision.
    q1_fence = np.deg2rad([180.0, 60.0, -55.0, 0.0, -25.0, 0.0])
    q2_safe = np.deg2rad([180.0, -35.0, -15.0, 0.0, -25.0, 0.0])
    rep_fence = checker.check_state(q1_fence, q2_safe)
    assert rep_fence.is_collision is True
    assert rep_fence.per_class_clearance_mm["env"] < 0.0
    assert "fence" in rep_fence.pair_name
    wa, wb = rep_fence.closest_pts_world
    assert np.all(np.isfinite(wa)) and np.all(np.isfinite(wb))
    assert abs(float(np.linalg.norm(wb - wa)) - abs(rep_fence.min_clearance_mm)) < 1e-4

    # 4) Verify arm2_part reports a collision when ROB_2 links cut through the weldment.
    q1_hold = np.deg2rad([0.0, 5.0, -15.0, 0.0, 25.0, 0.0])
    q2_cut = np.deg2rad([0.0, 35.0, -20.0, 0.0, 0.0, 0.0])
    rep_a2p = checker.check_state(q1_hold, q2_cut)
    assert math.isfinite(rep_a2p.per_class_clearance_mm["arm2_part"])
    assert rep_a2p.per_class_clearance_mm["arm2_part"] < 0.0
    assert rep_a2p.pair_name.startswith("arm2_part:")


def test_review_focus_3_swept_interpolation_catches_mid_segment_collision() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment("case1_ortho_saddle")
    checker = DualArmCollisionChecker(cfg, chain, asset)

    # ROB_1 holds the weldment centered forward along +Y; ROB_2 starts cleanly left (J1=-65 deg)
    # and ends cleanly right (J1=+65 deg) so both discrete endpoints clear by > 40 mm,
    # while the linear joint-space sweep passes straight through the weldment / ROB_1.
    q1_hold = np.deg2rad([0.0, 10.0, -20.0, 0.0, 20.0, 0.0])
    q2_start = np.deg2rad([-65.0, 20.0, -25.0, 0.0, 15.0, 0.0])
    q2_end = np.deg2rad([65.0, 20.0, -25.0, 0.0, 15.0, 0.0])

    rep_start = checker.check_state(q1_hold, q2_start)
    rep_end = checker.check_state(q1_hold, q2_end)
    assert rep_start.is_collision is False
    assert rep_end.is_collision is False
    assert rep_start.min_clearance_mm > 40.0, f"start clearance={rep_start.min_clearance_mm:.2f}"
    assert rep_end.min_clearance_mm > 40.0, f"end clearance={rep_end.min_clearance_mm:.2f}"

    traj = np.vstack([np.concatenate([q1_hold, q2_start]), np.concatenate([q1_hold, q2_end])])
    rep_sweep = checker.verify_trajectory_clearance(
        traj,
        max_joint_step_deg=1.5,
        max_seam_step_mm=3.0,
    )
    assert rep_sweep.is_collision is True
    assert rep_sweep.min_clearance_mm < 0.0
    assert set(rep_sweep.per_class_clearance_mm.keys()) == EXPECTED_CLASSES
    assert np.all(np.isfinite(rep_sweep.closest_pts_world[0]))
    assert np.all(np.isfinite(rep_sweep.closest_pts_world[1]))

    # Verify max_seam_step_mm also drives dense subdivision when joint step is 0 deg.
    q1_park = np.deg2rad([170.0, -35.0, -20.0, 0.0, -30.0, 0.0])
    q2_park = np.deg2rad([170.0, -35.0, -20.0, 0.0, -30.0, 0.0])
    traj_tiny = np.vstack([np.concatenate([q1_park, q2_park]), np.concatenate([q1_park, q2_park])])
    seam_pts = np.array([[0.0, 0.0, 0.0], [18.0, 0.0, 0.0]], dtype=np.float64)
    sampled_weld_pts: list[np.ndarray | None] = []
    orig_check = checker.check_state

    def _spy(q1: np.ndarray, q2: np.ndarray, *, active_weld_pt_part: np.ndarray | None = None):
        sampled_weld_pts.append(active_weld_pt_part)
        return orig_check(q1, q2, active_weld_pt_part=active_weld_pt_part)

    checker.check_state = _spy  # type: ignore[method-assign]
    try:
        rep_seam = checker.verify_trajectory_clearance(
            traj_tiny,
            active_weld_pts_part=seam_pts,
            max_joint_step_deg=1.5,
            max_seam_step_mm=3.0,
        )
    finally:
        checker.check_state = orig_check  # type: ignore[method-assign]
    # 18.0 mm / 3.0 mm = 6 sub-intervals -> 7 total evaluations (including endpoint).
    assert len(sampled_weld_pts) == 7
    assert rep_seam.is_collision is False
    assert rep_seam.min_clearance_mm > 0.0


def test_own_pedestal_env_collision_detection() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment("case1_ortho_saddle")
    checker = DualArmCollisionChecker(cfg, chain, asset)

    # Zero pose must remain clear of both arms' own base pedestals (Link 2 excluded at shoulder).
    q0 = np.zeros(6, dtype=np.float64)
    rep_zero = checker.check_state(q0, q0)
    assert rep_zero.per_class_clearance_mm["env"] > 200.0

    # Fold ROB_1's moving weldment backward into pedestal_rob1 -> env collision.
    q1_fold = np.deg2rad([0.0, -40.0, 55.0, 0.0, 100.0, 0.0])
    q2_park = np.deg2rad([170.0, -35.0, -20.0, 0.0, -30.0, 0.0])
    rep_w_ped1 = checker.check_state(q1_fold, q2_park)
    assert rep_w_ped1.is_collision is True
    assert rep_w_ped1.per_class_clearance_mm["env"] < 0.0
    assert rep_w_ped1.pair_name == "env:weldment:pedestal_rob1"
    pa, pb = rep_w_ped1.closest_pts_world
    assert np.all(np.isfinite(pa)) and np.all(np.isfinite(pb))

    # Fold ROB_2's distal laser head backward into pedestal_rob2 -> env collision.
    q1_park = np.deg2rad([170.0, -35.0, -20.0, 0.0, -30.0, 0.0])
    q2_fold = np.deg2rad([0.0, -80.0, 65.0, 0.0, 100.0, 0.0])
    rep_t_ped2 = checker.check_state(q1_park, q2_fold)
    assert rep_t_ped2.is_collision is True
    assert rep_t_ped2.per_class_clearance_mm["env"] < 0.0
    assert rep_t_ped2.pair_name == "env:rob2_laser_nozzle_cone:pedestal_rob2"
    ta, tb = rep_t_ped2.closest_pts_world
    assert np.all(np.isfinite(ta)) and np.all(np.isfinite(tb))

