"""Unit and regression tests for 3D weldment geometry, seam extraction, and Bishop framing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import trimesh

from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    WeldmentAsset,
    build_builtin_weldment,
    build_seam_curve,
    export_weldment_stls,
    extract_seam_from_dual_mesh,
    extract_seam_from_single_mesh,
    load_external_weldment,
)
from dualweld_opt.models import SeamCurve


def _theoretical_saddle_length_and_max_kappa(
    r_main: float,
    r_branch: float,
    tilt_deg: float,
    n: int = 8192,
) -> tuple[float, float]:
    """Compute exact closed pipe-pipe saddle intersection length and max curvature."""
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    tilt = math.radians(tilt_deg)
    sin_t = math.sin(tilt)
    cos_t = math.cos(tilt)

    y = r_branch * np.sin(t)
    z = np.sqrt(r_main**2 - y**2)
    x = z * (sin_t / cos_t) + r_branch * np.cos(t) / cos_t
    pts = np.column_stack([x, y, z])

    diffs = np.roll(pts, -1, axis=0) - pts
    length = float(np.sum(np.linalg.norm(diffs, axis=1)))

    # Central finite differences for exact periodic curve derivatives.
    dt = 2.0 * math.pi / n
    vel = (np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)) / (2.0 * dt)
    acc = (np.roll(pts, -1, axis=0) - 2.0 * pts + np.roll(pts, 1, axis=0)) / (dt**2)
    cross_norm = np.linalg.norm(np.cross(vel, acc), axis=1)
    vel_norm = np.linalg.norm(vel, axis=1)
    kappa = cross_norm / np.maximum(vel_norm**3, 1e-12)
    return length, float(np.max(kappa))


def _dist_point_to_segment(points: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Return Euclidean distance from each point (N, 3) to segment [p0, p1]."""
    seg = p1 - p0
    seg_len_sq = float(np.dot(seg, seg))
    if seg_len_sq < 1e-12:
        return np.linalg.norm(points - p0, axis=1)
    t = np.clip((points - p0) @ seg / seg_len_sq, 0.0, 1.0)
    proj = p0 + t[:, None] * seg[None, :]
    return np.linalg.norm(points - proj, axis=1)


def _make_capped_cylinder(radius: float, height: float, sections: int = 48) -> trimesh.Trimesh:
    """Create a watertight cylinder centered at origin along Z."""
    return trimesh.creation.cylinder(radius=radius, height=height, sections=sections)


def test_builtin_4_weldments_export_and_reload_stl(tmp_path: Path) -> None:
    case_ids = [
        "case1_ortho_saddle",
        "case2_oblique_saddle45",
        "case3_curved_manifold",
        "case4_ribbed_frame_multi",
    ]
    cfg = load_cell_config()
    curves_by_case: dict[str, list[SeamCurve]] = {}

    for case_id in case_ids:
        asset = build_builtin_weldment(case_id)
        assert isinstance(asset, WeldmentAsset)
        assert asset.case_id == case_id
        assert len(asset.part_meshes) == len(asset.part_names) >= 2
        assert len(asset.seam_specs) >= 1
        assert asset.grasp_transform.shape == (4, 4)
        assert np.allclose(asset.grasp_transform[3, :], [0.0, 0.0, 0.0, 1.0])
        rot = asset.grasp_transform[:3, :3]
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-6)

        # Every built-in part must clear ROB_1's gripper capsules in flange1 frame.
        verts_part = asset.mesh_combined.vertices
        verts_flange = (rot @ verts_part.T).T + asset.grasp_transform[:3, 3]
        for cap in cfg.gripper.collision_capsules:
            dists = _dist_point_to_segment(
                verts_flange,
                np.asarray(cap.p0_mm, dtype=float),
                np.asarray(cap.p1_mm, dtype=float),
            )
            assert float(np.min(dists)) > cap.radius_mm, (
                f"{case_id} intersects gripper capsule {cap.name}"
            )

        out_dir = tmp_path / case_id
        exported = export_weldment_stls(asset, out_dir)
        assert set(exported.keys()) == set(asset.part_names)
        for stl_path in exported.values():
            assert stl_path.is_file()
            assert stl_path.suffix.lower() == ".stl"
            assert stl_path.stat().st_size > 0

        reloaded_mesh, seams = load_external_weldment(list(exported.values()))
        assert isinstance(reloaded_mesh, trimesh.Trimesh)
        assert len(reloaded_mesh.faces) > 0
        curves_by_case[case_id] = seams

    # Case-1: R1=90, R2=55, 90 deg orthogonal closed saddle seam (< 1.5% length error).
    seams1 = curves_by_case["case1_ortho_saddle"]
    assert len(seams1) == 1
    assert seams1[0].closed is True
    theo_len1, theo_k1 = _theoretical_saddle_length_and_max_kappa(90.0, 55.0, 0.0)
    err1 = abs(seams1[0].total_length_mm - theo_len1) / theo_len1
    assert err1 < 0.015, f"Case-1 saddle length err={err1:.4f}, got {seams1[0].total_length_mm:.2f} vs {theo_len1:.2f}"

    # Case-2: R1=95, R2=58, 45 deg oblique closed saddle seam (< 1.5% error, sharper curvature).
    seams2 = curves_by_case["case2_oblique_saddle45"]
    assert len(seams2) == 1
    assert seams2[0].closed is True
    theo_len2, theo_k2 = _theoretical_saddle_length_and_max_kappa(95.0, 58.0, 45.0)
    err2 = abs(seams2[0].total_length_mm - theo_len2) / theo_len2
    assert err2 < 0.015, f"Case-2 saddle length err={err2:.4f}, got {seams2[0].total_length_mm:.2f} vs {theo_len2:.2f}"
    max_k1 = float(np.max(seams1[0].curvatures_inv_mm))
    max_k2 = float(np.max(seams2[0].curvatures_inv_mm))
    assert theo_k2 > theo_k1
    assert max_k2 > max_k1 * 1.15, f"Expected Case-2 max curvature ({max_k2:.4f}) >> Case-1 ({max_k1:.4f})"

    # Case-3: curved manifold with length ~420 mm and Z undulation >= 80 mm.
    seams3 = curves_by_case["case3_curved_manifold"]
    assert len(seams3) == 1
    assert seams3[0].closed is True
    pts3 = seams3[0].points_mm
    x_span = float(np.max(pts3[:, 0]) - np.min(pts3[:, 0]))
    z_span = float(np.max(pts3[:, 2]) - np.min(pts3[:, 2]))
    assert 380.0 <= x_span <= 460.0, f"Unexpected Case-3 X span: {x_span:.1f} mm"
    assert z_span >= 80.0, f"Case-3 Z undulation {z_span:.1f} mm < 80 mm"

    # Case-4: 2 independent spatial seams separated by a tall (80-110 mm) reinforcing rib.
    seams4 = curves_by_case["case4_ribbed_frame_multi"]
    assert len(seams4) == 2
    c0 = np.mean(seams4[0].points_mm, axis=0)
    c1 = np.mean(seams4[1].points_mm, axis=0)
    assert float(np.linalg.norm(c0 - c1)) > 150.0
    # Verify reinforcing rib sits between the two seam centroids and rises 80-110 mm above pipe crown (z=75 mm).
    rib_part = build_builtin_weldment("case4_ribbed_frame_multi").part_meshes[0]
    mid_x_mask = (np.abs(rib_part.vertices[:, 0]) < 15.0) & (rib_part.vertices[:, 2] > 80.0)
    assert np.any(mid_x_mask)
    rib_height_mm = float(np.max(rib_part.vertices[mid_x_mask, 2]) - 75.0)
    assert 80.0 <= rib_height_mm <= 110.0, f"Rib protrusion {rib_height_mm:.1f} mm outside [80, 110]"


def test_bishop_frame_orthonormality_and_no_flip() -> None:
    # Planar S-curve with inflection points where a Frenet frame flips 180 degrees.
    s = np.linspace(-150.0, 150.0, 180)
    pts_open = np.column_stack([s, 45.0 * np.sin(s / 45.0), 18.0 * np.sin(s / 60.0)])
    normals_open = np.tile(np.array([0.0, 0.0, 1.0]), (len(s), 1))
    dihedrals_open = np.full(len(s), math.pi / 2.0)

    curve_open = build_seam_curve(
        pts_open,
        normals_open,
        dihedrals_open,
        closed=False,
        num_samples=120,
        seam_id="s_inflection",
    )
    assert len(curve_open.samples) == 120
    assert curve_open.points_mm.shape == (120, 3)

    for curve in (curve_open,):
        for i in range(len(curve.samples)):
            frame = np.column_stack([curve.tangents[i], curve.binormals[i], curve.pool_normals[i]])
            assert np.all(np.isfinite(frame))
            assert np.allclose(frame.T @ frame, np.eye(3), atol=1e-6)
            assert np.isclose(np.linalg.det(frame), 1.0, atol=1e-6)
        bin_dots = np.sum(curve.binormals[:-1] * curve.binormals[1:], axis=1)
        assert float(np.min(bin_dots)) > 0.95, f"Binormal flip detected: min dot={np.min(bin_dots):.4f}"
        # Pool normal should stay aligned outward (+Z) across inflection points.
        assert float(np.min(curve.pool_normals[:, 2])) > 0.85

    # Closed 3D undulating saddle loop verifying start-to-end continuity and equal arc-length spacing.
    t = np.linspace(0.0, 2.0 * math.pi, 160, endpoint=False)
    r_main, r_branch = 95.0, 58.0
    y = r_branch * np.sin(t)
    z = np.sqrt(r_main**2 - y**2)
    x = z + r_branch * np.cos(t) / math.sqrt(0.5)
    pts_closed = np.column_stack([x, y, z])
    n_main = np.column_stack([np.zeros_like(y), y, z])
    n_main /= np.linalg.norm(n_main, axis=1, keepdims=True)
    n_branch = np.column_stack([np.cos(t) / math.sqrt(2.0), np.sin(t), -np.cos(t) / math.sqrt(2.0)])
    n_branch /= np.linalg.norm(n_branch, axis=1, keepdims=True)
    normals_closed = n_main + n_branch
    normals_closed /= np.linalg.norm(normals_closed, axis=1, keepdims=True)
    dihedrals_closed = np.arccos(np.clip(-np.sum(n_main * n_branch, axis=1), -1.0, 1.0))

    curve_closed = build_seam_curve(
        pts_closed,
        normals_closed,
        dihedrals_closed,
        closed=True,
        num_samples=120,
        seam_id="saddle_closed",
    )
    assert curve_closed.closed is True
    for i in range(120):
        frame = np.column_stack(
            [curve_closed.tangents[i], curve_closed.binormals[i], curve_closed.pool_normals[i]]
        )
        assert np.all(np.isfinite(frame))
        assert np.allclose(frame.T @ frame, np.eye(3), atol=1e-6)
        assert np.isclose(np.linalg.det(frame), 1.0, atol=1e-6)

    # Check consecutive + wrap-around continuity for closed curve.
    next_b = np.roll(curve_closed.binormals, -1, axis=0)
    next_t = np.roll(curve_closed.tangents, -1, axis=0)
    next_n = np.roll(curve_closed.pool_normals, -1, axis=0)
    assert float(np.min(np.sum(curve_closed.binormals * next_b, axis=1))) > 0.95
    assert float(np.min(np.sum(curve_closed.tangents * next_t, axis=1))) > 0.95
    assert float(np.min(np.sum(curve_closed.pool_normals * next_n, axis=1))) > 0.95

    # Check equal arc-length parameterization (< 2% chord spacing CV).
    seg_lens = np.linalg.norm(np.roll(curve_closed.points_mm, -1, axis=0) - curve_closed.points_mm, axis=1)
    assert float(np.std(seg_lens) / np.mean(seg_lens)) < 0.02


def test_review_focus_1_flipped_normals_coplanar_and_disjoint_loops(tmp_path: Path) -> None:
    # 1) Intentionally flipped face normals exported to STL must be repaired outward.
    main_pipe = _make_capped_cylinder(radius=90.0, height=320.0, sections=64)
    main_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]))
    branch_pipe = _make_capped_cylinder(radius=55.0, height=220.0, sections=64)
    branch_pipe.apply_translation([0.0, 0.0, 90.0])

    # Invert both solids so all exported STL face normals point inward.
    main_pipe.invert()
    branch_pipe.invert()
    assert main_pipe.volume < 0.0
    assert branch_pipe.volume < 0.0

    main_stl = tmp_path / "main_flipped.stl"
    branch_stl = tmp_path / "branch_flipped.stl"
    main_pipe.export(main_stl)
    branch_pipe.export(branch_stl)

    _, seams_repaired = load_external_weldment([main_stl, branch_stl])
    assert len(seams_repaired) == 1
    sc = seams_repaired[0]
    assert np.all(np.isfinite(sc.points_mm))
    assert np.all(np.isfinite(sc.pool_normals))
    assert np.all(np.isfinite(sc.dihedrals_rad))
    # Outward pool normals on top saddle (+Z half-space) must point away from origin (radial dot > 0).
    radial_dot = np.sum(sc.points_mm * sc.pool_normals, axis=1)
    assert float(np.mean(radial_dot)) > 0.0
    assert float(np.min(sc.pool_normals[:, 2])) > 0.0

    # 2) Near-180 deg coplanar opposing plates (||n_A + n_B|| < 1e-3) must produce zero NaNs.
    eps_angle = 4e-4  # sin(4e-4) ≈ 4e-4 < 1e-3
    plate_a = trimesh.Trimesh(
        vertices=np.array(
            [
                [-100.0, -50.0, 0.0],
                [100.0, -50.0, 0.0],
                [100.0, 50.0, 0.0],
                [-100.0, 50.0, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        process=False,
    )
    rot_coplanar = trimesh.transformations.rotation_matrix(math.pi - eps_angle, [0.0, 1.0, 0.0])
    plate_b = trimesh.Trimesh(
        vertices=np.array(
            [
                [-100.0, -60.0, 0.0],
                [100.0, -60.0, 0.0],
                [100.0, 60.0, 0.0],
                [-100.0, 60.0, 0.0],
            ]
        ),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        process=False,
    )
    plate_b.apply_transform(rot_coplanar)
    n_sum = np.linalg.norm(plate_a.face_normals[0] + plate_b.face_normals[0])
    assert n_sum < 1e-3

    coplanar_loops = extract_seam_from_dual_mesh(plate_a, plate_b, closed_hint=False)
    assert len(coplanar_loops) >= 1
    pts_cp, nrm_cp, dih_cp = coplanar_loops[0]
    assert np.all(np.isfinite(pts_cp))
    assert np.all(np.isfinite(nrm_cp))
    assert np.all(np.isfinite(dih_cp))
    assert np.allclose(np.linalg.norm(nrm_cp, axis=1), 1.0, atol=1e-6)
    sc_cp = build_seam_curve(pts_cp, nrm_cp, dih_cp, closed=False, num_samples=32, seam_id="coplanar")
    assert np.all(np.isfinite(sc_cp.binormals))
    assert np.all(np.isfinite(sc_cp.pool_normals))

    # 3) Through-penetrating double-loop cylinders -> exactly 2 disjoint closed loops sorted descending by length.
    outer_pipe = _make_capped_cylinder(radius=85.0, height=340.0, sections=64)
    outer_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]))
    through_pipe = _make_capped_cylinder(radius=45.0, height=320.0, sections=64)
    # Shift slightly off-center along Y so top and bottom loops have distinct lengths for ordering check.
    through_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.radians(15.0), [0.0, 1.0, 0.0]))
    through_pipe.apply_translation([0.0, 12.0, 0.0])

    # Actually make two distinct radii? No: two disjoint loops at Z > 0 and Z < 0 are still disjoint!
    loops = extract_seam_from_dual_mesh(outer_pipe, through_pipe, closed_hint=True)
    assert len(loops) == 2
    len0 = float(np.sum(np.linalg.norm(np.roll(loops[0][0], -1, axis=0) - loops[0][0], axis=1)))
    len1 = float(np.sum(np.linalg.norm(np.roll(loops[1][0], -1, axis=0) - loops[1][0], axis=1)))
    assert len0 >= len1
    z0_mean = float(np.mean(loops[0][0][:, 2]))
    z1_mean = float(np.mean(loops[1][0][:, 2]))
    assert z0_mean * z1_mean < 0.0, "Top and bottom loops must be separated on opposite sides of main pipe"
    # Verify no spurious bridging segment connects the two loops inside either component.
    for pts_l, nrm_l, dih_l in loops:
        assert np.all(np.isfinite(pts_l))
        assert np.all(np.isfinite(nrm_l))
        assert np.all(np.isfinite(dih_l))
        steps = np.linalg.norm(np.roll(pts_l, -1, axis=0) - pts_l, axis=1)
        assert float(np.max(steps)) < 25.0, f"Unexpected bridging jump in loop: {np.max(steps):.2f} mm"


def test_single_mesh_extraction_and_guide_json_reload(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=[200.0, 100.0, 60.0])
    # Sharp edge mode extracts the longest rectangular edge chain.
    pts_sharp, nrm_sharp, dih_sharp = extract_seam_from_single_mesh(box, sharp_angle_deg=35.0)
    assert len(pts_sharp) >= 4
    assert np.all(np.isfinite(nrm_sharp))
    assert np.allclose(dih_sharp, math.pi / 2.0, atol=1e-3)

    # Guide polyline mode via load_external_weldment.
    box_stl = tmp_path / "box.stl"
    box.export(box_stl)
    guide = np.column_stack([np.linspace(-80.0, 80.0, 25), np.zeros(25), np.full(25, 31.0)])
    guide_json = tmp_path / "guide.json"
    guide_json.write_text(
        json.dumps(
            {
                "seams": [
                    {
                        "seam_id": "top_guide",
                        "closed": False,
                        "guide_polyline": guide.tolist(),
                        "num_samples": 40,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    _, seams = load_external_weldment([box_stl], guide_json=guide_json)
    assert len(seams) == 1
    assert seams[0].seam_id == "top_guide"
    assert seams[0].closed is False
    assert np.allclose(seams[0].points_mm[:, 2], 30.0, atol=0.5)
    assert np.allclose(seams[0].pool_normals[:, 2], 1.0, atol=1e-3)


def test_single_mesh_open_chain_preserves_open_topology(tmp_path: Path) -> None:
    # Open 4-point (3-segment) 90 deg crease with uniform 100 mm spacing:
    # total length = 300 mm, endpoint gap = 300 mm <= 3.5 * 100 mm (350 mm),
    # which heuristic infer_closed_loop() falsely classifies as closed.
    xs = [0.0, 100.0, 200.0, 300.0]
    verts = []
    for x in xs:
        verts.append([x, 0.0, 0.0])   # seam vertex (idx 3*i)
        verts.append([x, 40.0, 0.0])  # +Y wing (idx 3*i + 1)
        verts.append([x, 0.0, 40.0])  # +Z wing (idx 3*i + 2)
    faces = []
    for i in range(len(xs) - 1):
        s0, y0, z0 = 3 * i, 3 * i + 1, 3 * i + 2
        s1, y1, z1 = 3 * (i + 1), 3 * (i + 1) + 1, 3 * (i + 1) + 2
        # Alternate face order across segments to also exercise STL reload ordering invariance.
        if i % 2 == 0:
            faces.extend([[s0, s1, y1], [s0, y1, y0], [s0, z1, s1], [s0, z0, z1]])
        else:
            faces.extend([[s0, z1, s1], [s0, z0, z1], [s0, s1, y1], [s0, y1, y0]])

    open_angle = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)
    res_3tuple = extract_seam_from_single_mesh(open_angle, sharp_angle_deg=35.0)
    assert len(res_3tuple) == 3
    assert np.allclose(res_3tuple[2], math.pi / 2.0, atol=1e-3)

    stl_path = tmp_path / "open_angle_300mm.stl"
    open_angle.export(stl_path)
    _, seams = load_external_weldment([stl_path])
    assert len(seams) == 1
    assert seams[0].closed is False
    assert np.isclose(seams[0].total_length_mm, 300.0, atol=2.0)
    assert np.allclose(seams[0].dihedrals_rad, math.pi / 2.0, atol=1e-3)


def test_single_mesh_swapped_face_order_and_90deg_corner_dihedrals() -> None:
    from dualweld_opt.geometry.seam_extract import _chain_segments_into_components

    # Case A: 90 deg box corner joining (top, front) and (right, top).
    # Mixing naive na_vert/nb_vert gives 120 deg; symmetric edge dihedrals must yield 90 deg.
    p0 = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    p1 = np.array([[100.0, 0.0, 0.0], [100.0, 100.0, 0.0]])
    n_a = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])   # top, right
    n_b = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])  # front, top

    comps_corner = _chain_segments_into_components(p0, p1, n_a, n_b, symmetric_edges=True)
    assert len(comps_corner) == 1
    _, nrms_c, dihs_c, is_closed_c = comps_corner[0]
    assert is_closed_c is False
    assert np.allclose(dihs_c, math.pi / 2.0, atol=1e-6)
    assert np.all(np.isfinite(nrms_c))
    assert np.allclose(np.linalg.norm(nrms_c, axis=1), 1.0, atol=1e-6)
    # Corner normal (middle vertex) must point cleanly outward toward (+X, -Y, +Z).
    assert nrms_c[1, 0] > 0.3 and nrms_c[1, 1] < -0.3 and nrms_c[1, 2] > 0.5

    # Case B: curved 90 deg crease with alternating swapped (f0, f1) ordering on odd edges.
    n_seg = 8
    theta = np.linspace(0.0, math.pi / 2.0, n_seg + 1)
    r = 100.0
    arc_pts = np.column_stack([r * np.cos(theta), r * np.sin(theta), np.zeros(n_seg + 1)])
    mid_theta = 0.5 * (theta[:-1] + theta[1:])
    n_rad = np.column_stack([np.cos(mid_theta), np.sin(mid_theta), np.zeros(n_seg)])
    n_top = np.tile(np.array([0.0, 0.0, 1.0]), (n_seg, 1))

    na_arc = np.where((np.arange(n_seg) % 2 == 0)[:, None], n_rad, n_top)
    nb_arc = np.where((np.arange(n_seg) % 2 == 0)[:, None], n_top, n_rad)

    comps_arc = _chain_segments_into_components(arc_pts[:-1], arc_pts[1:], na_arc, nb_arc, symmetric_edges=True)
    assert len(comps_arc) == 1
    pts_a, nrms_a, dihs_a, is_closed_a = comps_arc[0]
    assert is_closed_a is False
    assert np.allclose(dihs_a, math.pi / 2.0, atol=1e-6)
    assert np.all(nrms_a[:, 2] > 0.65)
    radial = pts_a[:, :2] / np.linalg.norm(pts_a[:, :2], axis=1, keepdims=True)
    assert np.all(np.sum(nrms_a[:, :2] * radial, axis=1) > 0.65)
