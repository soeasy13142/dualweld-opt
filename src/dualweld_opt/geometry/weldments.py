"""Built-in industrial 3D weldments, STL export, and external STL/OBJ loading."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from dualweld_opt.geometry.seam_extract import (
    extract_seam_component_from_single_mesh,
    extract_seam_components_from_dual_mesh,
    infer_closed_loop,
    prepare_mesh,
)
from dualweld_opt.geometry.spline_frame import build_seam_curve
from dualweld_opt.models import SeamCurve

BUILTIN_CASE_IDS = (
    "case1_ortho_saddle",
    "case2_oblique_saddle45",
    "case3_curved_manifold",
    "case4_ribbed_frame_multi",
)

# Gripper jaw housing ends at z = 130 + 52 = 182 mm in flange1 frame.
_GRIPPER_CLEARANCE_Z_MM = 195.0


@dataclass(slots=True)
class WeldmentAsset:
    """Packaged multi-part industrial weldment with gripper mounting transform and seam specs."""

    case_id: str
    mesh_combined: trimesh.Trimesh
    part_meshes: list[trimesh.Trimesh]
    part_names: list[str]
    grasp_transform: np.ndarray
    seam_specs: list[dict[str, Any]]


def _make_grasp_transform(part_mesh: trimesh.Trimesh, z_min_clearance_mm: float = _GRIPPER_CLEARANCE_Z_MM) -> np.ndarray:
    """Compute a 4x4 T_flange1_part placing the part cleanly in front of ROB_1's gripper (+Z)."""
    z_min_part = float(part_mesh.vertices[:, 2].min())
    tf = np.eye(4, dtype=np.float64)
    tf[2, 3] = z_min_clearance_mm - z_min_part
    return tf


def _make_flanged_pipe(
    radius: float,
    z_start: float,
    z_end: float,
    *,
    sections: int = 96,
    phase_rad: float = 0.0,
    end_flanges: tuple[bool, bool] = (False, False),
    flange_radius_extra: float = 16.0,
    flange_thickness: float = 14.0,
    axial_subdivisions: int = 1,
) -> trimesh.Trimesh:
    """Build a watertight solid cylinder along +Z with optional bolted end flanges."""
    length = z_end - z_start
    z_mid = 0.5 * (z_start + z_end)
    parts: list[trimesh.Trimesh] = []

    if axial_subdivisions <= 1:
        cyl = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
        if phase_rad != 0.0:
            cyl.apply_transform(trimesh.transformations.rotation_matrix(phase_rad, [0.0, 0.0, 1.0]))
        cyl.apply_translation([0.0, 0.0, z_mid])
        parts.append(cyl)
    else:
        seg_h = length / axial_subdivisions
        for k in range(axial_subdivisions):
            cyl = trimesh.creation.cylinder(radius=radius, height=seg_h, sections=sections)
            if phase_rad != 0.0:
                cyl.apply_transform(trimesh.transformations.rotation_matrix(phase_rad, [0.0, 0.0, 1.0]))
            cyl.apply_translation([0.0, 0.0, z_start + (k + 0.5) * seg_h])
            parts.append(cyl)

    flange_r = radius + flange_radius_extra
    if end_flanges[0]:
        f0 = trimesh.creation.cylinder(radius=flange_r, height=flange_thickness, sections=max(48, sections // 2))
        f0.apply_translation([0.0, 0.0, z_start + 0.5 * flange_thickness])
        parts.append(f0)
    if end_flanges[1]:
        f1 = trimesh.creation.cylinder(radius=flange_r, height=flange_thickness, sections=max(48, sections // 2))
        f1.apply_translation([0.0, 0.0, z_end - 0.5 * flange_thickness])
        parts.append(f1)

    return prepare_mesh(trimesh.util.concatenate(parts))


def _manifold_wave(x: np.ndarray) -> np.ndarray:
    """Smooth automotive manifold Z-undulation with peak-to-peak amplitude >= 96 mm."""
    return 48.0 * np.cos(math.pi * x / 210.0) + 16.0 * np.sin(2.0 * math.pi * x / 210.0)


def _manifold_y_shift(x: np.ndarray) -> np.ndarray:
    """Gentle lateral S-bend along the 420 mm curved manifold."""
    return 26.0 * np.sin(math.pi * x / 210.0)


def _build_strip_wavy_solid(
    x_vals: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    z_bot_fn,
    z_top_fn,
) -> trimesh.Trimesh:
    """Build a watertight wavy solid using planar cross-section strips (zero cap-fan distortion)."""
    n = len(x_vals)
    zb = np.asarray(z_bot_fn(x_vals), dtype=np.float64)
    zt = np.asarray(z_top_fn(x_vals), dtype=np.float64)

    # Ring ordering per station k: [lo_bot, hi_bot, lo_top, hi_top].
    v_lb = np.column_stack([x_vals, y_lo, zb])
    v_hb = np.column_stack([x_vals, y_hi, zb])
    v_lt = np.column_stack([x_vals, y_lo, zt])
    v_ht = np.column_stack([x_vals, y_hi, zt])
    vertices = np.vstack([v_lb, v_hb, v_lt, v_ht])

    o_hb = n
    o_lt = 2 * n
    o_ht = 3 * n

    faces: list[list[int]] = []
    for k in range(n - 1):
        lb0, lb1 = k, k + 1
        hb0, hb1 = o_hb + k, o_hb + k + 1
        lt0, lt1 = o_lt + k, o_lt + k + 1
        ht0, ht1 = o_ht + k, o_ht + k + 1

        # Top cap (+Z)
        faces.append([lt0, lt1, ht1])
        faces.append([lt0, ht1, ht0])
        # Bottom cap (-Z)
        faces.append([lb0, hb1, lb1])
        faces.append([lb0, hb0, hb1])
        # Low-Y side wall (-Y)
        faces.append([lb0, lb1, lt1])
        faces.append([lb0, lt1, lt0])
        # High-Y side wall (+Y)
        faces.append([hb0, ht1, hb1])
        faces.append([hb0, ht0, ht1])

    # End caps at x_vals[0] (-X) and x_vals[-1] (+X).
    faces.append([0, o_lt, o_ht])
    faces.append([0, o_ht, o_hb])
    e = n - 1
    faces.append([e, o_hb + e, o_ht + e])
    faces.append([e, o_ht + e, o_lt + e])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), process=False)
    return prepare_mesh(mesh)


def _build_extruded_wavy_solid(
    xy_loop: np.ndarray,
    z_bot_fn,
    z_top_fn,
) -> trimesh.Trimesh:
    """Build a watertight closed solid mesh by sweeping a 2D closed loop between z_bot(x,y) and z_top(x,y)."""
    n = len(xy_loop)
    x = xy_loop[:, 0]
    y = xy_loop[:, 1]
    zb = np.asarray(z_bot_fn(x, y), dtype=np.float64)
    zt = np.asarray(z_top_fn(x, y), dtype=np.float64)

    center_xy = xy_loop.mean(axis=0)
    zc_b = float(z_bot_fn(np.array([center_xy[0]]), np.array([center_xy[1]]))[0])
    zc_t = float(z_top_fn(np.array([center_xy[0]]), np.array([center_xy[1]]))[0])

    ring_b = np.column_stack([x, y, zb])
    ring_t = np.column_stack([x, y, zt])
    center_b = np.array([[center_xy[0], center_xy[1], zc_b]], dtype=np.float64)
    center_t = np.array([[center_xy[0], center_xy[1], zc_t]], dtype=np.float64)

    vertices = np.vstack([ring_b, ring_t, center_b, center_t])
    idx_cb = 2 * n
    idx_ct = 2 * n + 1

    faces: list[list[int]] = []
    for i in range(n):
        j = (i + 1) % n
        # Side wall (outward CCW).
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
        # Bottom cap (outward -Z).
        faces.append([idx_cb, j, i])
        # Top cap (outward +Z).
        faces.append([idx_ct, n + i, n + j])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.asarray(faces, dtype=np.int64), process=False)
    return prepare_mesh(mesh)


def _build_case1_ortho_saddle() -> WeldmentAsset:
    """Case-1: R1=90 mm main pipe + R2=55 mm 90 deg orthogonal branch pipe."""
    main_pipe = _make_flanged_pipe(
        radius=90.0,
        z_start=-180.0,
        z_end=180.0,
        sections=96,
        end_flanges=(True, True),
        flange_radius_extra=14.0,
        flange_thickness=14.0,
    )
    main_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]))

    branch_pipe = _make_flanged_pipe(
        radius=55.0,
        z_start=35.0,
        z_end=205.0,
        sections=96,
        phase_rad=0.00314,
        end_flanges=(False, True),
        flange_radius_extra=15.0,
        flange_thickness=14.0,
    )

    combined = trimesh.util.concatenate([main_pipe, branch_pipe])
    grasp_tf = _make_grasp_transform(combined)
    return WeldmentAsset(
        case_id="case1_ortho_saddle",
        mesh_combined=combined,
        part_meshes=[main_pipe, branch_pipe],
        part_names=["main_pipe", "branch_pipe"],
        grasp_transform=grasp_tf,
        seam_specs=[
            {
                "seam_id": "seam_0",
                "mode": "dual_mesh",
                "part_a": 0,
                "part_b": 1,
                "closed": True,
                "num_samples": 120,
            }
        ],
    )


def _build_case2_oblique_saddle45() -> WeldmentAsset:
    """Case-2: R1=95 mm main pipe + R2=58 mm 45 deg oblique branch pipe."""
    main_pipe = _make_flanged_pipe(
        radius=95.0,
        z_start=-225.0,
        z_end=225.0,
        sections=112,
        end_flanges=(True, True),
        flange_radius_extra=14.0,
        flange_thickness=14.0,
    )
    main_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]))

    # t in [25, 260] guarantees bottom cap stays strictly inside R1=95 mm main pipe.
    branch_pipe = _make_flanged_pipe(
        radius=58.0,
        z_start=25.0,
        z_end=260.0,
        sections=112,
        phase_rad=0.00427,
        end_flanges=(False, True),
        flange_radius_extra=15.0,
        flange_thickness=14.0,
    )
    branch_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.radians(45.0), [0.0, 1.0, 0.0]))

    combined = trimesh.util.concatenate([main_pipe, branch_pipe])
    grasp_tf = _make_grasp_transform(combined)
    return WeldmentAsset(
        case_id="case2_oblique_saddle45",
        mesh_combined=combined,
        part_meshes=[main_pipe, branch_pipe],
        part_names=["main_pipe", "branch_pipe"],
        grasp_transform=grasp_tf,
        seam_specs=[
            {
                "seam_id": "seam_0",
                "mode": "dual_mesh",
                "part_a": 0,
                "part_b": 1,
                "closed": True,
                "num_samples": 120,
            }
        ],
    )


def _build_case3_curved_manifold() -> WeldmentAsset:
    """Case-3: Curved automotive/EV shell + wavy 3D flange (length ~420 mm, Z-undulation >= 80 mm)."""
    n_x = 120
    # Cosine spacing concentrates stations tightly at the curved rounded noses (x = +-half_x).
    theta = np.linspace(math.pi, 0.0, n_x)
    shell_half_x = 210.0
    shell_half_y = 78.0
    flange_half_x = 236.0
    flange_half_y = 104.0

    # Superellipse exponent p=3.0 produces smooth automotive corners (no sudden hairpin kinks).
    p_exp = 3.0
    x_shell = shell_half_x * 0.999 * np.cos(theta)
    w_shell = shell_half_y * np.maximum(1.0 - np.abs(x_shell / shell_half_x) ** p_exp, 1e-6) ** (1.0 / p_exp)
    yc_shell = _manifold_y_shift(x_shell)

    x_flange = flange_half_x * 0.999 * np.cos(theta)
    w_flange = flange_half_y * np.maximum(1.0 - np.abs(x_flange / flange_half_x) ** p_exp, 1e-6) ** (1.0 / p_exp)
    yc_flange = _manifold_y_shift(np.clip(x_flange, -shell_half_x, shell_half_x))

    # Strip construction guarantees shell bottom never pokes through flange top wave surface.
    shell = _build_strip_wavy_solid(
        x_shell,
        y_lo=yc_shell - w_shell,
        y_hi=yc_shell + w_shell,
        z_bot_fn=lambda x: _manifold_wave(x) - 12.0,
        z_top_fn=lambda x: _manifold_wave(x) + 58.0,
    )
    flange = _build_strip_wavy_solid(
        x_flange,
        y_lo=yc_flange - w_flange,
        y_hi=yc_flange + w_flange,
        z_bot_fn=lambda x: _manifold_wave(x) - 26.0,
        z_top_fn=lambda x: _manifold_wave(x),
    )

    combined = trimesh.util.concatenate([shell, flange])
    grasp_tf = _make_grasp_transform(combined)
    return WeldmentAsset(
        case_id="case3_curved_manifold",
        mesh_combined=combined,
        part_meshes=[shell, flange],
        part_names=["manifold_shell", "wavy_flange"],
        grasp_transform=grasp_tf,
        seam_specs=[
            {
                "seam_id": "seam_0",
                "mode": "dual_mesh",
                "part_a": 0,
                "part_b": 1,
                "closed": True,
                "num_samples": 120,
            }
        ],
    )


def _build_case4_ribbed_frame_multi() -> WeldmentAsset:
    """Case-4: Dual-seam ribbed weldment separated by a 95 mm protruding reinforcing rib."""
    main_pipe = _make_flanged_pipe(
        radius=75.0,
        z_start=-230.0,
        z_end=230.0,
        sections=96,
        end_flanges=(True, True),
        flange_radius_extra=14.0,
        flange_thickness=12.0,
    )
    main_pipe.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0]))

    # Integral tall reinforcing rib (95 mm above main pipe crown z=75 mm -> top at z=170 mm).
    rib = trimesh.creation.box(extents=[18.0, 190.0, 160.0])
    rib.apply_translation([0.0, 0.0, 90.0])
    main_frame_with_rib = prepare_mesh(trimesh.util.concatenate([main_pipe, rib]))

    # Seam 0 part: saddle branch pipe on -X side of the rib (clear of rib wall at x=-9).
    branch = _make_flanged_pipe(
        radius=45.0,
        z_start=35.0,
        z_end=180.0,
        sections=96,
        phase_rad=0.00271,
        end_flanges=(False, True),
        flange_radius_extra=13.0,
        flange_thickness=12.0,
    )
    branch.apply_translation([-125.0, 0.0, 0.0])

    # Seam 1 part: angled side gusset plate on +X side of the rib creating a curved 3D spatial fillet loop.
    t_g = np.linspace(0.0, 2.0 * math.pi, 80, endpoint=False)
    gusset_xy = np.column_stack([
        np.sign(np.cos(t_g)) * (np.abs(np.cos(t_g)) ** (2.0 / 3.0)) * 22.0,
        np.sign(np.sin(t_g)) * (np.abs(np.sin(t_g)) ** (2.0 / 3.0)) * 50.0,
    ])
    gusset = _build_extruded_wavy_solid(
        gusset_xy,
        z_bot_fn=lambda _x, _y: np.full_like(_x, 22.0),
        z_top_fn=lambda x, y: 142.0 - 0.35 * y + 0.15 * x,
    )
    gusset.apply_transform(trimesh.transformations.rotation_matrix(math.radians(18.0), [0.0, 0.0, 1.0]))
    gusset.apply_translation([125.0, 0.0, 0.0])

    combined = trimesh.util.concatenate([main_frame_with_rib, branch, gusset])
    grasp_tf = _make_grasp_transform(combined)
    return WeldmentAsset(
        case_id="case4_ribbed_frame_multi",
        mesh_combined=combined,
        part_meshes=[main_frame_with_rib, branch, gusset],
        part_names=["main_frame_with_rib", "saddle_branch", "side_gusset"],
        grasp_transform=grasp_tf,
        seam_specs=[
            {
                "seam_id": "seam_0",
                "mode": "dual_mesh",
                "part_a": 0,
                "part_b": 1,
                "closed": True,
                "num_samples": 120,
            },
            {
                "seam_id": "seam_1",
                "mode": "dual_mesh",
                "part_a": 0,
                "part_b": 2,
                "closed": True,
                "num_samples": 120,
            },
        ],
    )


def build_builtin_weldment(case_id: str) -> WeldmentAsset:
    """Build one of the 4 parametric industrial benchmark weldment assemblies."""
    builders = {
        "case1_ortho_saddle": _build_case1_ortho_saddle,
        "case2_oblique_saddle45": _build_case2_oblique_saddle45,
        "case3_curved_manifold": _build_case3_curved_manifold,
        "case4_ribbed_frame_multi": _build_case4_ribbed_frame_multi,
    }
    builder = builders.get(case_id)
    if builder is None:
        raise ValueError(f"Unknown weldment case_id {case_id!r}; expected one of {BUILTIN_CASE_IDS}")
    return builder()


def export_weldment_stls(asset: WeldmentAsset, out_dir: Path) -> dict[str, Path]:
    """Export each part of a WeldmentAsset as a binary STL file in ``out_dir``."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}
    for name, mesh in zip(asset.part_names, asset.part_meshes, strict=True):
        path = target_dir / f"{name}.stl"
        mesh.export(path)
        exported[name] = path
    return exported


def _load_single_mesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise ValueError(f"No triangle geometry found in {path}")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise TypeError(f"Unsupported mesh payload type {type(loaded).__name__} loaded from {path}")
    return prepare_mesh(mesh)


def _parse_guide_entries(guide_json: Path) -> list[dict[str, Any]]:
    raw = json.loads(guide_json.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "seams" in raw:
        entries = raw["seams"]
    elif isinstance(raw, dict) and "guide_polyline" in raw:
        entries = [raw]
    elif isinstance(raw, list) and len(raw) > 0 and isinstance(raw[0], list) and len(raw[0]) == 3:
        entries = [{"seam_id": "seam_0", "guide_polyline": raw, "closed": None, "num_samples": 120}]
    else:
        raise ValueError(f"Unsupported guide JSON structure in {guide_json}")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"No seam guides found in {guide_json}")
    return entries


def load_external_weldment(
    stl_paths: list[Path],
    guide_json: Path | None = None,
) -> tuple[trimesh.Trimesh, list[SeamCurve]]:
    """Load arbitrary external ``.stl``/``.obj`` weldment files and extract C2 Bishop SeamCurves."""
    if not stl_paths:
        raise ValueError("stl_paths must contain at least one mesh file path")

    meshes: list[trimesh.Trimesh] = []
    for raw_path in stl_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Weldment mesh file not found: {path}")
        meshes.append(_load_single_mesh(path))

    combined = meshes[0].copy() if len(meshes) == 1 else trimesh.util.concatenate(meshes)
    seams: list[SeamCurve] = []

    if guide_json is not None:
        guide_path = Path(guide_json)
        if not guide_path.is_file():
            raise FileNotFoundError(f"Guide JSON file not found: {guide_path}")
        for idx, entry in enumerate(_parse_guide_entries(guide_path)):
            guide_pts = np.asarray(entry["guide_polyline"], dtype=np.float64)
            pts, nrms, dihs, _ = extract_seam_component_from_single_mesh(combined, guide_polyline=guide_pts)
            closed_flag = entry.get("closed")
            closed = infer_closed_loop(pts) if closed_flag is None else bool(closed_flag)
            seams.append(
                build_seam_curve(
                    pts,
                    nrms,
                    dihs,
                    closed=closed,
                    num_samples=int(entry.get("num_samples", 120)),
                    seam_id=str(entry.get("seam_id", f"seam_{idx}")),
                )
            )
        return combined, seams

    if len(meshes) >= 2:
        raw_components: list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]] = []
        for i in range(len(meshes)):
            for j in range(i + 1, len(meshes)):
                raw_components.extend(extract_seam_components_from_dual_mesh(meshes[i], meshes[j]))

        curves: list[SeamCurve] = []
        for idx, (pts, nrms, dihs, is_closed) in enumerate(raw_components):
            curves.append(
                build_seam_curve(
                    pts,
                    nrms,
                    dihs,
                    closed=is_closed,
                    num_samples=120,
                    seam_id=f"seam_{idx}",
                )
            )
        curves.sort(key=lambda c: c.total_length_mm, reverse=True)
        for idx, curve in enumerate(curves):
            curve.seam_id = f"seam_{idx}"
        return combined, curves

    pts, nrms, dihs, is_closed = extract_seam_component_from_single_mesh(meshes[0])
    seams.append(build_seam_curve(pts, nrms, dihs, closed=is_closed, num_samples=120, seam_id="seam_0"))
    return combined, seams
