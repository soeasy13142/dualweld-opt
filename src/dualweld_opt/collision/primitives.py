"""Vectorized capsule-capsule and capsule-triangle-mesh distance primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_EPS = 1e-12
_PARALLEL_TOL = 1e-14
_DEG_DENOM_TOL = 1e-18
_INITIAL_CANDIDATES = 16


@dataclass(frozen=True, slots=True)
class Capsule:
    """Line-segment swept sphere (capsule) defined in millimeters."""

    p0: np.ndarray
    p1: np.ndarray
    radius_mm: float
    name: str

    def __post_init__(self) -> None:
        p0_arr = np.asarray(self.p0, dtype=np.float64)
        p1_arr = np.asarray(self.p1, dtype=np.float64)
        if p0_arr.shape != (3,) or p1_arr.shape != (3,):
            raise ValueError(
                f"Capsule {self.name!r} endpoints must have shape (3,), "
                f"got {p0_arr.shape} and {p1_arr.shape}"
            )
        radius = float(self.radius_mm)
        if not math.isfinite(radius) or radius < 0.0:
            raise ValueError(f"Capsule {self.name!r} radius_mm must be finite and >= 0, got {radius}")
        object.__setattr__(self, "p0", p0_arr)
        object.__setattr__(self, "p1", p1_arr)
        object.__setattr__(self, "radius_mm", radius)


class TriangleMeshCache:
    """Precomputed triangle arrays and AABBs in part-local frame for fast repeated queries."""

    __slots__ = (
        "vertices",
        "faces",
        "a",
        "b",
        "c",
        "e1",
        "e2",
        "ax",
        "ay",
        "az",
        "bx",
        "by",
        "bz",
        "cx",
        "cy",
        "cz",
        "e1x",
        "e1y",
        "e1z",
        "e2x",
        "e2y",
        "e2z",
        "min_x",
        "min_y",
        "min_z",
        "max_x",
        "max_y",
        "max_z",
        "tri_centroids",
        "bbox_min",
        "bbox_max",
    )

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        verts = np.ascontiguousarray(vertices, dtype=np.float64)
        tris_idx = np.ascontiguousarray(faces, dtype=np.int64)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError(f"mesh_vertices must have shape (V, 3), got {verts.shape}")
        if tris_idx.ndim != 2 or tris_idx.shape[1] != 3:
            raise ValueError(f"mesh_faces must have shape (F, 3), got {tris_idx.shape}")

        self.vertices = verts
        self.faces = tris_idx
        self.a = np.ascontiguousarray(verts[tris_idx[:, 0]])
        self.b = np.ascontiguousarray(verts[tris_idx[:, 1]])
        self.c = np.ascontiguousarray(verts[tris_idx[:, 2]])
        self.e1 = np.ascontiguousarray(self.b - self.a)
        self.e2 = np.ascontiguousarray(self.c - self.a)

        self.ax = np.ascontiguousarray(self.a[:, 0])
        self.ay = np.ascontiguousarray(self.a[:, 1])
        self.az = np.ascontiguousarray(self.a[:, 2])
        self.bx = np.ascontiguousarray(self.b[:, 0])
        self.by = np.ascontiguousarray(self.b[:, 1])
        self.bz = np.ascontiguousarray(self.b[:, 2])
        self.cx = np.ascontiguousarray(self.c[:, 0])
        self.cy = np.ascontiguousarray(self.c[:, 1])
        self.cz = np.ascontiguousarray(self.c[:, 2])
        self.e1x = np.ascontiguousarray(self.e1[:, 0])
        self.e1y = np.ascontiguousarray(self.e1[:, 1])
        self.e1z = np.ascontiguousarray(self.e1[:, 2])
        self.e2x = np.ascontiguousarray(self.e2[:, 0])
        self.e2y = np.ascontiguousarray(self.e2[:, 1])
        self.e2z = np.ascontiguousarray(self.e2[:, 2])

        tri_min = np.minimum(np.minimum(self.a, self.b), self.c)
        tri_max = np.maximum(np.maximum(self.a, self.b), self.c)
        self.min_x = np.ascontiguousarray(tri_min[:, 0])
        self.min_y = np.ascontiguousarray(tri_min[:, 1])
        self.min_z = np.ascontiguousarray(tri_min[:, 2])
        self.max_x = np.ascontiguousarray(tri_max[:, 0])
        self.max_y = np.ascontiguousarray(tri_max[:, 1])
        self.max_z = np.ascontiguousarray(tri_max[:, 2])
        self.tri_centroids = (self.a + self.b + self.c) * (1.0 / 3.0)

        if tris_idx.shape[0] > 0:
            self.bbox_min = tri_min.min(axis=0)
            self.bbox_max = tri_max.max(axis=0)
        else:
            self.bbox_min = np.zeros(3, dtype=np.float64)
            self.bbox_max = np.zeros(3, dtype=np.float64)


def segment_aabb_lower_bound_sq(
    p0: np.ndarray,
    p1: np.ndarray,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> float:
    """Fast exact lower bound on squared distance between a segment's AABB and a box."""
    dx = max(0.0, float(bbox_min[0]) - max(float(p0[0]), float(p1[0])), min(float(p0[0]), float(p1[0])) - float(bbox_max[0]))
    dy = max(0.0, float(bbox_min[1]) - max(float(p0[1]), float(p1[1])), min(float(p0[1]), float(p1[1])) - float(bbox_max[1]))
    dz = max(0.0, float(bbox_min[2]) - max(float(p0[2]), float(p1[2])), min(float(p0[2]), float(p1[2])) - float(bbox_max[2]))
    return dx * dx + dy * dy + dz * dz


def _clamp01(arr: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, np.maximum(0.0, arr))


def _closest_points_segments_broadcast(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Ericson ClosestPtSegmentSegment (Section 5.1.9).

    Inputs must be mutually broadcastable to ``(..., 3)``.
    Returns ``(dist_sq, c1, c2)`` with shapes ``(...,)``, ``(..., 3)``, ``(..., 3)``.
    """
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0

    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)

    safe_a = np.where(a > _EPS, a, 1.0)
    safe_e = np.where(e > _EPS, e, 1.0)

    denom = a * e - b * b
    non_parallel = denom > (_PARALLEL_TOL * a * e)
    safe_denom = np.where(non_parallel, denom, 1.0)

    s_gen = np.where(non_parallel, _clamp01((b * f - c * e) / safe_denom), 0.0)
    t_nom = b * s_gen + f
    t_low = t_nom < 0.0
    t_high = t_nom > e
    s_low = _clamp01(-c / safe_a)
    s_high = _clamp01((b - c) / safe_a)
    t_gen = np.where(t_low, 0.0, np.where(t_high, 1.0, t_nom / safe_e))
    s_gen = np.where(t_low, s_low, np.where(t_high, s_high, s_gen))

    a_deg = a <= _EPS
    e_deg = e <= _EPS
    s = np.where(a_deg, 0.0, np.where(e_deg, _clamp01(-c / safe_a), s_gen))
    t = np.where(
        a_deg,
        np.where(e_deg, 0.0, _clamp01(f / safe_e)),
        np.where(e_deg, 0.0, t_gen),
    )

    c1 = p0 + s[..., None] * d1
    c2 = q0 + t[..., None] * d2
    diff = c2 - c1
    dist_sq = np.sum(diff * diff, axis=-1)
    return dist_sq, c1, c2


def _closest_segment_vs_segments_1d(
    p0x: float,
    p0y: float,
    p0z: float,
    dx: float,
    dy: float,
    dz: float,
    a_val: float,
    q0x: np.ndarray,
    q0y: np.ndarray,
    q0z: np.ndarray,
    q1x: np.ndarray,
    q1y: np.ndarray,
    q1z: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Fast scalar-component Ericson ClosestPtSegmentSegment for 1 segment vs K segments."""
    d2x = q1x - q0x
    d2y = q1y - q0y
    d2z = q1z - q0z
    rx = p0x - q0x
    ry = p0y - q0y
    rz = p0z - q0z

    e = d2x * d2x + d2y * d2y + d2z * d2z
    f = d2x * rx + d2y * ry + d2z * rz
    c = dx * rx + dy * ry + dz * rz
    b = dx * d2x + dy * d2y + dz * d2z

    safe_e = np.where(e > _EPS, e, 1.0)
    if a_val <= _EPS:
        s = np.zeros_like(e)
        t = np.where(e <= _EPS, 0.0, _clamp01(f / safe_e))
    else:
        inv_a = 1.0 / a_val
        denom = a_val * e - b * b
        non_par = denom > (_PARALLEL_TOL * a_val * e)
        safe_den = np.where(non_par, denom, 1.0)

        s_gen = np.where(non_par, _clamp01((b * f - c * e) / safe_den), 0.0)
        t_nom = b * s_gen + f
        t_low = t_nom < 0.0
        t_high = t_nom > e
        t_gen = np.where(t_low, 0.0, np.where(t_high, 1.0, t_nom / safe_e))
        s_gen = np.where(t_low, _clamp01(-c * inv_a), np.where(t_high, _clamp01((b - c) * inv_a), s_gen))

        e_deg = e <= _EPS
        s = np.where(e_deg, _clamp01(-c * inv_a), s_gen)
        t = np.where(e_deg, 0.0, t_gen)

    c1x = p0x + s * dx
    c1y = p0y + s * dy
    c1z = p0z + s * dz
    c2x = q0x + t * d2x
    c2y = q0y + t * d2y
    c2z = q0z + t * d2z
    dfx = c2x - c1x
    dfy = c2y - c1y
    dfz = c2z - c1z
    dist_sq = dfx * dfx + dfy * dfy + dfz * dfz
    idx = int(np.argmin(dist_sq))
    return (
        float(dist_sq[idx]),
        np.array([float(c1x[idx]), float(c1y[idx]), float(c1z[idx])], dtype=np.float64),
        np.array([float(c2x[idx]), float(c2y[idx]), float(c2z[idx])], dtype=np.float64),
    )


def capsule_capsule_closest_batch(
    caps_a: list[Capsule],
    caps_b: list[Capsule],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(signed_dist_mm, pts_a_world, pts_b_world)`` for all pairs ``(M, N)``."""
    m = len(caps_a)
    n = len(caps_b)
    if m == 0 or n == 0:
        return (
            np.empty((m, n), dtype=np.float64),
            np.empty((m, n, 3), dtype=np.float64),
            np.empty((m, n, 3), dtype=np.float64),
        )

    p0 = np.array([c.p0 for c in caps_a], dtype=np.float64)[:, None, :]
    p1 = np.array([c.p1 for c in caps_a], dtype=np.float64)[:, None, :]
    q0 = np.array([c.p0 for c in caps_b], dtype=np.float64)[None, :, :]
    q1 = np.array([c.p1 for c in caps_b], dtype=np.float64)[None, :, :]
    ra = np.array([c.radius_mm for c in caps_a], dtype=np.float64)[:, None]
    rb = np.array([c.radius_mm for c in caps_b], dtype=np.float64)[None, :]

    dist_sq, c1, c2 = _closest_points_segments_broadcast(p0, p1, q0, q1)
    d_center = np.sqrt(np.maximum(dist_sq, 0.0))
    signed_dist = d_center - (ra + rb)

    # Push closest centerline points onto capsule surfaces along unit separation vector.
    nonzero = d_center > _EPS
    safe_d = np.where(nonzero, d_center, 1.0)
    unit_dir = np.where(nonzero[..., None], (c2 - c1) / safe_d[..., None], 0.0)
    pts_a = c1 + unit_dir * ra[..., None]
    pts_b = c2 - unit_dir * rb[..., None]
    return signed_dist, pts_a, pts_b


def capsule_capsule_distance_batch(caps_a: list[Capsule], caps_b: list[Capsule]) -> np.ndarray:
    """Return vectorized signed surface distance matrix ``(len(caps_a), len(caps_b))`` in mm.

    Negative values indicate penetration depth.
    """
    signed_dist, _, _ = capsule_capsule_closest_batch(caps_a, caps_b)
    return signed_dist


def _closest_point_triangles_1d(
    px: float,
    py: float,
    pz: float,
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    bz: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    abx: np.ndarray,
    aby: np.ndarray,
    abz: np.ndarray,
    acx: np.ndarray,
    acy: np.ndarray,
    acz: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Fast scalar-component Ericson ClosestPtPointTriangle (Section 5.1.5)."""
    apx = px - ax
    apy = py - ay
    apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    reg_a = (d1 <= 0.0) & (d2 <= 0.0)

    bpx = px - bx
    bpy = py - by
    bpz = pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    reg_b = (d3 >= 0.0) & (d4 <= d3)

    vc = d1 * d4 - d3 * d2
    den_ab = d1 - d3
    ok_ab = np.abs(den_ab) > _DEG_DENOM_TOL
    v_ab = np.where(ok_ab, d1 / np.where(ok_ab, den_ab, 1.0), 0.0)
    reg_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)

    cpx = px - cx
    cpy = py - cy
    cpz = pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    reg_c = (d6 >= 0.0) & (d5 <= d6)

    vb = d5 * d2 - d1 * d6
    den_ac = d2 - d6
    ok_ac = np.abs(den_ac) > _DEG_DENOM_TOL
    w_ac = np.where(ok_ac, d2 / np.where(ok_ac, den_ac, 1.0), 0.0)
    reg_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)

    va = d3 * d6 - d5 * d4
    d4_d3 = d4 - d3
    d5_d6 = d5 - d6
    den_bc = d4_d3 + d5_d6
    ok_bc = np.abs(den_bc) > _DEG_DENOM_TOL
    w_bc = np.where(ok_bc, d4_d3 / np.where(ok_bc, den_bc, 1.0), 0.0)
    reg_bc = (va <= 0.0) & (d4_d3 >= 0.0) & (d5_d6 >= 0.0)

    den_face = va + vb + vc
    ok_face = np.abs(den_face) > _DEG_DENOM_TOL
    inv_face = np.where(ok_face, 1.0 / np.where(ok_face, den_face, 1.0), 0.0)
    v_face = vb * inv_face
    w_face = vc * inv_face

    # Combine Voronoi regions cleanly via nested component selection (zero 2D broadcasts).
    tx = np.where(
        reg_a, ax,
        np.where(reg_b, bx,
        np.where(reg_ab, ax + v_ab * abx,
        np.where(reg_c, cx,
        np.where(reg_ac, ax + w_ac * acx,
        np.where(reg_bc, bx + w_bc * (cx - bx), ax + v_face * abx + w_face * acx))))),
    )
    ty = np.where(
        reg_a, ay,
        np.where(reg_b, by,
        np.where(reg_ab, ay + v_ab * aby,
        np.where(reg_c, cy,
        np.where(reg_ac, ay + w_ac * acy,
        np.where(reg_bc, by + w_bc * (cy - by), ay + v_face * aby + w_face * acy))))),
    )
    tz = np.where(
        reg_a, az,
        np.where(reg_b, bz,
        np.where(reg_ab, az + v_ab * abz,
        np.where(reg_c, cz,
        np.where(reg_ac, az + w_ac * acz,
        np.where(reg_bc, bz + w_bc * (cz - bz), az + v_face * abz + w_face * acz))))),
    )

    dfx = tx - px
    dfy = ty - py
    dfz = tz - pz
    d_sq = dfx * dfx + dfy * dfy + dfz * dfz
    idx = int(np.argmin(d_sq))
    return float(d_sq[idx]), np.array([float(tx[idx]), float(ty[idx]), float(tz[idx])], dtype=np.float64)


def _eval_segment_triangles_exact(
    p0: np.ndarray,
    p1: np.ndarray,
    cache: TriangleMeshCache,
    idx: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return exact minimum ``(dist_sq, c_seg, c_tri)`` between segment ``[p0, p1]`` and triangles."""
    p0x, p0y, p0z = float(p0[0]), float(p0[1]), float(p0[2])
    p1x, p1y, p1z = float(p1[0]), float(p1[1]), float(p1[2])
    dx = p1x - p0x
    dy = p1y - p0y
    dz = p1z - p0z
    a_val = dx * dx + dy * dy + dz * dz

    ax = cache.ax[idx]
    ay = cache.ay[idx]
    az = cache.az[idx]
    bx = cache.bx[idx]
    by = cache.by[idx]
    bz = cache.bz[idx]
    cx = cache.cx[idx]
    cy = cache.cy[idx]
    cz = cache.cz[idx]
    e1x = cache.e1x[idx]
    e1y = cache.e1y[idx]
    e1z = cache.e1z[idx]
    e2x = cache.e2x[idx]
    e2y = cache.e2y[idx]
    e2z = cache.e2z[idx]

    # 1) Scalar-component Möller-Trumbore segment-triangle intersection test (distance == 0).
    hx = dy * e2z - dz * e2y
    hy = dz * e2x - dx * e2z
    hz = dx * e2y - dy * e2x
    det = e1x * hx + e1y * hy + e1z * hz
    valid = np.abs(det) > _EPS
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    sx = p0x - ax
    sy = p0y - ay
    sz = p0z - az
    u = inv_det * (sx * hx + sy * hy + sz * hz)
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = inv_det * (dx * qx + dy * qy + dz * qz)
    t = inv_det * (e2x * qx + e2y * qy + e2z * qz)
    hit = (
        valid
        & (u >= -_EPS)
        & (v >= -_EPS)
        & ((u + v) <= 1.0 + _EPS)
        & (t >= -_EPS)
        & (t <= 1.0 + _EPS)
    )
    if np.any(hit):
        hit_pos = int(np.argmax(hit))
        t_hit = float(min(1.0, max(0.0, float(t[hit_pos]))))
        pt = np.array([p0x + t_hit * dx, p0y + t_hit * dy, p0z + t_hit * dz], dtype=np.float64)
        return 0.0, pt, pt.copy()

    # 2) Segment endpoints to triangle faces/edges/vertices.
    best_d_sq, best_c_tri = _closest_point_triangles_1d(
        p0x, p0y, p0z, ax, ay, az, bx, by, bz, cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z
    )
    best_c_seg = p0.copy()

    d1_sq, c_tri_1 = _closest_point_triangles_1d(
        p1x, p1y, p1z, ax, ay, az, bx, by, bz, cx, cy, cz, e1x, e1y, e1z, e2x, e2y, e2z
    )
    if d1_sq < best_d_sq:
        best_d_sq = d1_sq
        best_c_seg = p1.copy()
        best_c_tri = c_tri_1

    # 3) Segment interior to the 3 triangle edges.
    if best_d_sq > 0.0:
        for q0x, q0y, q0z, q1x, q1y, q1z in (
            (ax, ay, az, bx, by, bz),
            (bx, by, bz, cx, cy, cz),
            (cx, cy, cz, ax, ay, az),
        ):
            de_sq, c_seg_e, c_tri_e = _closest_segment_vs_segments_1d(
                p0x, p0y, p0z, dx, dy, dz, a_val, q0x, q0y, q0z, q1x, q1y, q1z
            )
            if de_sq < best_d_sq:
                best_d_sq = de_sq
                best_c_seg = c_seg_e
                best_c_tri = c_tri_e

    return best_d_sq, best_c_seg, best_c_tri


def capsule_cached_mesh_closest(
    p0: np.ndarray,
    p1: np.ndarray,
    radius_mm: float,
    cache: TriangleMeshCache,
    *,
    exclude_center: np.ndarray | None = None,
    exclude_radius_mm: float = 0.0,
    upper_bound_mm: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact capsule-to-mesh clearance with AABB branch-and-bound pruning.

    When ``upper_bound_mm`` is provided and the capsule cannot beat it, returns
    ``(math.inf, zero, zero)`` immediately without running narrow-phase math.
    Otherwise returns ``(signed_clearance_mm, pt_capsule_local, pt_mesh_local)``.
    """
    n_tri = cache.a.shape[0]
    if n_tri == 0:
        zero = np.zeros(3, dtype=np.float64)
        return math.inf, zero, zero

    # Instant whole-mesh AABB rejection when caller already holds a tighter clearance.
    has_ub = upper_bound_mm is not None and math.isfinite(upper_bound_mm)
    ub_d_sq = math.inf
    if has_ub:
        ub_d = upper_bound_mm + radius_mm
        if ub_d <= 0.0:
            ub_d_sq = 0.0
        else:
            ub_d_sq = ub_d * ub_d
            if segment_aabb_lower_bound_sq(p0, p1, cache.bbox_min, cache.bbox_max) >= ub_d_sq * (1.0 + 1e-12):
                zero = np.zeros(3, dtype=np.float64)
                return math.inf, zero, zero

    smin_x = min(float(p0[0]), float(p1[0]))
    smax_x = max(float(p0[0]), float(p1[0]))
    smin_y = min(float(p0[1]), float(p1[1]))
    smax_y = max(float(p0[1]), float(p1[1]))
    smin_z = min(float(p0[2]), float(p1[2]))
    smax_z = max(float(p0[2]), float(p1[2]))

    dx = np.maximum(0.0, np.maximum(cache.min_x - smax_x, smin_x - cache.max_x))
    dy = np.maximum(0.0, np.maximum(cache.min_y - smax_y, smin_y - cache.max_y))
    dz = np.maximum(0.0, np.maximum(cache.min_z - smax_z, smin_z - cache.max_z))
    lb_sq = dx * dx + dy * dy + dz * dz

    if exclude_center is not None and exclude_radius_mm > 0.0:
        excl = np.asarray(exclude_center, dtype=np.float64)
        if excl.shape != (3,):
            raise ValueError(f"exclude_center must have shape (3,), got {excl.shape}")
        delta = cache.tri_centroids - excl
        excl_mask = (
            delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1] + delta[:, 2] * delta[:, 2]
        ) <= (exclude_radius_mm * exclude_radius_mm)
        if np.any(excl_mask):
            lb_sq[excl_mask] = math.inf

    if has_ub:
        active_idx = np.flatnonzero(lb_sq * (1.0 - 1e-12) < ub_d_sq)
    else:
        active_idx = np.flatnonzero(np.isfinite(lb_sq))

    if active_idx.size == 0:
        zero = np.zeros(3, dtype=np.float64)
        return math.inf, zero, zero

    active_lb = lb_sq[active_idx]
    if active_idx.size <= _INITIAL_CANDIDATES:
        first_idx = active_idx
        rest_idx = np.empty(0, dtype=np.int64)
    else:
        part = np.argpartition(active_lb, _INITIAL_CANDIDATES)[:_INITIAL_CANDIDATES]
        first_idx = active_idx[part]
        mask_first = np.zeros(active_idx.size, dtype=bool)
        mask_first[part] = True
        rest_idx = active_idx[~mask_first]

    best_d_sq, best_c_seg, best_c_tri = _eval_segment_triangles_exact(p0, p1, cache, first_idx)

    # Exact branch-and-bound against both the best distance found so far and caller upper bound.
    bound_sq = min(best_d_sq, ub_d_sq)
    if bound_sq > 0.0 and rest_idx.size > 0:
        surv_mask = lb_sq[rest_idx] * (1.0 - 1e-12) < bound_sq
        if np.any(surv_mask):
            surv_idx = rest_idx[surv_mask]
            d_sq_2, c_seg_2, c_tri_2 = _eval_segment_triangles_exact(p0, p1, cache, surv_idx)
            if d_sq_2 < best_d_sq:
                best_d_sq = d_sq_2
                best_c_seg = c_seg_2
                best_c_tri = c_tri_2

    d_center = math.sqrt(max(best_d_sq, 0.0))
    signed_dist = d_center - radius_mm
    if d_center > _EPS:
        unit_dir = (best_c_tri - best_c_seg) / d_center
        pt_cap = best_c_seg + unit_dir * radius_mm
    else:
        pt_cap = best_c_seg.copy()
    return signed_dist, pt_cap, best_c_tri


def capsule_mesh_distance(
    capsule: Capsule,
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    *,
    exclude_center: np.ndarray | None = None,
    exclude_radius_mm: float = 0.0,
) -> float:
    """Return exact signed surface distance (mm) from a capsule to a triangle mesh.

    Triangles whose centroids lie within ``exclude_radius_mm`` of ``exclude_center``
    are ignored (used to exclude the local weld pool under the optical laser focus).
    """
    cache = TriangleMeshCache(mesh_vertices, mesh_faces)
    signed_dist, _, _ = capsule_cached_mesh_closest(
        capsule.p0,
        capsule.p1,
        capsule.radius_mm,
        cache,
        exclude_center=exclude_center,
        exclude_radius_mm=exclude_radius_mm,
    )
    return signed_dist
