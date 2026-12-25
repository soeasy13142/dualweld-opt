"""Vectorized dual-mesh and single-mesh 3D welding seam extraction (pure NumPy/SciPy)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

_AREA_EPS = 1e-12
_PLANE_EPS = 1e-9
_COPLANAR_SIN_TOL = 1e-7
_SEG_LEN_EPS = 1e-5
_COPLANAR_BISECTOR_TOL = 1e-3
_CROSS_FALLBACK_TOL = 1e-6


@dataclass(slots=True)
class _BVHNode:
    box_min: np.ndarray
    box_max: np.ndarray
    start: int
    end: int
    left: int = -1
    right: int = -1


def _build_bvh(tri_mins: np.ndarray, tri_maxs: np.ndarray, leaf_size: int = 16) -> tuple[list[_BVHNode], np.ndarray]:
    """Build a compact iterative AABB BVH over triangle bounding boxes."""
    count = len(tri_mins)
    order = np.arange(count, dtype=np.int64)
    centers = 0.5 * (tri_mins + tri_maxs)
    nodes: list[_BVHNode] = []

    def _build(start: int, end: int) -> int:
        idx = order[start:end]
        b_min = tri_mins[idx].min(axis=0)
        b_max = tri_maxs[idx].max(axis=0)
        node_idx = len(nodes)
        nodes.append(_BVHNode(box_min=b_min, box_max=b_max, start=start, end=end))
        if end - start <= leaf_size:
            return node_idx
        extent = b_max - b_min
        axis = int(np.argmax(extent))
        local = idx[np.argsort(centers[idx, axis], kind="mergesort")]
        order[start:end] = local
        mid = (start + end) // 2
        nodes[node_idx].left = _build(start, mid)
        nodes[node_idx].right = _build(mid, end)
        return node_idx

    if count > 0:
        _build(0, count)
    return nodes, order


def _boxes_overlap(min_a: np.ndarray, max_a: np.ndarray, min_b: np.ndarray, max_b: np.ndarray) -> bool:
    return bool(
        min_a[0] <= max_b[0]
        and max_a[0] >= min_b[0]
        and min_a[1] <= max_b[1]
        and max_a[1] >= min_b[1]
        and min_a[2] <= max_b[2]
        and max_a[2] >= min_b[2]
    )


def _broad_phase_pairs(
    tri_mins_a: np.ndarray,
    tri_maxs_a: np.ndarray,
    tri_mins_b: np.ndarray,
    tri_maxs_b: np.ndarray,
    pad: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Return candidate overlapping triangle index pairs (idx_a, idx_b)."""
    if len(tri_mins_a) == 0 or len(tri_mins_b) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    min_a_pad = tri_mins_a - pad
    max_a_pad = tri_maxs_a + pad
    min_b_pad = tri_mins_b - pad
    max_b_pad = tri_maxs_b + pad

    nodes_a, order_a = _build_bvh(min_a_pad, max_a_pad)
    nodes_b, order_b = _build_bvh(min_b_pad, max_b_pad)

    pairs_a: list[np.ndarray] = []
    pairs_b: list[np.ndarray] = []
    stack: list[tuple[int, int]] = [(0, 0)]

    while stack:
        ia, ib = stack.pop()
        na = nodes_a[ia]
        nb = nodes_b[ib]
        if not _boxes_overlap(na.box_min, na.box_max, nb.box_min, nb.box_max):
            continue

        leaf_a = na.left == -1
        leaf_b = nb.left == -1
        if leaf_a and leaf_b:
            ga = order_a[na.start : na.end]
            gb = order_b[nb.start : nb.end]
            # Vectorized pairwise AABB filter inside leaf pair.
            ov = (
                (min_a_pad[ga, None, 0] <= max_b_pad[None, gb, 0])
                & (max_a_pad[ga, None, 0] >= min_b_pad[None, gb, 0])
                & (min_a_pad[ga, None, 1] <= max_b_pad[None, gb, 1])
                & (max_a_pad[ga, None, 1] >= min_b_pad[None, gb, 1])
                & (min_a_pad[ga, None, 2] <= max_b_pad[None, gb, 2])
                & (max_a_pad[ga, None, 2] >= min_b_pad[None, gb, 2])
            )
            ra, rb = np.nonzero(ov)
            if ra.size > 0:
                pairs_a.append(ga[ra])
                pairs_b.append(gb[rb])
        elif leaf_b or (not leaf_a and (na.end - na.start) >= (nb.end - nb.start)):
            stack.append((na.left, ib))
            stack.append((na.right, ib))
        else:
            stack.append((ia, nb.left))
            stack.append((ia, nb.right))

    if not pairs_a:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(pairs_a), np.concatenate(pairs_b)


def prepare_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copy a mesh, strip degenerate faces, and repair consistent outward normals."""
    cleaned = mesh.copy()
    if len(cleaned.faces) == 0:
        return cleaned

    tris = cleaned.vertices[cleaned.faces]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    valid_mask = np.linalg.norm(cross, axis=1) > _AREA_EPS
    if not np.all(valid_mask):
        cleaned.update_faces(valid_mask)
        cleaned.remove_unreferenced_vertices()

    if len(cleaned.faces) == 0:
        return cleaned

    trimesh.repair.fix_winding(cleaned)
    trimesh.repair.fix_normals(cleaned, multibody=True)
    return cleaned


def _triangle_plane_interval(
    verts: np.ndarray,
    dists: np.ndarray,
    d_hat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intersect triangles (K, 3, 3) with a plane given vertex signed distances (K, 3).

    Returns (p_lo, p_hi, t_lo, t_hi, valid) projected along unit line direction d_hat.
    """
    k = len(verts)
    d = np.where(np.abs(dists) <= _PLANE_EPS, 0.0, dists)

    # 3 vertices on plane + 3 strict edge crossings -> at most 6 candidate points per triangle.
    cands = np.zeros((k, 6, 3), dtype=np.float64)
    mask = np.zeros((k, 6), dtype=bool)

    for vi in range(3):
        on_plane = d[:, vi] == 0.0
        cands[on_plane, vi] = verts[on_plane, vi]
        mask[on_plane, vi] = True

    edges = ((0, 1), (1, 2), (2, 0))
    for ei, (i, j) in enumerate(edges):
        di = d[:, i]
        dj = d[:, j]
        cross_mask = (di * dj) < 0.0
        if np.any(cross_mask):
            denom = di[cross_mask] - dj[cross_mask]
            alpha = (di[cross_mask] / denom)[:, None]
            cands[cross_mask, 3 + ei] = verts[cross_mask, i] + alpha * (
                verts[cross_mask, j] - verts[cross_mask, i]
            )
            mask[cross_mask, 3 + ei] = True

    proj = np.einsum("kij,kj->ki", cands, d_hat)
    proj_lo = np.where(mask, proj, np.inf)
    proj_hi = np.where(mask, proj, -np.inf)

    idx_lo = np.argmin(proj_lo, axis=1)
    idx_hi = np.argmax(proj_hi, axis=1)
    rows = np.arange(k, dtype=np.int64)
    t_lo = proj_lo[rows, idx_lo]
    t_hi = proj_hi[rows, idx_hi]
    p_lo = cands[rows, idx_lo]
    p_hi = cands[rows, idx_hi]
    valid = (np.sum(mask, axis=1) >= 2) & np.isfinite(t_lo) & np.isfinite(t_hi)
    return p_lo, p_hi, t_lo, t_hi, valid


def _moller_triangle_segments(
    tris_a: np.ndarray,
    norms_a: np.ndarray,
    tris_b: np.ndarray,
    norms_b: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact non-coplanar Möller triangle-triangle intersection segments."""
    if idx_a.size == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )

    va = tris_a[idx_a]
    vb = tris_b[idx_b]
    na = norms_a[idx_a]
    nb = norms_b[idx_b]

    # Signed distances of A vertices to plane of B.
    da = np.einsum("kij,kj->ki", va - vb[:, :1, :], nb)
    keep = ~(np.all(da > _PLANE_EPS, axis=1) | np.all(da < -_PLANE_EPS, axis=1))
    if not np.any(keep):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    va, vb, na, nb, da = va[keep], vb[keep], na[keep], nb[keep], da[keep]

    # Signed distances of B vertices to plane of A.
    db = np.einsum("kij,kj->ki", vb - va[:, :1, :], na)
    keep = ~(np.all(db > _PLANE_EPS, axis=1) | np.all(db < -_PLANE_EPS, axis=1))
    if not np.any(keep):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    va, vb, na, nb, da, db = va[keep], vb[keep], na[keep], nb[keep], da[keep], db[keep]

    # Intersection line direction D = nA x nB.
    line_dir = np.cross(na, nb)
    line_norm = np.linalg.norm(line_dir, axis=1)
    keep = line_norm >= _COPLANAR_SIN_TOL
    if not np.any(keep):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    va, vb, na, nb, da, db = va[keep], vb[keep], na[keep], nb[keep], da[keep], db[keep]
    d_hat = line_dir[keep] / line_norm[keep, None]

    pa_lo, pa_hi, ta_lo, ta_hi, valid_a = _triangle_plane_interval(va, da, d_hat)
    pb_lo, pb_hi, tb_lo, tb_hi, valid_b = _triangle_plane_interval(vb, db, d_hat)

    t_lo = np.maximum(ta_lo, tb_lo)
    t_hi = np.minimum(ta_hi, tb_hi)
    valid = valid_a & valid_b & ((t_hi - t_lo) > _SEG_LEN_EPS)
    if not np.any(valid):
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )

    use_a_lo = (ta_lo >= tb_lo)[valid, None]
    use_a_hi = (ta_hi <= tb_hi)[valid, None]
    p0 = np.where(use_a_lo, pa_lo[valid], pb_lo[valid])
    p1 = np.where(use_a_hi, pa_hi[valid], pb_hi[valid])
    na_out = na[valid]
    nb_out = nb[valid]

    seg_len = np.linalg.norm(p1 - p0, axis=1)
    len_keep = seg_len > _SEG_LEN_EPS
    return p0[len_keep], p1[len_keep], na_out[len_keep], nb_out[len_keep]


def _safe_unit(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if math.isfinite(norm) and norm > 1e-12:
        return vec / norm
    if fallback is not None:
        fb_norm = float(np.linalg.norm(fallback))
        if math.isfinite(fb_norm) and fb_norm > 1e-12:
            return fallback / fb_norm
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _compute_pool_normal(
    tangent: np.ndarray,
    n_a: np.ndarray,
    n_b: np.ndarray,
    prev_normal: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Compute exterior molten-pool bisector normal and dihedral opening angle (rad)."""
    ua = _safe_unit(n_a)
    ub = _safe_unit(n_b, fallback=ua)
    dihedral = float(np.arccos(np.clip(-float(np.dot(ua, ub)), -1.0, 1.0)))

    bisector = ua + ub
    if float(np.linalg.norm(bisector)) >= _COPLANAR_BISECTOR_TOL:
        out = bisector / float(np.linalg.norm(bisector))
        return out, dihedral

    # Near-180 deg coplanar fallback (||n_A + n_B|| < 1e-3): tangent x outward normal.
    ut = _safe_unit(tangent, fallback=np.array([1.0, 0.0, 0.0], dtype=np.float64))
    cand = np.cross(ut, ua)
    if float(np.linalg.norm(cand)) >= _CROSS_FALLBACK_TOL:
        out = cand / float(np.linalg.norm(cand))
        if prev_normal is not None and float(np.dot(out, prev_normal)) < 0.0:
            out = -out
        return out, dihedral

    out = ua
    if prev_normal is not None and float(np.dot(out, prev_normal)) < 0.0:
        out = -out
    return out, dihedral


def _polyline_length(pts: np.ndarray, closed: bool) -> float:
    if len(pts) < 2:
        return 0.0
    length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    if closed:
        length += float(np.linalg.norm(pts[0] - pts[-1]))
    return length


def _chain_segments_into_components(
    p0: np.ndarray,
    p1: np.ndarray,
    n_a: np.ndarray,
    n_b: np.ndarray,
    *,
    closed_hint: bool | None = None,
    symmetric_edges: bool = False,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Weld raw segment endpoints into a topological graph and trace ordered components.

    Returns ``(points_mm, pool_normals, dihedral_rad, is_closed)`` sorted descending by arc length.
    """
    seg_count = len(p0)
    if seg_count == 0:
        return []

    endpoints = np.vstack([p0, p1])
    bbox_diag = float(np.linalg.norm(endpoints.max(axis=0) - endpoints.min(axis=0)))
    weld_tol = min(0.1, max(1e-2, 1e-5 * bbox_diag))

    # Union-Find vertex welding via KD-tree.
    n_pts = len(endpoints)
    parent = np.arange(n_pts, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    tree = cKDTree(endpoints)
    for i, j in tree.query_pairs(r=weld_tol):
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    roots = np.array([_find(i) for i in range(n_pts)], dtype=np.int64)
    unique_roots, inverse = np.unique(roots, return_inverse=True)
    n_verts = len(unique_roots)
    verts = np.zeros((n_verts, 3), dtype=np.float64)
    counts = np.zeros(n_verts, dtype=np.float64)
    np.add.at(verts, inverse, endpoints)
    np.add.at(counts, inverse, 1.0)
    verts /= counts[:, None]

    # Deduplicate undirected edges and accumulate length-weighted triangle normals.
    edge_map: dict[tuple[int, int], list[np.ndarray | float]] = {}
    for s in range(seg_count):
        u = int(inverse[s])
        v = int(inverse[seg_count + s])
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        seg_len = float(np.linalg.norm(verts[v] - verts[u]))
        if seg_len <= _SEG_LEN_EPS:
            continue
        entry = edge_map.get(key)
        if entry is None:
            edge_map[key] = [n_a[s] * seg_len, n_b[s] * seg_len, seg_len]
        else:
            entry[0] = entry[0] + n_a[s] * seg_len  # type: ignore[operator]
            entry[1] = entry[1] + n_b[s] * seg_len  # type: ignore[operator]
            entry[2] = float(entry[2]) + seg_len  # type: ignore[arg-type]

    if not edge_map:
        return []

    adj: dict[int, set[int]] = {}
    for u, v in edge_map:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    # Prune tiny dead-end spurs attached to branching vertices (e.g. float32 corner ticks).
    spur_tol = max(0.05, 5.0 * weld_tol)
    pruned = True
    while pruned:
        pruned = False
        for u in list(adj.keys()):
            nbrs = adj.get(u)
            if not nbrs or len(nbrs) != 1:
                continue
            v = next(iter(nbrs))
            if len(adj.get(v, ())) < 3:
                continue
            key = (u, v) if u < v else (v, u)
            if float(edge_map[key][2]) <= spur_tol:  # type: ignore[arg-type]
                adj[v].remove(u)
                del adj[u]
                del edge_map[key]
                pruned = True

    # Connected component decomposition.
    visited: set[int] = set()
    components: list[set[int]] = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        comp: set[int] = set()
        queue = [start]
        visited.add(start)
        while queue:
            cur = queue.pop()
            comp.add(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        components.append(comp)

    results: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, bool]] = []

    def _edge_normals(u: int, v: int) -> tuple[np.ndarray, np.ndarray]:
        key = (u, v) if u < v else (v, u)
        na_sum, nb_sum, _ = edge_map[key]
        ua = _safe_unit(np.asarray(na_sum, dtype=np.float64))
        ub = _safe_unit(np.asarray(nb_sum, dtype=np.float64), fallback=ua)
        return ua, ub

    def _orient_closed_loop(order: list[int]) -> list[int]:
        pts_l = verts[order]
        center = pts_l.mean(axis=0)
        rel = pts_l - center
        area_vec = np.sum(np.cross(rel, np.roll(rel, -1, axis=0)), axis=0)
        if abs(float(area_vec[2])) > 1e-3:
            if area_vec[2] < 0.0:
                order = [order[0], *reversed(order[1:])]
        else:
            dom = int(np.argmax(np.abs(area_vec)))
            if area_vec[dom] < 0.0:
                order = [order[0], *reversed(order[1:])]
        return order

    def _trace_component(comp: set[int]) -> list[tuple[list[int], bool]]:
        comp_edges = {
            (u, v) if u < v else (v, u)
            for u in comp
            for v in adj[u]
            if v in comp
        }
        unused = set(comp_edges)
        trails: list[tuple[list[int], bool]] = []

        def _edge_key(u: int, v: int) -> tuple[int, int]:
            return (u, v) if u < v else (v, u)

        def _vertex_sort_key(v: int) -> tuple[float, float, float]:
            return (float(verts[v, 0]), float(verts[v, 1]), float(verts[v, 2]))

        while unused:
            # Count remaining degree per vertex in unused edges.
            rem_deg: dict[int, int] = {}
            for u, v in unused:
                rem_deg[u] = rem_deg.get(u, 0) + 1
                rem_deg[v] = rem_deg.get(v, 0) + 1

            deg1 = [v for v, d in rem_deg.items() if d == 1]
            if deg1:
                start = min(deg1, key=_vertex_sort_key)
            else:
                start = min(rem_deg.keys(), key=_vertex_sort_key)

            trail = [start]
            cur = start
            prev_dir: np.ndarray | None = None
            while True:
                cands = [nxt for nxt in adj[cur] if _edge_key(cur, nxt) in unused]
                if not cands:
                    break
                if len(cands) == 1 or prev_dir is None:
                    nxt = min(cands, key=_vertex_sort_key)
                else:
                    best_score = -2.0
                    nxt = cands[0]
                    for c in cands:
                        step_dir = _safe_unit(verts[c] - verts[cur])
                        score = float(np.dot(prev_dir, step_dir))
                        if score > best_score:
                            best_score = score
                            nxt = c
                unused.remove(_edge_key(cur, nxt))
                prev_dir = _safe_unit(verts[nxt] - verts[cur], fallback=prev_dir)
                if nxt == start:
                    trail.append(nxt)
                    break
                trail.append(nxt)
                cur = nxt

            is_cycle = len(trail) >= 4 and trail[0] == trail[-1]
            if is_cycle:
                trail = trail[:-1]
            if len(trail) >= 2:
                trails.append((trail, is_cycle))
        return trails

    for comp in components:
        for trail, is_cycle in _trace_component(comp):
            if is_cycle:
                trail = _orient_closed_loop(trail)
            pts_comp = verts[trail]
            m = len(pts_comp)
            if m < 2:
                continue

            closed_eff = is_cycle
            if not closed_eff and closed_hint is True and m >= 4:
                gap = float(np.linalg.norm(pts_comp[-1] - pts_comp[0]))
                if gap <= 2.0:
                    closed_eff = True

            # Accumulate per-vertex (n_a, n_b) and symmetric per-edge dihedrals from incident edges.
            na_vert = np.zeros((m, 3), dtype=np.float64)
            nb_vert = np.zeros((m, 3), dtype=np.float64)
            dih_vert = np.zeros(m, dtype=np.float64)
            w_vert = np.zeros(m, dtype=np.float64)
            n_edges = m if closed_eff else m - 1
            for i in range(n_edges):
                j = (i + 1) % m
                u, v = trail[i], trail[j]
                if ((u, v) if u < v else (v, u)) in edge_map:
                    ua, ub = _edge_normals(u, v)
                    edge_vec = pts_comp[j] - pts_comp[i]
                    seg_len = float(np.linalg.norm(edge_vec))
                    w = max(seg_len, _SEG_LEN_EPS)
                    edge_dih = float(np.arccos(np.clip(-float(np.dot(ua, ub)), -1.0, 1.0)))
                    dih_vert[i] += edge_dih * w
                    dih_vert[j] += edge_dih * w
                    w_vert[i] += w
                    w_vert[j] += w
                    if symmetric_edges and seg_len > _SEG_LEN_EPS:
                        edge_dir = edge_vec / seg_len
                        if float(np.dot(np.cross(edge_dir, ua), ub)) < 0.0:
                            ua, ub = ub, ua
                    na_vert[i] += ua * w
                    nb_vert[i] += ub * w
                    na_vert[j] += ua * w
                    nb_vert[j] += ub * w

            pool_normals = np.zeros((m, 3), dtype=np.float64)
            dihedrals = np.zeros(m, dtype=np.float64)
            prev_n: np.ndarray | None = None
            for i in range(m):
                if closed_eff:
                    tangent = pts_comp[(i + 1) % m] - pts_comp[(i - 1) % m]
                elif i == 0:
                    tangent = pts_comp[1] - pts_comp[0]
                elif i == m - 1:
                    tangent = pts_comp[-1] - pts_comp[-2]
                else:
                    tangent = pts_comp[i + 1] - pts_comp[i - 1]
                pn, dih_fallback = _compute_pool_normal(
                    tangent, na_vert[i], nb_vert[i], prev_normal=prev_n
                )
                pool_normals[i] = pn
                dihedrals[i] = (dih_vert[i] / w_vert[i]) if w_vert[i] > 0.0 else dih_fallback
                prev_n = pn

            length = _polyline_length(pts_comp, closed=closed_eff)
            if length > _SEG_LEN_EPS:
                results.append((length, pts_comp, pool_normals, dihedrals, closed_eff))

    results.sort(key=lambda item: item[0], reverse=True)
    return [(pts, nrms, dihs, is_cl) for _, pts, nrms, dihs, is_cl in results]


def extract_seam_components_from_dual_mesh(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    *,
    closed_hint: bool | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Extract dual-mesh seam components including exact topological ``is_closed`` flags."""
    ma = prepare_mesh(mesh_a)
    mb = prepare_mesh(mesh_b)
    if len(ma.faces) == 0 or len(mb.faces) == 0:
        return []

    tris_a = np.asarray(ma.vertices[ma.faces], dtype=np.float64)
    tris_b = np.asarray(mb.vertices[mb.faces], dtype=np.float64)
    norms_a = np.asarray(ma.face_normals, dtype=np.float64)
    norms_b = np.asarray(mb.face_normals, dtype=np.float64)

    mins_a = tris_a.min(axis=1)
    maxs_a = tris_a.max(axis=1)
    mins_b = tris_b.min(axis=1)
    maxs_b = tris_b.max(axis=1)

    idx_a, idx_b = _broad_phase_pairs(mins_a, maxs_a, mins_b, maxs_b)
    if idx_a.size == 0:
        return []

    # Process narrow-phase in bounded chunks to cap peak memory on dense meshes.
    chunk_size = 200_000
    p0_chunks: list[np.ndarray] = []
    p1_chunks: list[np.ndarray] = []
    na_chunks: list[np.ndarray] = []
    nb_chunks: list[np.ndarray] = []

    for start in range(0, idx_a.size, chunk_size):
        end = min(start + chunk_size, idx_a.size)
        p0, p1, na, nb = _moller_triangle_segments(
            tris_a, norms_a, tris_b, norms_b, idx_a[start:end], idx_b[start:end]
        )
        if p0.shape[0] > 0:
            p0_chunks.append(p0)
            p1_chunks.append(p1)
            na_chunks.append(na)
            nb_chunks.append(nb)

    if not p0_chunks:
        return []

    return _chain_segments_into_components(
        np.vstack(p0_chunks),
        np.vstack(p1_chunks),
        np.vstack(na_chunks),
        np.vstack(nb_chunks),
        closed_hint=closed_hint,
    )


def extract_seam_from_dual_mesh(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    *,
    closed_hint: bool | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract ordered intersection seam components between two 3D meshes.

    Uses BVH AABB broad-phase culling and vectorized exact Möller
    triangle-triangle intersection without external boolean engines.

    Returns:
        List of ``(points_mm, pool_normals, dihedral_rad)`` tuples sorted
        descending by arc length.
    """
    return [
        (pts, nrms, dihs)
        for pts, nrms, dihs, _ in extract_seam_components_from_dual_mesh(
            mesh_a, mesh_b, closed_hint=closed_hint
        )
    ]


def _closest_points_on_triangles(
    points: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized point-to-triangle closest points (Ericson, RTCD 5.1.5), zero rtree deps.

    Returns (closest_pts (M, 3), tri_indices (M,)).
    """
    m = len(points)
    n = len(tris)
    a = tris[:, 0, :]
    b = tris[:, 1, :]
    c = tris[:, 2, :]
    ab = b - a
    ac = c - a

    best_pts = np.zeros((m, 3), dtype=np.float64)
    best_ids = np.zeros(m, dtype=np.int64)

    # Chunk triangles to keep peak memory small on dense meshes.
    tri_chunk = 2048
    for pi in range(m):
        p = points[pi]
        min_d2 = np.inf
        best_p = a[0]
        best_t = 0
        for s in range(0, n, tri_chunk):
            e = min(s + tri_chunk, n)
            ac_c = ac[s:e]
            ab_c = ab[s:e]
            a_c = a[s:e]
            b_c = b[s:e]
            c_c = c[s:e]

            ap = p[None, :] - a_c
            d1 = np.einsum("ij,ij->i", ab_c, ap)
            d2 = np.einsum("ij,ij->i", ac_c, ap)

            bp = p[None, :] - b_c
            d3 = np.einsum("ij,ij->i", ab_c, bp)
            d4 = np.einsum("ij,ij->i", ac_c, bp)

            cp = p[None, :] - c_c
            d5 = np.einsum("ij,ij->i", ab_c, cp)
            d6 = np.einsum("ij,ij->i", ac_c, cp)

            # Start with interior barycentric projection, then override Voronoi edge/vertex regions.
            vc = d1 * d4 - d3 * d2
            vb = d5 * d2 - d1 * d6
            va = d3 * d6 - d5 * d4
            denom_int = va + vb + vc
            safe_denom = np.where(np.abs(denom_int) > 1e-18, denom_int, 1.0)
            v_int = vb / safe_denom
            w_int = vc / safe_denom
            q = a_c + ab_c * v_int[:, None] + ac_c * w_int[:, None]

            # Edge AC
            m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
            if np.any(m_ac):
                den = d2[m_ac] - d6[m_ac]
                w = np.where(np.abs(den) > 1e-18, d2[m_ac] / np.where(np.abs(den) > 1e-18, den, 1.0), 0.0)
                q[m_ac] = a_c[m_ac] + np.clip(w, 0.0, 1.0)[:, None] * ac_c[m_ac]

            # Edge BC
            m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
            if np.any(m_bc):
                num = d4[m_bc] - d3[m_bc]
                den = num + (d5[m_bc] - d6[m_bc])
                w = np.where(np.abs(den) > 1e-18, num / np.where(np.abs(den) > 1e-18, den, 1.0), 0.0)
                q[m_bc] = b_c[m_bc] + np.clip(w, 0.0, 1.0)[:, None] * (c_c[m_bc] - b_c[m_bc])

            # Edge AB
            m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
            if np.any(m_ab):
                den = d1[m_ab] - d3[m_ab]
                v = np.where(np.abs(den) > 1e-18, d1[m_ab] / np.where(np.abs(den) > 1e-18, den, 1.0), 0.0)
                q[m_ab] = a_c[m_ab] + np.clip(v, 0.0, 1.0)[:, None] * ab_c[m_ab]

            # Vertex regions override edges when closest to a corner.
            m_c = (d6 >= 0.0) & (d5 <= d6)
            if np.any(m_c):
                q[m_c] = c_c[m_c]
            m_b = (d3 >= 0.0) & (d4 <= d3)
            if np.any(m_b):
                q[m_b] = b_c[m_b]
            m_a = (d1 <= 0.0) & (d2 <= 0.0)
            if np.any(m_a):
                q[m_a] = a_c[m_a]

            diff = q - p[None, :]
            d2_all = np.einsum("ij,ij->i", diff, diff)
            local_idx = int(np.argmin(d2_all))
            local_min = float(d2_all[local_idx])
            if local_min < min_d2:
                min_d2 = local_min
                best_p = q[local_idx]
                best_t = s + local_idx

        best_pts[pi] = best_p
        best_ids[pi] = best_t

    return best_pts, best_ids


def _extract_from_guide_polyline(
    mesh: trimesh.Trimesh,
    guide_polyline: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    guide = np.asarray(guide_polyline, dtype=np.float64)
    if guide.ndim != 2 or guide.shape[1] != 3 or len(guide) < 2:
        raise ValueError(f"guide_polyline must have shape (M, 3) with M >= 2, got {guide.shape}")
    if not np.all(np.isfinite(guide)):
        raise ValueError("guide_polyline contains non-finite values")

    tris = np.asarray(mesh.vertices[mesh.faces], dtype=np.float64)
    pts, tri_ids = _closest_points_on_triangles(guide, tris)
    face_normals = np.asarray(mesh.face_normals, dtype=np.float64)

    # Build lightweight face adjacency lookup storing (neighbor_face, edge_v0, edge_v1).
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    adj_neighbors: list[list[tuple[int, np.ndarray, np.ndarray]]] = [[] for _ in range(len(mesh.faces))]
    adj_pairs = np.asarray(mesh.face_adjacency, dtype=np.int64)
    adj_edges = np.asarray(mesh.face_adjacency_edges, dtype=np.int64)
    for (f0, f1), (ev0, ev1) in zip(adj_pairs, adj_edges, strict=True):
        p0, p1 = verts[int(ev0)], verts[int(ev1)]
        adj_neighbors[int(f0)].append((int(f1), p0, p1))
        adj_neighbors[int(f1)].append((int(f0), p0, p1))

    m = len(pts)
    pool_normals = np.zeros((m, 3), dtype=np.float64)
    dihedrals = np.zeros(m, dtype=np.float64)
    prev_n: np.ndarray | None = None
    corner_cos_thresh = math.cos(math.radians(15.0))
    corner_dist_tol = 1.5

    def _pt_seg_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        ab_sq = float(np.dot(ab, ab))
        if ab_sq < 1e-12:
            return float(np.linalg.norm(pt - a))
        t = min(1.0, max(0.0, float(np.dot(pt - a, ab)) / ab_sq))
        return float(np.linalg.norm(pt - (a + t * ab)))

    for i in range(m):
        fid = int(tri_ids[i])
        n0 = _safe_unit(face_normals[fid])
        tangent = pts[1] - pts[0] if i == 0 else (pts[-1] - pts[-2] if i == m - 1 else pts[i + 1] - pts[i - 1])

        best_dot = 1.0
        n_pair = n0
        for nb_id, ep0, ep1 in adj_neighbors[fid]:
            if _pt_seg_dist(pts[i], ep0, ep1) > corner_dist_tol:
                continue
            nb = _safe_unit(face_normals[nb_id], fallback=n0)
            dot_val = float(np.dot(n0, nb))
            if dot_val < best_dot:
                best_dot = dot_val
                n_pair = nb

        if best_dot < corner_cos_thresh:
            pn, dih = _compute_pool_normal(tangent, n0, n_pair, prev_normal=prev_n)
        else:
            pn = n0
            dih = math.pi
        pool_normals[i] = pn
        dihedrals[i] = dih
        prev_n = pn

    return pts, pool_normals, dihedrals


def extract_seam_component_from_single_mesh(
    mesh: trimesh.Trimesh,
    *,
    guide_polyline: np.ndarray | None = None,
    sharp_angle_deg: float = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract a single-mesh seam including its exact topological ``is_closed`` flag."""
    cleaned = prepare_mesh(mesh)
    if len(cleaned.faces) == 0:
        raise ValueError("Input mesh contains no valid faces")

    if guide_polyline is not None:
        pts, nrms, dihs = _extract_from_guide_polyline(cleaned, guide_polyline)
        return pts, nrms, dihs, infer_closed_loop(pts)

    angles = np.asarray(cleaned.face_adjacency_angles, dtype=np.float64)
    edges = np.asarray(cleaned.face_adjacency_edges, dtype=np.int64)
    adj_faces = np.asarray(cleaned.face_adjacency, dtype=np.int64)
    mask = angles >= math.radians(sharp_angle_deg)
    if not np.any(mask):
        raise ValueError(f"No sharp edges found with angle >= {sharp_angle_deg:.1f} deg")

    verts = np.asarray(cleaned.vertices, dtype=np.float64)
    face_norms = np.asarray(cleaned.face_normals, dtype=np.float64)
    sel_edges = edges[mask]
    sel_faces = adj_faces[mask]

    p0 = verts[sel_edges[:, 0]]
    p1 = verts[sel_edges[:, 1]]
    n_a = face_norms[sel_faces[:, 0]]
    n_b = face_norms[sel_faces[:, 1]]

    components = _chain_segments_into_components(p0, p1, n_a, n_b, symmetric_edges=True)
    if not components:
        raise ValueError("Sharp edges could not be assembled into a valid seam curve")
    return components[0]


def extract_seam_from_single_mesh(
    mesh: trimesh.Trimesh,
    *,
    guide_polyline: np.ndarray | None = None,
    sharp_angle_deg: float = 35.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a single ordered seam from a mesh using a guide polyline or sharp dihedral edges."""
    pts, nrms, dihs, _ = extract_seam_component_from_single_mesh(
        mesh, guide_polyline=guide_polyline, sharp_angle_deg=sharp_angle_deg
    )
    return pts, nrms, dihs


def infer_closed_loop(points_mm: np.ndarray) -> bool:
    """Heuristically determine whether an ordered 3D polyline represents a closed loop."""
    pts = np.asarray(points_mm, dtype=np.float64)
    if len(pts) < 4:
        return False
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    median_step = float(np.median(steps)) if len(steps) > 0 else 0.0
    gap = float(np.linalg.norm(pts[-1] - pts[0]))
    return gap <= max(1.0, 3.5 * median_step)
