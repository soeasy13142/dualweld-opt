"""Arc-length C2 cubic B-spline smoothing and rotation-minimizing Bishop framing."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.ndimage import gaussian_filter1d

from dualweld_opt.models import SeamCurve, SeamSample


def _unit(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if math.isfinite(norm) and norm > 1e-12:
        return vec / norm
    if fallback is not None:
        fb_norm = float(np.linalg.norm(fallback))
        if math.isfinite(fb_norm) and fb_norm > 1e-12:
            return fallback / fb_norm
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _any_orthogonal(t: np.ndarray) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(t, ref))) > 0.9:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    return _unit(np.cross(ref, t))


def _deduplicate_polyline(
    points_mm: np.ndarray,
    pool_normals: np.ndarray,
    dihedral_rad: np.ndarray,
    *,
    closed: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove consecutive ultra-short slivers that destabilize cubic spline interpolation."""
    raw_len = float(np.sum(np.linalg.norm(np.diff(points_mm, axis=0), axis=1)))
    if closed and len(points_mm) >= 2:
        raw_len += float(np.linalg.norm(points_mm[0] - points_mm[-1]))
    min_step = max(0.05, 0.0015 * raw_len)

    keep_idx = [0]
    for i in range(1, len(points_mm)):
        if float(np.linalg.norm(points_mm[i] - points_mm[keep_idx[-1]])) >= min_step:
            keep_idx.append(i)

    if closed:
        while len(keep_idx) > 4 and float(np.linalg.norm(points_mm[keep_idx[-1]] - points_mm[keep_idx[0]])) < min_step:
            keep_idx.pop()

    # If aggressive pruning leaves too few knots for cubic spline, fall back to tiny eps.
    if len(keep_idx) < 4:
        keep_idx = [0]
        for i in range(1, len(points_mm)):
            if float(np.linalg.norm(points_mm[i] - points_mm[keep_idx[-1]])) >= 1e-5:
                keep_idx.append(i)
        if closed:
            while len(keep_idx) > 4 and float(np.linalg.norm(points_mm[keep_idx[-1]] - points_mm[keep_idx[0]])) < 1e-5:
                keep_idx.pop()

    idx = np.asarray(keep_idx, dtype=np.int64)
    pts_out = points_mm[idx]
    nrms_out = pool_normals[idx]
    dihs_out = dihedral_rad[idx]

    if len(idx) < 2:
        raise ValueError(f"Need at least 2 distinct seam points for framing, got {len(idx)}")

    # Upsample sparse straight/triangular polylines (2-3 unique points) so k=3 spline is well-posed.
    if len(idx) < 4:
        pts_list: list[np.ndarray] = []
        nrm_list: list[np.ndarray] = []
        dih_list: list[float] = []
        sub = 4
        n_edges = len(idx) if closed else len(idx) - 1
        for i in range(n_edges):
            j = (i + 1) % len(idx)
            stop = sub if (closed or i < n_edges - 1) else sub + 1
            for k in range(stop):
                t = k / sub
                pts_list.append((1.0 - t) * pts_out[i] + t * pts_out[j])
                nrm_list.append(_unit((1.0 - t) * nrms_out[i] + t * nrms_out[j], fallback=nrms_out[i]))
                dih_list.append(float((1.0 - t) * dihs_out[i] + t * dihs_out[j]))
        pts_out = np.vstack(pts_list)
        nrms_out = np.vstack(nrm_list)
        dihs_out = np.asarray(dih_list, dtype=np.float64)

    return pts_out, nrms_out, dihs_out


def _cum_chord_length(points_mm: np.ndarray, *, closed: bool) -> tuple[np.ndarray, float]:
    segs = np.linalg.norm(np.diff(points_mm, axis=0), axis=1)
    s = np.zeros(len(points_mm), dtype=np.float64)
    s[1:] = np.cumsum(segs)
    total = float(s[-1])
    if closed:
        total += float(np.linalg.norm(points_mm[0] - points_mm[-1]))
    return s, total


def _fit_spline(s: np.ndarray, values: np.ndarray, total_length: float, *, closed: bool):
    if closed:
        s_ext = np.append(s, total_length)
        v_ext = np.vstack([values, values[:1]]) if values.ndim == 2 else np.append(values, values[0])
        return make_interp_spline(s_ext, v_ext, k=3, bc_type="periodic")
    return make_interp_spline(s, values, k=3, bc_type="not-a-knot")


def _double_reflection_step(
    p0: np.ndarray,
    t0: np.ndarray,
    n0: np.ndarray,
    p1: np.ndarray,
    t1: np.ndarray,
) -> np.ndarray:
    """Transport normal n0 from (p0, t0) to (p1, t1) via Wang et al. (2008) double reflection."""
    v1 = p1 - p0
    c1 = float(np.dot(v1, v1))
    if c1 < 1e-12:
        n_proj = n0 - float(np.dot(n0, t1)) * t1
        return _unit(n_proj, fallback=_any_orthogonal(t1))

    n_l = n0 - (2.0 / c1) * float(np.dot(v1, n0)) * v1
    t_l = t0 - (2.0 / c1) * float(np.dot(v1, t0)) * v1
    v2 = t1 - t_l
    c2 = float(np.dot(v2, v2))
    if c2 < 1e-12:
        n1 = n_l
    else:
        n1 = n_l - (2.0 / c2) * float(np.dot(v2, n_l)) * v2

    n1 = n1 - float(np.dot(n1, t1)) * t1
    return _unit(n1, fallback=_any_orthogonal(t1))


def _resample_scalar_or_vec(
    s_raw: np.ndarray,
    total_raw: float,
    values: np.ndarray,
    u_query: np.ndarray,
    *,
    closed: bool,
) -> np.ndarray:
    if closed:
        s_ext = np.append(s_raw, total_raw)
        if values.ndim == 1:
            v_ext = np.append(values, values[0])
            return np.interp(u_query, s_ext, v_ext)
        v_ext = np.vstack([values, values[:1]])
        return np.column_stack([np.interp(u_query, s_ext, v_ext[:, c]) for c in range(values.shape[1])])
    if values.ndim == 1:
        return np.interp(u_query, s_raw, values)
    return np.column_stack([np.interp(u_query, s_raw, values[:, c]) for c in range(values.shape[1])])


def build_seam_curve(
    points_mm: np.ndarray,
    pool_normals: np.ndarray,
    dihedral_rad: np.ndarray,
    *,
    closed: bool,
    num_samples: int = 120,
    seam_id: str = "seam_0",
) -> SeamCurve:
    """Fit an equal-arc-length C2 cubic B-spline with a rotation-minimizing Bishop frame.

    The local frame matrix ``[tangent, binormal, pool_normal]`` is strictly
    orthonormal and right-handed (``det == +1``) at every sample.
    """
    pts = np.asarray(points_mm, dtype=np.float64)
    nrms = np.asarray(pool_normals, dtype=np.float64)
    dihs = np.asarray(dihedral_rad, dtype=np.float64)

    if num_samples < 4:
        raise ValueError(f"num_samples must be >= 4, got {num_samples}")
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points_mm must have shape (M, 3), got {pts.shape}")
    if nrms.shape != pts.shape:
        raise ValueError(f"pool_normals shape {nrms.shape} must match points_mm shape {pts.shape}")
    if dihs.shape != (len(pts),):
        raise ValueError(f"dihedral_rad shape {dihs.shape} must match ({len(pts)},)")
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(nrms)) and np.all(np.isfinite(dihs))):
        raise ValueError("Input seam arrays must contain only finite values")

    pts, nrms, dihs = _deduplicate_polyline(pts, nrms, dihs, closed=closed)
    s_raw, total_raw = _cum_chord_length(pts, closed=closed)
    if total_raw <= 1e-6:
        raise ValueError("Seam curve total length must be > 0")

    sp = _fit_spline(s_raw, pts, total_raw, closed=closed)

    # Dense arc-length integration and 2-pass reparameterization for uniform spacing.
    dense_count = max(1024, 16 * num_samples)
    u_dense = np.linspace(0.0, total_raw, dense_count, endpoint=True)
    vel_dense = sp.derivative(1)(u_dense)
    speeds = np.linalg.norm(vel_dense, axis=1)
    arc_dense = np.zeros(dense_count, dtype=np.float64)
    arc_dense[1:] = np.cumsum(0.5 * (speeds[:-1] + speeds[1:]) * np.diff(u_dense))
    total_length = float(arc_dense[-1])

    s_target = np.linspace(0.0, total_length, num_samples, endpoint=not closed)
    u_eq = np.interp(s_target, arc_dense, u_dense)
    pts_eq = sp(u_eq)

    # Gentle smoothing suppresses sub-millimeter facet jitter before evaluating derivatives.
    mode = "wrap" if closed else "nearest"
    if num_samples >= 24:
        pts_eq = gaussian_filter1d(pts_eq, sigma=0.75, axis=0, mode=mode)

    sp_eq = _fit_spline(s_target, pts_eq, total_length, closed=closed)

    # Second arc-length refinement pass guarantees near-exact constant parameter speed.
    vel_dense2 = sp_eq.derivative(1)(np.linspace(0.0, total_length, dense_count, endpoint=True))
    u_dense2 = np.linspace(0.0, total_length, dense_count, endpoint=True)
    speeds2 = np.linalg.norm(vel_dense2, axis=1)
    arc_dense2 = np.zeros(dense_count, dtype=np.float64)
    arc_dense2[1:] = np.cumsum(0.5 * (speeds2[:-1] + speeds2[1:]) * np.diff(u_dense2))
    total_length = float(arc_dense2[-1])

    s_final = np.linspace(0.0, total_length, num_samples, endpoint=not closed)
    u_final = np.interp(s_final, arc_dense2, u_dense2)
    pos_mm = sp_eq(u_final)
    vel = sp_eq.derivative(1)(u_final)
    acc = sp_eq.derivative(2)(u_final)

    vel_norm = np.linalg.norm(vel, axis=1)
    tangents = np.zeros_like(pos_mm)
    for i in range(num_samples):
        fb = tangents[i - 1] if i > 0 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        tangents[i] = _unit(vel[i], fallback=fb)

    cross_norm = np.linalg.norm(np.cross(vel, acc), axis=1)
    curvatures = cross_norm / np.maximum(vel_norm**3, 1e-12)

    # Resample raw pool normals and dihedral angles onto the equal-arc-length grid.
    u_orig_approx = np.interp(s_final, s_final if len(s_final) == 0 else np.linspace(0.0, total_length, len(u_eq), endpoint=not closed), u_eq)
    nrms_res = _resample_scalar_or_vec(s_raw, total_raw, nrms, u_orig_approx, closed=closed)
    dihs_res = _resample_scalar_or_vec(s_raw, total_raw, dihs, u_orig_approx, closed=closed)

    nrms_smooth = gaussian_filter1d(nrms_res, sigma=1.25, axis=0, mode=mode)
    dihs_smooth = gaussian_filter1d(dihs_res, sigma=1.0, axis=0, mode=mode)
    for i in range(num_samples):
        nrms_smooth[i] = _unit(nrms_smooth[i], fallback=nrms_res[i])

    # 1) Initialize Bishop parallel-transport frame at sample 0 from outward pool_normal.
    n0_perp = nrms_smooth[0] - float(np.dot(nrms_smooth[0], tangents[0])) * tangents[0]
    if float(np.linalg.norm(n0_perp)) > 1e-6:
        n_b0 = n0_perp / float(np.linalg.norm(n0_perp))
    else:
        n_b0 = _any_orthogonal(tangents[0])

    n_bishop = np.zeros_like(pos_mm)
    n_bishop[0] = n_b0
    for i in range(num_samples - 1):
        n_bishop[i + 1] = _double_reflection_step(
            pos_mm[i], tangents[i], n_bishop[i], pos_mm[i + 1], tangents[i + 1]
        )

    b_bishop = np.cross(n_bishop, tangents)

    # 2) Distribute any closed-loop holonomy smoothly across the periodic loop.
    s_norm = s_final / total_length
    if closed:
        n_wrap = _double_reflection_step(
            pos_mm[-1], tangents[-1], n_bishop[-1], pos_mm[0], tangents[0]
        )
        holonomy = math.atan2(
            float(np.dot(n_wrap, b_bishop[0])),
            float(np.dot(n_wrap, n_bishop[0])),
        )
        corr = -holonomy * s_norm
        cos_c = np.cos(corr)[:, None]
        sin_c = np.sin(corr)[:, None]
        n_bishop = cos_c * n_bishop + sin_c * b_bishop
        b_bishop = np.cross(n_bishop, tangents)

    # 3) Gently reconcile Bishop normal with the smoothed outward molten-pool normal.
    cos_a = np.ones(num_samples, dtype=np.float64)
    sin_a = np.zeros(num_samples, dtype=np.float64)
    valid_roll = np.zeros(num_samples, dtype=bool)
    for i in range(num_samples):
        n_perp = nrms_smooth[i] - float(np.dot(nrms_smooth[i], tangents[i])) * tangents[i]
        p_norm = float(np.linalg.norm(n_perp))
        if p_norm > 1e-4:
            n_perp /= p_norm
            cos_a[i] = float(np.dot(n_perp, n_bishop[i]))
            sin_a[i] = float(np.dot(n_perp, b_bishop[i]))
            valid_roll[i] = True

    if np.any(valid_roll) and not np.all(valid_roll):
        good = np.flatnonzero(valid_roll)
        idx_all = np.arange(num_samples)
        if closed:
            good_ext = np.concatenate([good - num_samples, good, good + num_samples])
            cos_a = np.interp(idx_all, good_ext, np.tile(cos_a[good], 3))
            sin_a = np.interp(idx_all, good_ext, np.tile(sin_a[good], 3))
        else:
            cos_a = np.interp(idx_all, good, cos_a[good])
            sin_a = np.interp(idx_all, good, sin_a[good])

    if np.any(valid_roll):
        cos_s = gaussian_filter1d(cos_a, sigma=1.5, mode=mode)
        sin_s = gaussian_filter1d(sin_a, sigma=1.5, mode=mode)
        angle_s = np.arctan2(sin_s, cos_s)
    else:
        angle_s = np.zeros(num_samples, dtype=np.float64)

    pool_out = np.zeros_like(pos_mm)
    binormals_out = np.zeros_like(pos_mm)
    for i in range(num_samples):
        ca = math.cos(float(angle_s[i]))
        sa = math.sin(float(angle_s[i]))
        n_cand = ca * n_bishop[i] + sa * b_bishop[i]
        n_cand = n_cand - float(np.dot(n_cand, tangents[i])) * tangents[i]
        pool_out[i] = _unit(n_cand, fallback=n_bishop[i])
        binormals_out[i] = _unit(np.cross(pool_out[i], tangents[i]), fallback=b_bishop[i])

    samples = [
        SeamSample(
            s_mm=float(s_final[i]),
            s_norm=float(s_norm[i]),
            pos_mm=pos_mm[i].copy(),
            tangent=tangents[i].copy(),
            binormal=binormals_out[i].copy(),
            pool_normal=pool_out[i].copy(),
            dihedral_rad=float(dihs_smooth[i]),
            curvature_inv_mm=float(curvatures[i]),
        )
        for i in range(num_samples)
    ]

    return SeamCurve(
        seam_id=seam_id,
        closed=closed,
        total_length_mm=total_length,
        samples=samples,
        points_mm=pos_mm,
        tangents=tangents,
        binormals=binormals_out,
        pool_normals=pool_out,
        dihedrals_rad=dihs_smooth,
        curvatures_inv_mm=curvatures,
    )
