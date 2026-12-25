"""12-DOF joint-space Bi-RRT-Connect planner for transitions and unwind segments."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from dualweld_opt.collision.scene import DualArmCollisionChecker
from dualweld_opt.kinematics.closed_chain import DualArmClosedChain

_LIMIT_INPUT_TOL_RAD = 1e-4
_LIMIT_NUM_TOL_RAD = 1e-9
_DEFAULT_MAX_JOINT_STEP_DEG = 1.5
_EXTEND_STEP_DEG = 25.0
_MAX_CONNECT_STEPS = 32
_SHORTCUT_ATTEMPTS = 120


def _joint_bounds_rad(closed_chain: DualArmClosedChain) -> tuple[np.ndarray, np.ndarray]:
    lo = np.deg2rad(
        np.concatenate(
            [
                np.asarray(closed_chain.cfg.rob1.joint_lower_deg, dtype=np.float64),
                np.asarray(closed_chain.cfg.rob2.joint_lower_deg, dtype=np.float64),
            ]
        )
    )
    hi = np.deg2rad(
        np.concatenate(
            [
                np.asarray(closed_chain.cfg.rob1.joint_upper_deg, dtype=np.float64),
                np.asarray(closed_chain.cfg.rob2.joint_upper_deg, dtype=np.float64),
            ]
        )
    )
    return lo, hi


def _validate_endpoint(
    q: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    name: str,
) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).copy()
    if arr.shape != (12,):
        raise ValueError(f"{name} must have shape (12,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < lo - _LIMIT_INPUT_TOL_RAD) or np.any(arr > hi + _LIMIT_INPUT_TOL_RAD):
        viol = np.where((arr < lo - _LIMIT_INPUT_TOL_RAD) | (arr > hi + _LIMIT_INPUT_TOL_RAD))[0]
        raise ValueError(
            f"{name} violates joint limits at axes {viol.tolist()}: "
            f"val_deg={np.rad2deg(arr[viol]).round(3).tolist()}, "
            f"lo_deg={np.rad2deg(lo[viol]).round(3).tolist()}, "
            f"hi_deg={np.rad2deg(hi[viol]).round(3).tolist()}"
        )
    return np.clip(arr, lo, hi)


def _edge_is_clear(
    q_a: np.ndarray,
    q_b: np.ndarray,
    checker: DualArmCollisionChecker,
    *,
    max_joint_step_deg: float = _DEFAULT_MAX_JOINT_STEP_DEG,
) -> bool:
    """Verify collision-free linear edge with fast endpoint/midpoint rejection."""
    rep_end = checker.check_state(q_b[:6], q_b[6:])
    if rep_end.is_collision:
        return False
    max_dq_deg = float(np.max(np.abs(np.rad2deg(q_b - q_a))))
    if max_dq_deg <= max_joint_step_deg:
        rep_start = checker.check_state(q_a[:6], q_a[6:])
        return not rep_start.is_collision
    if max_dq_deg > 2.0 * max_joint_step_deg:
        q_mid = 0.5 * (q_a + q_b)
        if checker.check_state(q_mid[:6], q_mid[6:]).is_collision:
            return False
    rep = checker.verify_trajectory_clearance(
        np.vstack([q_a, q_b]),
        max_joint_step_deg=max_joint_step_deg,
    )
    return not rep.is_collision


def _resample_polyline(path: np.ndarray, max_joint_step_deg: float = _DEFAULT_MAX_JOINT_STEP_DEG) -> np.ndarray:
    """Resample a piecewise-linear path so every step obeys ``max_joint_step_deg``."""
    if path.shape[0] < 2:
        return path.copy()
    chunks: list[np.ndarray] = [path[0:1].copy()]
    for i in range(path.shape[0] - 1):
        qa = path[i]
        qb = path[i + 1]
        max_dq_deg = float(np.max(np.abs(np.rad2deg(qb - qa))))
        n_sub = max(1, math.ceil(max_dq_deg / max_joint_step_deg))
        alphas = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)[1:]
        seg = qa[None, :] + alphas[:, None] * (qb - qa)[None, :]
        chunks.append(seg)
    out = np.vstack(chunks)
    out[0] = path[0]
    out[-1] = path[-1]
    return out


class _RRTTree:
    """Compact dynamic chunked 12-D RRT tree with normalized nearest-neighbor search."""

    def __init__(self, root: np.ndarray, inv_span: np.ndarray, init_cap: int = 256) -> None:
        self._inv_span = inv_span
        self._nodes = np.empty((init_cap, 12), dtype=np.float64)
        self._parents = np.empty(init_cap, dtype=np.int64)
        self._nodes[0] = root
        self._parents[0] = -1
        self.size = 1

    def add(self, q: np.ndarray, parent_idx: int) -> int:
        idx = self.size
        if idx >= self._nodes.shape[0]:
            new_cap = self._nodes.shape[0] * 2
            nodes_new = np.empty((new_cap, 12), dtype=np.float64)
            parents_new = np.empty(new_cap, dtype=np.int64)
            nodes_new[:idx] = self._nodes
            parents_new[:idx] = self._parents
            self._nodes = nodes_new
            self._parents = parents_new
        self._nodes[idx] = q
        self._parents[idx] = parent_idx
        self.size = idx + 1
        return idx

    def nearest(self, q_target: np.ndarray) -> int:
        diff = (self._nodes[: self.size] - q_target[None, :]) * self._inv_span[None, :]
        dists_sq = np.einsum("ij,ij->i", diff, diff)
        return int(np.argmin(dists_sq))

    def node(self, idx: int) -> np.ndarray:
        return self._nodes[idx]

    def trace_to_root(self, idx: int) -> list[np.ndarray]:
        chain: list[np.ndarray] = []
        cur = idx
        while cur >= 0:
            chain.append(self._nodes[cur].copy())
            cur = int(self._parents[cur])
        chain.reverse()
        return chain


def _sample_config(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministic multi-strategy 12-D C-space sampler for corridors and unwinds."""
    u = float(rng.random())
    span = hi - lo
    q_mid = 0.5 * (q_start + q_goal)
    if u < 0.35:
        return rng.uniform(lo, hi)
    if u < 0.70:
        sigma = 0.45 * np.abs(q_goal - q_start) + 0.08 * span
        return np.clip(q_mid + rng.normal(0.0, sigma), lo, hi)
    if u < 0.90:
        # Interpolate ROB_1 toward goal/start while exploring free ROB_2 retreat configurations.
        alpha = float(rng.random())
        q_rand = np.empty(12, dtype=np.float64)
        q_rand[:6] = np.clip(
            q_start[:6] + alpha * (q_goal[:6] - q_start[:6]) + rng.normal(0.0, 0.06 * span[:6]),
            lo[:6],
            hi[:6],
        )
        q_rand[6:] = rng.uniform(lo[6:], hi[6:])
        return q_rand
    # Hold ROB_1 near either endpoint and sample ROB_2 near central joint range (retracted postures).
    q_rand = np.empty(12, dtype=np.float64)
    anchor1 = q_start[:6] if float(rng.random()) < 0.5 else q_goal[:6]
    q_rand[:6] = np.clip(anchor1 + rng.normal(0.0, 0.05 * span[:6]), lo[:6], hi[:6])
    mid2 = 0.5 * (lo[6:] + hi[6:])
    q_rand[6:] = np.clip(mid2 + rng.normal(0.0, 0.22 * span[6:]), lo[6:], hi[6:])
    return q_rand


def _extend(
    tree: _RRTTree,
    q_target: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    checker: DualArmCollisionChecker,
    step_rad: float,
) -> tuple[str, int]:
    near_idx = tree.nearest(q_target)
    q_near = tree.node(near_idx)
    delta = q_target - q_near
    max_delta = float(np.max(np.abs(delta)))
    if max_delta < 1e-9:
        return "reached", near_idx
    if max_delta <= step_rad:
        q_new = np.clip(q_target, lo, hi)
        status = "reached"
    else:
        q_new = np.clip(q_near + (step_rad / max_delta) * delta, lo, hi)
        status = "advanced"
    if not _edge_is_clear(q_near, q_new, checker):
        return "trapped", near_idx
    new_idx = tree.add(q_new, near_idx)
    return status, new_idx


def _connect(
    tree: _RRTTree,
    q_target: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    checker: DualArmCollisionChecker,
    step_rad: float,
) -> tuple[str, int]:
    status = "trapped"
    last_idx = 0
    for _ in range(_MAX_CONNECT_STEPS):
        status, last_idx = _extend(tree, q_target, lo, hi, checker, step_rad)
        if status != "advanced":
            return status, last_idx
    return status, last_idx


def _shortcut_prune(
    path: np.ndarray,
    checker: DualArmCollisionChecker,
    rng: np.random.Generator,
    *,
    max_attempts: int = _SHORTCUT_ATTEMPTS,
) -> np.ndarray:
    """Greedy deterministic endpoint sweep plus randomized shortcut pruning."""
    pts = [row.copy() for row in path]
    if len(pts) <= 2:
        return np.vstack(pts)

    # First pass: greedy farthest-reachable jump from start to eliminate obvious detours.
    pruned: list[np.ndarray] = [pts[0]]
    cur = 0
    while cur < len(pts) - 1:
        nxt = len(pts) - 1
        while nxt > cur + 1:
            if _edge_is_clear(pts[cur], pts[nxt], checker):
                break
            nxt -= 1
        pruned.append(pts[nxt])
        cur = nxt
    pts = pruned

    # Second pass: randomized shortcutting inside the pruned polyline.
    for _ in range(max_attempts):
        n = len(pts)
        if n <= 2:
            break
        i = int(rng.integers(0, n - 2))
        j = int(rng.integers(i + 2, n))
        if _edge_is_clear(pts[i], pts[j], checker):
            pts = pts[: i + 1] + pts[j:]

    return np.vstack(pts)


def _dedup_path(path: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    kept = [path[0].copy()]
    for i in range(1, path.shape[0]):
        if float(np.max(np.abs(path[i] - kept[-1]))) > tol:
            kept.append(path[i].copy())
    if len(kept) == 1:
        kept.append(path[-1].copy())
    else:
        kept[-1] = path[-1].copy()
    return np.vstack(kept)


def _smooth_and_verify(
    path: np.ndarray,
    q_start: np.ndarray,
    q_goal: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    checker: DualArmCollisionChecker,
    *,
    max_joint_step_deg: float = _DEFAULT_MAX_JOINT_STEP_DEG,
) -> np.ndarray:
    """Apply collision-verified C2 clamped cubic spline smoothing with safe monotonic fallback."""
    pts = _dedup_path(path)
    pts[0] = q_start
    pts[-1] = q_goal
    if pts.shape[0] == 2:
        return _resample_polyline(pts, max_joint_step_deg=max_joint_step_deg)

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(seg_lens)])
    u /= float(u[-1])

    # Build a dense evaluation parameter grid matching max_joint_step_deg with headroom for curvature.
    u_chunks: list[np.ndarray] = [np.array([0.0], dtype=np.float64)]
    for i in range(pts.shape[0] - 1):
        max_dq_deg = float(np.max(np.abs(np.rad2deg(pts[i + 1] - pts[i]))))
        n_sub = max(2, math.ceil(1.35 * max_dq_deg / max_joint_step_deg))
        u_chunks.append(np.linspace(float(u[i]), float(u[i + 1]), n_sub + 1, dtype=np.float64)[1:])
    u_dense = np.concatenate(u_chunks)

    q_lin = np.column_stack([np.interp(u_dense, u, pts[:, j]) for j in range(12)])

    # 1) Try C2 clamped cubic spline (zero endpoint velocity), then blended versions if needed.
    cs = CubicSpline(u, pts, axis=0, bc_type="clamped")
    q_cs = cs(u_dense)
    for alpha in (1.0, 0.65, 0.35):
        cand = alpha * q_cs + (1.0 - alpha) * q_lin
        if np.any(cand < lo[None, :] - _LIMIT_NUM_TOL_RAD) or np.any(
            cand > hi[None, :] + _LIMIT_NUM_TOL_RAD
        ):
            continue
        cand = np.clip(cand, lo, hi)
        cand[0] = q_start
        cand[-1] = q_goal
        rep = checker.verify_trajectory_clearance(cand, max_joint_step_deg=max_joint_step_deg)
        if not rep.is_collision:
            return cand

    # 2) Try shape-preserving C1 PCHIP (zero overshoot outside waypoint bounds).
    pchip = PchipInterpolator(u, pts, axis=0)
    cand_pchip = pchip(u_dense)
    if np.all(cand_pchip >= lo[None, :] - _LIMIT_NUM_TOL_RAD) and np.all(
        cand_pchip <= hi[None, :] + _LIMIT_NUM_TOL_RAD
    ):
        cand_pchip = np.clip(cand_pchip, lo, hi)
        cand_pchip[0] = q_start
        cand_pchip[-1] = q_goal
        rep = checker.verify_trajectory_clearance(cand_pchip, max_joint_step_deg=max_joint_step_deg)
        if not rep.is_collision:
            return cand_pchip

    # 3) Guaranteed collision-free piecewise-linear shortcut path fallback.
    fallback = _resample_polyline(pts, max_joint_step_deg=max_joint_step_deg)
    fallback[0] = q_start
    fallback[-1] = q_goal
    return fallback


def plan_12dof_transition(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    closed_chain: DualArmClosedChain,
    checker: DualArmCollisionChecker,
    *,
    seed: int = 42,
    max_iters: int = 1500,
) -> np.ndarray:
    """Plan a collision-free 12-DOF joint-space transition using Bi-RRT-Connect.

    Checks the straight-line path first for zero-overhead open-space moves; otherwise
    runs deterministic fixed-seed 12-D Bi-RRT-Connect respecting all 12 joint limits
    (including ``ROB_2`` J6 umbilical bounds), followed by greedy randomized shortcut
    pruning and collision-verified spline smoothing.
    """
    if max_iters < 1:
        raise ValueError(f"max_iters must be >= 1, got {max_iters}")
    lo, hi = _joint_bounds_rad(closed_chain)
    qs = _validate_endpoint(q_start, lo, hi, "q_start")
    qg = _validate_endpoint(q_goal, lo, hi, "q_goal")

    rep_s = checker.check_state(qs[:6], qs[6:])
    if rep_s.is_collision:
        raise ValueError(
            f"q_start is in collision: {rep_s.pair_name} ({rep_s.min_clearance_mm:.2f} mm)"
        )
    rep_g = checker.check_state(qg[:6], qg[6:])
    if rep_g.is_collision:
        raise ValueError(
            f"q_goal is in collision: {rep_g.pair_name} ({rep_g.min_clearance_mm:.2f} mm)"
        )

    if float(np.max(np.abs(qg - qs))) < 1e-6:
        return np.vstack([qs, qg])

    # Fast path: accept direct linear interpolation immediately when collision-free.
    direct_rep = checker.verify_trajectory_clearance(
        np.vstack([qs, qg]),
        max_joint_step_deg=_DEFAULT_MAX_JOINT_STEP_DEG,
    )
    if not direct_rep.is_collision:
        out = _resample_polyline(np.vstack([qs, qg]), max_joint_step_deg=_DEFAULT_MAX_JOINT_STEP_DEG)
        out[0] = qs
        out[-1] = qg
        return out

    rng = np.random.default_rng(int(seed))
    inv_span = 1.0 / np.maximum(hi - lo, 1e-6)
    step_rad = math.radians(_EXTEND_STEP_DEG)

    tree_a = _RRTTree(qs, inv_span)
    tree_b = _RRTTree(qg, inv_span)
    swapped = False
    raw_path: np.ndarray | None = None

    for _ in range(int(max_iters)):
        q_rand = _sample_config(qs, qg, lo, hi, rng)
        ext_status, idx_a = _extend(tree_a, q_rand, lo, hi, checker, step_rad)
        if ext_status != "trapped":
            q_new = tree_a.node(idx_a)
            conn_status, idx_b = _connect(tree_b, q_new, lo, hi, checker, step_rad)
            if conn_status == "reached":
                path_a = tree_a.trace_to_root(idx_a)
                path_b = tree_b.trace_to_root(idx_b)
                if not swapped:
                    raw_path = np.vstack(path_a + path_b[-2::-1])
                else:
                    raw_path = np.vstack(path_b + path_a[-2::-1])
                break
        tree_a, tree_b = tree_b, tree_a
        swapped = not swapped

    if raw_path is None:
        raise RuntimeError(
            f"Bi-RRT-Connect failed to find a collision-free 12-DOF transition within "
            f"{max_iters} iterations (tree_sizes=({tree_a.size}, {tree_b.size}), "
            f"direct_pair={direct_rep.pair_name}, direct_clearance={direct_rep.min_clearance_mm:.2f} mm)"
        )

    pruned = _shortcut_prune(raw_path, checker, rng)
    smoothed = _smooth_and_verify(
        pruned,
        qs,
        qg,
        lo,
        hi,
        checker,
        max_joint_step_deg=_DEFAULT_MAX_JOINT_STEP_DEG,
    )

    final_rep = checker.verify_trajectory_clearance(
        smoothed,
        max_joint_step_deg=_DEFAULT_MAX_JOINT_STEP_DEG,
    )
    if final_rep.is_collision:
        raise RuntimeError(
            f"Final transition verification failed: {final_rep.pair_name} "
            f"({final_rep.min_clearance_mm:.2f} mm)"
        )
    return smoothed
