"""ABB OmniCore RW 8.3.1 MultiMove Coordinated active-timing RAPID compiler."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from dualweld_opt.kinematics.closed_chain import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import inv_tf, make_tf, rot_z
from dualweld_opt.models import BasePose, CellConfig, DualTrajectory, ToolSpec, ToppResult

VALID_TIMING_MODES = frozenset({"time_t", "speeddata"})
VALID_WOBJ_MODES = frozenset({"coordinated_moving", "world_sync"})

_TWO_PI = 2.0 * math.pi
_CLOSURE_TOL_RAD = 1e-2
_SLOPE_MATCH_RATIO = 0.5

_DUP_POS_TOL_MM = 0.2
_DUP_JOINT_TOL_DEG = 0.05
_MIN_SEG_DT_S = 0.02
_MIN_CUSTOM_ZONE_MM = 0.05
_MAX_CUSTOM_ZONE_MM = 0.5
_ZONE_SEG_FRAC = 0.35

_WELD_SPACING_MIN_MM = 4.0
_WELD_SPACING_MAX_MM = 8.0
_WELD_CHORD_ERR_MAX_MM = 0.05
_WELD_SUBDIV_MAX_DEPTH = 6
_WELD_DOWNSAMPLE_CHORD_MM = 0.025
_WELD_DOWNSAMPLE_JOINT_DEG = 0.5

_DECIMATION_WELD_CHORD_MM = 0.05
_DECIMATION_WELD_JOINT_DEG = 1.0
_DECIMATION_NONWELD_CHORD_MM = 5.0
_DECIMATION_NONWELD_JOINT_DEG = 4.0

_MAX_RAPID_LINE_LEN = 160
_MAX_RAPID_IDENT_LEN = 32
_MAX_TP_TAG_LEN = 36
_INITIAL_SYNC_ID = 10

DEFAULT_CELL_BOUNDS_WORLD_MM = (
    (-1600.0, 1600.0),
    (-1800.0, 1800.0),
    (0.0, 2200.0),
)

_ID_RE = re.compile(r"\\ID:=\s*(-?\d+)")
_T_RE = re.compile(r"\\T:=\s*(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")
_SYNC_ON_RE = re.compile(r"\bSyncMoveOn\b")
_SYNC_OFF_RE = re.compile(r"\bSyncMoveOff\b")
_SYNC_DECL_RE = re.compile(r"^\s*VAR\s+syncident\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.IGNORECASE)
_SYNC_CALL_RE = re.compile(
    r"^\s*(WaitSyncTask|SyncMoveOn|SyncMoveOff)\s+([A-Za-z_][A-Za-z0-9_]*)\s*[,;]",
    re.IGNORECASE,
)
_PROC_NAME_RE = re.compile(r"^\s*PROC\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", re.IGNORECASE)
_ERROR_LINE_RE = re.compile(r"^\s*ERROR\s*$", re.IGNORECASE)
_ENDPROC_LINE_RE = re.compile(r"^\s*ENDPROC\s*$", re.IGNORECASE)
_STORE_PATH_RE = re.compile(r"\bStorePath\b", re.IGNORECASE)
_RESTO_PATH_RE = re.compile(r"\bRestoPath\b", re.IGNORECASE)
_MOVE_CMD_RE = re.compile(r"\bMove(?:L|J|C|AbsJ)\b", re.IGNORECASE)
_TRYNEXT_RE = re.compile(r"\bTRYNEXT\b", re.IGNORECASE)
_BLOCK_OPEN_RE = {
    "MODULE": re.compile(r"^\s*MODULE\b", re.IGNORECASE),
    "RECORD": re.compile(r"^\s*RECORD\b", re.IGNORECASE),
    "PROC": re.compile(r"^\s*PROC\b", re.IGNORECASE),
    "IF": re.compile(r"^\s*IF\b.*\bTHEN\s*$", re.IGNORECASE),
    "FOR": re.compile(r"^\s*FOR\b.*\bDO\s*$", re.IGNORECASE),
}
_BLOCK_CLOSE_RE = {
    "MODULE": re.compile(r"^\s*ENDMODULE\b", re.IGNORECASE),
    "RECORD": re.compile(r"^\s*ENDRECORD\b", re.IGNORECASE),
    "PROC": re.compile(r"^\s*ENDPROC\b", re.IGNORECASE),
    "IF": re.compile(r"^\s*ENDIF\s*$", re.IGNORECASE),
    "FOR": re.compile(r"^\s*ENDFOR\s*$", re.IGNORECASE),
}
_NO_SEMI_RE = re.compile(
    r"^\s*(?:MODULE\b|ENDMODULE\b|RECORD\b|ENDRECORD\b|PROC\b|ENDPROC\b|ERROR\s*$|ELSE\s*$|ENDIF\s*$|ENDFOR\s*$|.*\bTHEN\s*$|.*\bDO\s*$)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RapidBundle:
    """Compiled dual-task ABB OmniCore MultiMove RAPID modules and manifest metadata."""

    rob1_module: str
    rob2_module: str
    sync_count: int
    segment_manifest: list[dict[str, Any]]


@dataclass(slots=True)
class _CompiledSegment:
    case_id: str
    seg_idx: int
    segment_type: str
    seam_id: str
    q_kept: np.ndarray
    t_b1_tcp1_kept: list[np.ndarray]
    t_target2_kept: list[np.ndarray]
    conf1_kept: list[tuple[int, int, int, int]]
    conf2_kept: list[tuple[int, int, int, int]]
    dts: list[float]
    sync_ids: list[int]
    speed_r1_mm_s: float
    speed_r2_mm_s: float
    zone_radius_mm: float
    min_seg_mm: float
    max_seg_mm: float
    num_input_waypoints: int
    duplicates_filtered: int
    lookahead_merged: int
    subdivisions_added: int
    max_decimation_chord_mm: float
    max_decimation_joint_deg: float
    planned_time_s: float
    emitted_time_s: float


def base_transform(base: BasePose) -> np.ndarray:
    """Return 4x4 ``T_world_base`` transform in millimeters."""
    return make_tf(rot_z(math.radians(base.rz_deg)), np.asarray(base.pos_mm, dtype=np.float64))


def rot_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper rotation matrix to canonical unit quaternion ``[w, x, y, z]`` (``w >= 0``)."""
    m = np.asarray(rot, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + float(m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + float(m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + float(m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def sanitize_rapid_id(raw_id: str, prefix: str = "", max_len: int = _MAX_RAPID_IDENT_LEN) -> str:
    """Convert an arbitrary identifier string into a valid ABB RAPID symbol name (<= ``max_len``)."""
    clean = re.sub(r"[^A-Za-z0-9_]", "_", raw_id).strip("_")
    if not clean:
        clean = "item"
    candidate = f"{prefix}{clean}"
    if candidate[0].isdigit():
        candidate = f"x_{candidate}"
    if len(candidate) <= max_len:
        return candidate
    digest = hashlib.sha1(raw_id.encode("utf-8")).hexdigest()[:6]
    keep = max(1, max_len - len(prefix) - len(digest) - 1)
    head = clean[:keep].rstrip("_") or "x"
    return f"{prefix}{head}_{digest}"[:max_len]


def sanitize_tp_tag(text: str, max_len: int = _MAX_TP_TAG_LEN) -> str:
    """Sanitize text for pipe-delimited ABB ``TPWrite`` telemetry tags."""
    ascii_only = text.encode("ascii", errors="ignore").decode("ascii")
    cleaned = re.sub(r'[|"\r\n\t]+', "_", ascii_only).strip()
    if not cleaned:
        cleaned = "case"
    return cleaned[:max_len]


def _fmt_num(val: float, decimals: int = 3) -> str:
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        val = 0.0
    return f"{val:.{decimals}f}"


def _fmt_compact(val: float, decimals: int = 3) -> str:
    txt = _fmt_num(val, decimals)
    if "." in txt:
        txt = txt.rstrip("0").rstrip(".")
    return txt or "0"


def _fmt_tool_decl(tool: ToolSpec) -> str:
    q = np.asarray(tool.tcp_quat_wxyz, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    if q[0] < 0.0:
        q = -q
    ix = max(0.0020, tool.mass_kg * 0.0020)
    iy = max(0.0020, tool.mass_kg * 0.0020)
    iz = max(0.0010, tool.mass_kg * 0.0010)
    px, py, pz = tool.tcp_pos_mm
    cx, cy, cz = tool.cog_mm
    return (
        f"PERS tooldata {tool.name} := [TRUE,"
        f"[[{_fmt_compact(px)},{_fmt_compact(py)},{_fmt_compact(pz)}],"
        f"[{_fmt_compact(float(q[0]), 6)},{_fmt_compact(float(q[1]), 6)},"
        f"{_fmt_compact(float(q[2]), 6)},{_fmt_compact(float(q[3]), 6)}]],"
        f"[{_fmt_compact(tool.mass_kg)},[{_fmt_compact(cx)},{_fmt_compact(cy)},{_fmt_compact(cz)}],"
        f"[1,0,0,0],{_fmt_compact(ix, 4)},{_fmt_compact(iy, 4)},{_fmt_compact(iz, 4)}]];"
    )


def _fmt_jointtarget(name: str, q_rad: np.ndarray) -> str:
    deg = np.rad2deg(q_rad)
    vals = ",".join(_fmt_num(float(v), 3) for v in deg)
    return f"CONST jointtarget {name} := [[{vals}],[9E9,9E9,9E9,9E9,9E9,9E9]];"


def _fmt_robtarget(
    name: str,
    tf: np.ndarray,
    conf: tuple[int, int, int, int],
    prev_quat: np.ndarray | None = None,
) -> tuple[str, np.ndarray]:
    pos = tf[:3, 3]
    quat = rot_to_quat_wxyz(tf[:3, :3])
    if prev_quat is not None and float(np.dot(quat, prev_quat)) < 0.0:
        quat = -quat
    p_str = f"[{_fmt_num(float(pos[0]))},{_fmt_num(float(pos[1]))},{_fmt_num(float(pos[2]))}]"
    q_str = ",".join(_fmt_num(float(c), 6) for c in quat)
    c_str = f"[{conf[0]},{conf[1]},{conf[2]},{conf[3]}]"
    return f"CONST robtarget {name} := [{p_str},[{q_str}],{c_str},[9E9,9E9,9E9,9E9,9E9,9E9]];", quat


def _fmt_zonedata(name: str, radius_mm: float, min_seg_mm: float) -> str:
    if min_seg_mm < 0.0:
        raise ValueError(f"min_seg_mm must be non-negative, got {min_seg_mm}")
    r_ori_raw = min(radius_mm * 1.5, 0.45 * min_seg_mm)
    r_ori = max(radius_mm, math.floor(r_ori_raw * 1000.0) / 1000.0)
    ang_ori = min(max(radius_mm * 0.15, 0.02), 1.0)
    return (
        f"CONST zonedata {name} := [FALSE,{_fmt_num(radius_mm)},"
        f"{_fmt_num(r_ori)},{_fmt_num(r_ori)},{_fmt_num(ang_ori)},"
        f"{_fmt_num(r_ori)},{_fmt_num(ang_ori)}];"
    )


def _fmt_speeddata(name: str, v_tcp_mm_s: float, v_ori_deg_s: float = 180.0) -> str:
    v_clamped = min(max(v_tcp_mm_s, 1.0), 5000.0)
    return f"CONST speeddata {name} := [{_fmt_num(v_clamped, 1)},{_fmt_num(v_ori_deg_s, 1)},5000,1000];"


def compute_wz_bounds_in_base(base: BasePose) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute the axis-aligned cell safety box expressed in a frame (robot base or task frame, mm)."""
    bx, by, bz = DEFAULT_CELL_BOUNDS_WORLD_MM
    corners_world = np.array(
        [[x, y, z] for x in bx for y in by for z in bz],
        dtype=np.float64,
    )
    t_b_w = inv_tf(base_transform(base))
    corners_base = corners_world @ t_b_w[:3, :3].T + t_b_w[:3, 3]
    lo = corners_base.min(axis=0)
    hi = corners_base.max(axis=0)
    return (float(lo[0]), float(lo[1]), float(lo[2])), (float(hi[0]), float(hi[1]), float(hi[2]))


def _should_use_periodic_joint_spline(s_in: np.ndarray, q_in: np.ndarray, closed: bool) -> bool:
    if not closed or s_in.shape[0] < 5:
        return False
    delta = q_in[-1] - q_in[0]
    winding = np.round(delta / _TWO_PI)
    residual = delta - winding * _TWO_PI
    if float(np.max(np.abs(residual))) > _CLOSURE_TOL_RAD:
        return False
    span = float(s_in[-1] - s_in[0])
    q_det = q_in - ((s_in - s_in[0]) / span)[:, None] * delta[None, :]
    d_start = (q_det[1] - q_det[0]) / max(float(s_in[1] - s_in[0]), 1e-12)
    d_end = (q_det[-1] - q_det[-2]) / max(float(s_in[-1] - s_in[-2]), 1e-12)
    denom = max(float(np.linalg.norm(d_start)), float(np.linalg.norm(d_end)), 1e-6)
    return float(np.linalg.norm(d_end - d_start)) <= _SLOPE_MATCH_RATIO * denom


def _build_joint_evaluator(s_in: np.ndarray, q_in: np.ndarray, *, closed: bool):
    n = s_in.shape[0]
    if n == 2:
        s0, s1 = float(s_in[0]), float(s_in[1])
        span = s1 - s0
        q0, dq = q_in[0], q_in[1] - q_in[0]

        def _eval_lin(s_vals: np.ndarray) -> np.ndarray:
            u = ((np.asarray(s_vals, dtype=np.float64) - s0) / span)[:, None]
            return q0[None, :] + u * dq[None, :]

        return _eval_lin

    if n == 3:
        cs = CubicSpline(s_in, q_in, axis=0, bc_type="natural")
        return lambda s_vals: cs(np.asarray(s_vals, dtype=np.float64))

    if _should_use_periodic_joint_spline(s_in, q_in, closed):
        s0 = float(s_in[0])
        span = float(s_in[-1] - s0)
        delta = q_in[-1] - q_in[0]
        q_det = q_in - ((s_in - s0) / span)[:, None] * delta[None, :]
        q_det[-1] = q_det[0]
        cs = CubicSpline(s_in, q_det, axis=0, bc_type="periodic")

        def _eval_per(s_vals: np.ndarray) -> np.ndarray:
            sv = np.asarray(s_vals, dtype=np.float64)
            return cs(sv) + ((sv - s0) / span)[:, None] * delta[None, :]

        return _eval_per

    cs = CubicSpline(s_in, q_in, axis=0, bc_type="not-a-knot")
    return lambda s_vals: cs(np.asarray(s_vals, dtype=np.float64))


def _infer_branch_id(q_rad: np.ndarray, fallback_cfx: int | None) -> int:
    if fallback_cfx is not None:
        return int(fallback_cfx) & 0x7
    return 1 if float(q_rad[4]) < 0.0 else 0


def _point_to_segment_dist(pt: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> float:
    ab = seg_b - seg_a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return float(np.linalg.norm(pt - seg_a))
    t = float(np.clip(np.dot(pt - seg_a, ab) / denom, 0.0, 1.0))
    proj = seg_a + t * ab
    return float(np.linalg.norm(pt - proj))


def _validate_case_inputs(
    segments: list[DualTrajectory],
    topp_results: list[ToppResult],
    *,
    case_id: str,
    timing_mode: str,
    wobj_mode: str,
) -> None:
    if timing_mode not in VALID_TIMING_MODES:
        raise ValueError(f"Invalid timing_mode {timing_mode!r}; expected one of {sorted(VALID_TIMING_MODES)}")
    if wobj_mode not in VALID_WOBJ_MODES:
        raise ValueError(f"Invalid wobj_mode {wobj_mode!r}; expected one of {sorted(VALID_WOBJ_MODES)}")
    if not case_id or not case_id.strip():
        raise ValueError("case_id must be a non-empty string")
    if not segments or not topp_results:
        raise ValueError("segments and topp_results must not be empty")
    if len(segments) != len(topp_results):
        raise ValueError(
            f"segments/topp_results length mismatch for case {case_id!r}: "
            f"{len(segments)} != {len(topp_results)}"
        )

    for idx, (seg, topp) in enumerate(zip(segments, topp_results, strict=True)):
        if seg.segment_type != topp.segment_type:
            raise ValueError(
                f"segment_type mismatch at case {case_id!r}[{idx}]: "
                f"{seg.segment_type!r} != {topp.segment_type!r}"
            )
        if seg.seam_id != topp.seam_id:
            raise ValueError(
                f"seam_id mismatch at case {case_id!r}[{idx}]: {seg.seam_id!r} != {topp.seam_id!r}"
            )
        s_seg = np.asarray(seg.s_grid, dtype=np.float64)
        q_seg = np.asarray(seg.q_traj_rad, dtype=np.float64)
        s_topp = np.asarray(topp.s_grid, dtype=np.float64)
        t_topp = np.asarray(topp.t_grid, dtype=np.float64)
        if s_seg.ndim != 1 or s_seg.shape[0] < 2 or not np.all(np.isfinite(s_seg)) or np.any(np.diff(s_seg) <= 0.0):
            raise ValueError(f"Invalid seg.s_grid at case {case_id!r}[{idx}]")
        if q_seg.shape != (s_seg.shape[0], 12) or not np.all(np.isfinite(q_seg)):
            raise ValueError(f"Invalid seg.q_traj_rad shape {q_seg.shape} at case {case_id!r}[{idx}]")
        if s_topp.ndim != 1 or s_topp.shape[0] < 2 or not np.all(np.isfinite(s_topp)) or np.any(np.diff(s_topp) <= 0.0):
            raise ValueError(f"Invalid topp.s_grid at case {case_id!r}[{idx}]")
        if t_topp.shape != s_topp.shape or not np.all(np.isfinite(t_topp)) or np.any(np.diff(t_topp) < -1e-12):
            raise ValueError(f"Invalid topp.t_grid at case {case_id!r}[{idx}]")
        if abs(float(s_topp[0] - s_seg[0])) > 1e-6 or abs(float(s_topp[-1] - s_seg[-1])) > 1e-6:
            raise ValueError(
                f"s_grid domain mismatch at case {case_id!r}[{idx}]: "
                f"seg=[{s_seg[0]}, {s_seg[-1]}], topp=[{s_topp[0]}, {s_topp[-1]}]"
            )
        if not math.isfinite(topp.total_time_s) or topp.total_time_s < 0.0:
            raise ValueError(f"Invalid negative/non-finite total_time_s at case {case_id!r}[{idx}]")


def _build_segment(
    seg: DualTrajectory,
    topp: ToppResult,
    cfg: CellConfig,
    chain: DualArmClosedChain,
    t_b1_w: np.ndarray,
    t_b2_w: np.ndarray,
    *,
    case_id: str,
    seg_idx: int,
    wobj_mode: str,
    next_sync_id: int,
) -> tuple[_CompiledSegment, int]:
    s_seg = np.asarray(seg.s_grid, dtype=np.float64)
    q_seg = np.asarray(seg.q_traj_rad, dtype=np.float64)
    s_topp = np.asarray(topp.s_grid, dtype=np.float64)
    t_topp = np.asarray(topp.t_grid, dtype=np.float64)
    eval_q = _build_joint_evaluator(s_seg, q_seg, closed=seg.closed)

    def _rel_pos(s_val: float) -> np.ndarray:
        q12 = eval_q(np.array([s_val], dtype=np.float64))[0]
        tf1 = chain.rob1.fk_flange(q12[:6])
        tt2 = chain.rob2.fk_tcp(q12[6:], cfg.laser_head)
        return (inv_tf(tf1) @ tt2)[:3, 3]

    # Step 1: Adaptive midpoint subdivision along curved weld seams.
    subdiv_count = 0
    s_nodes: list[float] = [float(s_topp[0])]

    def _refine_interval(s_a: float, s_b: float, depth: int) -> None:
        nonlocal subdiv_count
        if depth >= _WELD_SUBDIV_MAX_DEPTH:
            s_nodes.append(s_b)
            return
        t_a = float(np.interp(s_a, s_topp, t_topp))
        t_b = float(np.interp(s_b, s_topp, t_topp))
        if (t_b - t_a) < 2.0 * _MIN_SEG_DT_S:
            s_nodes.append(s_b)
            return
        p_a = _rel_pos(s_a)
        p_b = _rel_pos(s_b)
        s_m = 0.5 * (s_a + s_b)
        p_m = _rel_pos(s_m)
        arc_mm = float(np.linalg.norm(p_b - p_a))
        chord_err = float(np.linalg.norm(p_m - 0.5 * (p_a + p_b)))
        if chord_err >= _WELD_CHORD_ERR_MAX_MM or arc_mm > _WELD_SPACING_MAX_MM:
            subdiv_count += 1
            _refine_interval(s_a, s_m, depth + 1)
            _refine_interval(s_m, s_b, depth + 1)
        else:
            s_nodes.append(s_b)

    if seg.segment_type == "weld":
        for i in range(s_topp.shape[0] - 1):
            _refine_interval(float(s_topp[i]), float(s_topp[i + 1]), 0)
    else:
        s_nodes = [float(v) for v in s_topp]

    s_arr = np.asarray(s_nodes, dtype=np.float64)
    q_arr = eval_q(s_arr)
    t_arr = np.interp(s_arr, s_topp, t_topp)

    n_all = s_arr.shape[0]
    t_b1_tcp1_all: list[np.ndarray] = []
    t_target2_all: list[np.ndarray] = []
    p1_w_all = np.empty((n_all, 3), dtype=np.float64)
    p2_w_all = np.empty((n_all, 3), dtype=np.float64)
    p_rel_all = np.empty((n_all, 3), dtype=np.float64)

    for i in range(n_all):
        q1 = q_arr[i, :6]
        q2 = q_arr[i, 6:]
        t_w_f1 = chain.rob1.fk_flange(q1)
        t_w_tcp1 = chain.rob1.fk_tcp(q1, cfg.gripper)
        t_w_tcp2 = chain.rob2.fk_tcp(q2, cfg.laser_head)
        t_rel = inv_tf(t_w_f1) @ t_w_tcp2
        t_b1_tcp1_all.append(t_b1_w @ t_w_tcp1)
        t_target2_all.append(t_rel if wobj_mode == "coordinated_moving" else (t_b2_w @ t_w_tcp2))
        p1_w_all[i] = t_w_tcp1[:3, 3]
        p2_w_all[i] = t_w_tcp2[:3, 3]
        p_rel_all[i] = t_rel[:3, 3]

    def _pair_motion(i: int, j: int) -> tuple[float, float]:
        disp = max(
            float(np.linalg.norm(p1_w_all[j] - p1_w_all[i])),
            float(np.linalg.norm(p2_w_all[j] - p2_w_all[i])),
            float(np.linalg.norm(p_rel_all[j] - p_rel_all[i])),
        )
        max_dq_deg = float(np.max(np.abs(np.rad2deg(q_arr[j] - q_arr[i]))))
        return disp, max_dq_deg

    # Step 2: Filter degenerate consecutive duplicate waypoints (preserving endpoints & total time).
    dup_count = 0
    kept: list[int] = [0]
    for j in range(1, n_all - 1):
        disp_mm, max_dq_deg = _pair_motion(kept[-1], j)
        if disp_mm < _DUP_POS_TOL_MM and max_dq_deg < _DUP_JOINT_TOL_DEG:
            dup_count += 1
        else:
            kept.append(j)
    last_idx = n_all - 1
    while len(kept) > 1:
        disp_mm, max_dq_deg = _pair_motion(kept[-1], last_idx)
        if disp_mm < _DUP_POS_TOL_MM and max_dq_deg < _DUP_JOINT_TOL_DEG:
            kept.pop()
            dup_count += 1
        else:
            break
    kept.append(last_idx)

    # Step 3: Optional adaptive downsampling along dense weld curves (~4-8 mm spacing).
    if seg.segment_type == "weld" and len(kept) > 16:
        thinned: list[int] = [kept[0]]
        for m in range(1, len(kept) - 1):
            i_prev = thinned[-1]
            i_cur = kept[m]
            i_next = kept[m + 1]
            span_mm = float(np.linalg.norm(p_rel_all[i_next] - p_rel_all[i_prev]))
            step_mm = float(np.linalg.norm(p_rel_all[i_cur] - p_rel_all[i_prev]))
            if span_mm <= _WELD_SPACING_MAX_MM and step_mm < _WELD_SPACING_MIN_MM:
                chord_d = _point_to_segment_dist(p_rel_all[i_cur], p_rel_all[i_prev], p_rel_all[i_next])
                dt_span = float(t_arr[i_next] - t_arr[i_prev])
                alpha = (float(t_arr[i_cur] - t_arr[i_prev]) / dt_span) if dt_span > 1e-12 else 0.5
                q_lin = q_arr[i_prev] + alpha * (q_arr[i_next] - q_arr[i_prev])
                dq_dev = float(np.max(np.abs(np.rad2deg(q_arr[i_cur] - q_lin))))
                if chord_d < _WELD_DOWNSAMPLE_CHORD_MM and dq_dev < _WELD_DOWNSAMPLE_JOINT_DEG:
                    continue
            thinned.append(i_cur)
        thinned.append(kept[-1])
        kept = thinned

    # Step 4: Enforce OmniCore lookahead minimum segment duration dt_i >= 0.02 s
    # with geometric/joint deviation guards so curved paths are never blindly discarded.
    is_weld = seg.segment_type == "weld"
    max_chord_bound = _DECIMATION_WELD_CHORD_MM if is_weld else _DECIMATION_NONWELD_CHORD_MM
    max_joint_bound = _DECIMATION_WELD_JOINT_DEG if is_weld else _DECIMATION_NONWELD_JOINT_DEG
    orig_kept = list(kept)
    kept_orig_pos = list(range(len(orig_kept)))

    def _eval_drop(rem_pos: int) -> tuple[bool, float, float]:
        i_prev = kept[rem_pos - 1]
        i_next = kept[rem_pos + 1]
        o_lo = kept_orig_pos[rem_pos - 1]
        o_hi = kept_orig_pos[rem_pos + 1]
        dt_span = float(t_arr[i_next] - t_arr[i_prev])
        worst_chord = 0.0
        worst_joint = 0.0
        for o_idx in range(o_lo + 1, o_hi):
            m = orig_kept[o_idx]
            d_rel = _point_to_segment_dist(p_rel_all[m], p_rel_all[i_prev], p_rel_all[i_next])
            if is_weld:
                chord_mm = d_rel
            else:
                d_p1 = _point_to_segment_dist(p1_w_all[m], p1_w_all[i_prev], p1_w_all[i_next])
                d_p2 = _point_to_segment_dist(p2_w_all[m], p2_w_all[i_prev], p2_w_all[i_next])
                chord_mm = max(d_rel, d_p1, d_p2)
            alpha = (float(t_arr[m] - t_arr[i_prev]) / dt_span) if dt_span > 1e-12 else 0.5
            q_lin = q_arr[i_prev] + alpha * (q_arr[i_next] - q_arr[i_prev])
            joint_deg = float(np.max(np.abs(np.rad2deg(q_arr[m] - q_lin))))
            if chord_mm > worst_chord:
                worst_chord = chord_mm
            if joint_deg > worst_joint:
                worst_joint = joint_deg
            if worst_chord > max_chord_bound or worst_joint > max_joint_bound:
                return False, worst_chord, worst_joint
        return True, worst_chord, worst_joint

    dt_merged_count = 0
    max_decim_chord_mm = 0.0
    max_decim_joint_deg = 0.0
    blocked_edges: set[tuple[int, int]] = set()
    dts = [float(t_arr[kept[k + 1]] - t_arr[kept[k]]) for k in range(len(kept) - 1)]
    while len(kept) > 2:
        bad_k = next(
            (
                k
                for k, dt in enumerate(dts)
                if dt < _MIN_SEG_DT_S and (kept[k], kept[k + 1]) not in blocked_edges
            ),
            None,
        )
        if bad_k is None:
            break
        candidates: list[tuple[float, int, float, float]] = []
        for rem_pos in (bad_k + 1, bad_k):
            if 0 < rem_pos < len(kept) - 1:
                ok, c_mm, j_deg = _eval_drop(rem_pos)
                if ok:
                    score = (c_mm / max_chord_bound) + (j_deg / max_joint_bound)
                    candidates.append((score, rem_pos, c_mm, j_deg))
        if not candidates:
            blocked_edges.add((kept[bad_k], kept[bad_k + 1]))
            continue
        candidates.sort(key=lambda item: (item[0], -item[1]))
        _, chosen_pos, c_mm, j_deg = candidates[0]
        kept.pop(chosen_pos)
        kept_orig_pos.pop(chosen_pos)
        dt_merged_count += 1
        max_decim_chord_mm = max(max_decim_chord_mm, c_mm)
        max_decim_joint_deg = max(max_decim_joint_deg, j_deg)
        dts = [float(t_arr[kept[k + 1]] - t_arr[kept[k]]) for k in range(len(kept) - 1)]

    planned_time_s = float(t_topp[-1] - t_topp[0])
    # Clamp any remaining sub-0.02s step preserved by the geometric guard instead of dropping geometry.
    dts_rounded = [max(round(dt, 4), _MIN_SEG_DT_S) for dt in dts]
    emitted_time_s = float(sum(dts_rounded))

    # Step 5: Segment length statistics and strict zonedata clamping.
    seg_lengths_all: list[float] = []
    len_r1 = 0.0
    len_r2 = 0.0
    len_rel = 0.0
    for k in range(len(kept) - 1):
        i0, i1 = kept[k], kept[k + 1]
        d_r1 = float(np.linalg.norm(p1_w_all[i1] - p1_w_all[i0]))
        d_r2 = float(np.linalg.norm(p2_w_all[i1] - p2_w_all[i0]))
        d_rel = float(np.linalg.norm(p_rel_all[i1] - p_rel_all[i0]))
        len_r1 += d_r1
        len_r2 += d_r2
        len_rel += d_rel
        edge_active = [d for d in (d_r1, d_r2, d_rel) if d >= _DUP_POS_TOL_MM]
        if edge_active:
            seg_lengths_all.append(min(edge_active))

    min_seg_mm = min(seg_lengths_all) if seg_lengths_all else 0.0
    max_seg_mm = max(seg_lengths_all) if seg_lengths_all else 0.0

    zone_radius_mm = 0.0
    if len(kept) >= 3 and min_seg_mm > 0.0:
        r_raw = min(float(cfg.process.zone_radius_mm), _MAX_CUSTOM_ZONE_MM, _ZONE_SEG_FRAC * min_seg_mm)
        r_floored = math.floor(r_raw * 1000.0) / 1000.0
        if r_floored >= _MIN_CUSTOM_ZONE_MM:
            zone_radius_mm = r_floored

    total_dt = max(emitted_time_s, _MIN_SEG_DT_S)
    speed_r1_mm_s = max(len_r1 / total_dt, 10.0)
    speed_r2_source = len_rel if wobj_mode == "coordinated_moving" else len_r2
    speed_r2_mm_s = max(speed_r2_source / total_dt, 10.0)

    cfx1 = None if seg.conf1 is None else seg.conf1[3]
    cfx2 = None if seg.conf2 is None else seg.conf2[3]
    q_kept = q_arr[kept]
    t_b1_kept = [t_b1_tcp1_all[i] for i in kept]
    t_t2_kept = [t_target2_all[i] for i in kept]
    conf1_kept = [
        chain.rob1.compute_confdata(q_kept[k, :6], _infer_branch_id(q_kept[k, :6], cfx1)).as_tuple()
        for k in range(len(kept))
    ]
    conf2_kept = [
        chain.rob2.compute_confdata(q_kept[k, 6:], _infer_branch_id(q_kept[k, 6:], cfx2)).as_tuple()
        for k in range(len(kept))
    ]

    num_moves = len(kept) - 1
    sync_ids = list(range(next_sync_id, next_sync_id + num_moves))
    compiled = _CompiledSegment(
        case_id=case_id,
        seg_idx=seg_idx,
        segment_type=seg.segment_type,
        seam_id=seg.seam_id,
        q_kept=q_kept,
        t_b1_tcp1_kept=t_b1_kept,
        t_target2_kept=t_t2_kept,
        conf1_kept=conf1_kept,
        conf2_kept=conf2_kept,
        dts=dts_rounded,
        sync_ids=sync_ids,
        speed_r1_mm_s=speed_r1_mm_s,
        speed_r2_mm_s=speed_r2_mm_s,
        zone_radius_mm=zone_radius_mm,
        min_seg_mm=min_seg_mm,
        max_seg_mm=max_seg_mm,
        num_input_waypoints=int(s_topp.shape[0]),
        duplicates_filtered=dup_count,
        lookahead_merged=dt_merged_count,
        subdivisions_added=subdiv_count,
        max_decimation_chord_mm=max_decim_chord_mm,
        max_decimation_joint_deg=max_decim_joint_deg,
        planned_time_s=planned_time_s,
        emitted_time_s=emitted_time_s,
    )
    return compiled, next_sync_id + num_moves


def _strip_rapid_comment(line: str) -> str:
    in_str = False
    for idx, ch in enumerate(line):
        if ch == '"':
            in_str = not in_str
        elif ch == "!" and not in_str:
            return line[:idx]
    return line


def _strip_rapid_strings(code: str) -> str:
    out: list[str] = []
    in_str = False
    for ch in code:
        if ch == '"':
            in_str = not in_str
            out.append(" ")
        elif not in_str:
            out.append(ch)
    return "".join(out)


def _extract_sync_info(mod_text: str) -> tuple[list[str], list[tuple[str, str]]]:
    declared: list[str] = []
    calls: list[tuple[str, str]] = []
    for raw_line in mod_text.splitlines():
        code = _strip_rapid_comment(raw_line).strip()
        if not code:
            continue
        m_decl = _SYNC_DECL_RE.match(code)
        if m_decl is not None:
            declared.append(m_decl.group(1))
            continue
        m_call = _SYNC_CALL_RE.match(code)
        if m_call is not None:
            calls.append((m_call.group(1).lower(), m_call.group(2)))
    return declared, calls


def _check_module_syntax(label: str, mod_text: str) -> None:
    if not mod_text.isascii():
        raise ValueError(f"{label} contains non-ASCII characters")

    counts_open = {k: 0 for k in _BLOCK_OPEN_RE}
    counts_close = {k: 0 for k in _BLOCK_CLOSE_RE}
    open_brackets = {"(": ")", "[": "]", "{": "}"}
    close_brackets = {v: k for k, v in open_brackets.items()}
    is_multimove = bool(
        re.search(r"\b(?:WaitSyncTask|SyncMoveOn|SyncMoveOff|task_list)\b", mod_text, re.IGNORECASE)
    )
    current_proc: str | None = None
    in_error_block = False
    has_store_path = False

    for line_no, raw_line in enumerate(mod_text.splitlines(), start=1):
        if len(raw_line) > _MAX_RAPID_LINE_LEN:
            raise ValueError(f"{label}:{line_no} exceeds max line length {_MAX_RAPID_LINE_LEN}: {len(raw_line)}")
        code = _strip_rapid_comment(raw_line).strip()
        if not code:
            continue

        in_str = False
        stack: list[str] = []
        for ch in code:
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch in open_brackets:
                stack.append(ch)
            elif ch in close_brackets:
                if not stack or stack[-1] != close_brackets[ch]:
                    raise ValueError(f"{label}:{line_no} has unmatched bracket {ch!r}: {raw_line}")
                stack.pop()
        if in_str:
            raise ValueError(f"{label}:{line_no} has unterminated string literal: {raw_line}")
        if stack:
            raise ValueError(f"{label}:{line_no} has unclosed brackets {stack}: {raw_line}")

        for key, pat in _BLOCK_OPEN_RE.items():
            if pat.match(code):
                counts_open[key] += 1
        for key, pat in _BLOCK_CLOSE_RE.items():
            if pat.match(code):
                counts_close[key] += 1

        if not _NO_SEMI_RE.match(code) and not code.endswith(";"):
            raise ValueError(f"{label}:{line_no} missing trailing semicolon: {raw_line}")

        code_no_str = _strip_rapid_strings(code)
        m_proc = _PROC_NAME_RE.match(code_no_str)
        if m_proc is not None:
            current_proc = m_proc.group(1)
            in_error_block = False
            has_store_path = False
        elif _ERROR_LINE_RE.match(code_no_str):
            in_error_block = True
            has_store_path = False
        elif _ENDPROC_LINE_RE.match(code_no_str):
            current_proc = None
            in_error_block = False
            has_store_path = False
        elif in_error_block:
            if _STORE_PATH_RE.search(code_no_str):
                has_store_path = True
            if _MOVE_CMD_RE.search(code_no_str) and not has_store_path:
                raise ValueError(
                    f"{label}:{line_no} Move instruction inside ERROR handler without StorePath: {raw_line}"
                )
            if _RESTO_PATH_RE.search(code_no_str):
                has_store_path = False
            if (
                is_multimove
                and current_proc is not None
                and current_proc.lower() == "main"
                and _TRYNEXT_RE.search(code_no_str)
            ):
                raise ValueError(
                    f"{label}:{line_no} TRYNEXT is forbidden inside MultiMove main() ERROR handler: {raw_line}"
                )

    if counts_open["MODULE"] != 1 or counts_close["MODULE"] != 1:
        raise ValueError(f"{label} must contain exactly one balanced MODULE/ENDMODULE")
    for key in ("RECORD", "PROC", "IF", "FOR"):
        if counts_open[key] != counts_close[key]:
            raise ValueError(f"{label} unbalanced {key} blocks: open={counts_open[key]} close={counts_close[key]}")


def verify_rapid_bundle(bundle: RapidBundle) -> None:
    """Validate structural RAPID syntax, unique syncidents, sync pairing, monotonic ``\\ID``, and positive ``\\T``."""
    _check_module_syntax("T_ROB1", bundle.rob1_module)
    _check_module_syntax("T_ROB2", bundle.rob2_module)

    decl1, calls1 = _extract_sync_info(bundle.rob1_module)
    decl2, calls2 = _extract_sync_info(bundle.rob2_module)
    for label, decl, calls in (("T_ROB1", decl1, calls1), ("T_ROB2", decl2, calls2)):
        if len(decl) != len(set(decl)):
            raise ValueError(f"{label} contains duplicate VAR syncident declaration")
        for ident in decl:
            if len(ident) > _MAX_RAPID_IDENT_LEN:
                raise ValueError(f"{label} syncident {ident!r} exceeds {_MAX_RAPID_IDENT_LEN} characters")
        decl_set = set(decl)
        used_idents: list[str] = []
        for cmd, ident in calls:
            if ident not in decl_set:
                raise ValueError(f"{label} uses undeclared syncident {ident!r} in {cmd}")
            used_idents.append(ident)
        if len(used_idents) != len(set(used_idents)):
            raise ValueError(f"{label} reuses a syncident across distinct sync points")

    if calls1 != calls2:
        raise ValueError(
            f"syncident call sequence mismatch between T_ROB1 ({len(calls1)} calls) and T_ROB2 ({len(calls2)} calls)"
        )

    on1 = len(_SYNC_ON_RE.findall(bundle.rob1_module))
    off1 = len(_SYNC_OFF_RE.findall(bundle.rob1_module))
    on2 = len(_SYNC_ON_RE.findall(bundle.rob2_module))
    off2 = len(_SYNC_OFF_RE.findall(bundle.rob2_module))
    if not (on1 == off1 == on2 == off2):
        raise ValueError(
            f"Unpaired SyncMoveOn/SyncMoveOff counts: "
            f"ROB1=({on1}, {off1}), ROB2=({on2}, {off2})"
        )

    ids1 = [int(m) for m in _ID_RE.findall(bundle.rob1_module)]
    ids2 = [int(m) for m in _ID_RE.findall(bundle.rob2_module)]
    if ids1 != ids2:
        raise ValueError(
            f"\\ID sequence mismatch between T_ROB1 ({len(ids1)} IDs) and T_ROB2 ({len(ids2)} IDs)"
        )
    if any(i <= 0 for i in ids1):
        raise ValueError("All MultiMove \\ID values must be strictly positive integers")
    if len(ids1) != len(set(ids1)):
        raise ValueError("Duplicate MultiMove \\ID detected")
    if ids1 != sorted(ids1):
        raise ValueError("MultiMove \\ID sequence must be strictly increasing")
    if bundle.sync_count != len(ids1):
        raise ValueError(f"bundle.sync_count ({bundle.sync_count}) != emitted \\ID count ({len(ids1)})")

    ts1 = [float(m) for m in _T_RE.findall(bundle.rob1_module)]
    ts2 = [float(m) for m in _T_RE.findall(bundle.rob2_module)]
    if len(ts1) != len(ts2):
        raise ValueError(f"\\T argument count mismatch: T_ROB1={len(ts1)} vs T_ROB2={len(ts2)}")
    for idx, (t1, t2) in enumerate(zip(ts1, ts2, strict=True)):
        if not (math.isfinite(t1) and math.isfinite(t2)) or t1 <= 0.0 or t2 <= 0.0:
            raise ValueError(f"Non-positive or non-finite \\T value at index {idx}: ({t1}, {t2})")
        if abs(t1 - t2) > 1e-6:
            raise ValueError(f"\\T duration mismatch between tasks at index {idx}: {t1} vs {t2}")


def _emit_task_module(
    *,
    is_rob1: bool,
    cases: list[tuple[str, str, list[_CompiledSegment]]],
    cfg: CellConfig,
    timing_mode: str,
    wobj_mode: str,
    total_sync_count: int,
    enable_world_zones: bool = True,
    task_frame: BasePose | None = None,
) -> str:
    task_name = "T_ROB1" if is_rob1 else "T_ROB2"
    rob_tag = "rob1" if is_rob1 else "rob2"
    tool = cfg.gripper if is_rob1 else cfg.laser_head
    wobj_name = "wobj0" if (is_rob1 or wobj_mode == "world_sync") else "wobj_part_rob1"
    wz_ref_frame = task_frame if task_frame is not None else (cfg.base1 if is_rob1 else cfg.base2)
    wz_lo, wz_hi = compute_wz_bounds_in_base(wz_ref_frame)
    acc_pct, ramp_pct = cfg.acc_set_pct
    log_file = f"dualweld_timing_{rob_tag}.log"

    lines: list[str] = [
        "MODULE Module1",
        "    !***********************************************************",
        f"    ! Auto-generated by DualWeld-Opt ({task_name})",
        f"    ! Timing: {timing_mode} | WObj: {wobj_mode} | SyncIDs: {total_sync_count}",
        "    !***********************************************************",
        "",
        "    RECORD weld_meta",
        "        string case_id;",
        "        num seg_idx;",
        "        string seg_type;",
        "        string seam_id;",
        "        num duration_s;",
        "    ENDRECORD",
        "",
        f"    {_fmt_tool_decl(tool)}",
    ]

    if not is_rob1 and wobj_mode == "coordinated_moving":
        lines.append(
            "    ! User frame attached to ROB_1 flange (tool0); robtargets in flange1 frame."
        )
        lines.append(
            '    PERS wobjdata wobj_part_rob1 := [FALSE, FALSE, "ROB_1", [[0,0,0],[1,0,0,0]], [[0,0,0],[1,0,0,0]]];'
        )
    elif not is_rob1:
        lines.append("    ! World-sync alternate template using ROB_2 base frame (wobj0).")

    lines.extend(
        [
            "",
            '    PERS tasks task_list{2} := [["T_ROB1"], ["T_ROB2"]];',
        ]
    )
    for c_idx, (_, _, segs) in enumerate(cases):
        for seg in segs:
            for prefix in ("sync_st", "sync_on", "sync_of", "sync_en"):
                lines.append(f"    VAR syncident {prefix}_c{c_idx}_s{seg.seg_idx};")

    lines.append("")
    if enable_world_zones:
        lines.extend(
            [
                "    ! Temporary WorldZones envelope interlock (active by default in main()).",
                "    ! Optional: bind a wzstationary / WZLimSup \\Stat version to POWER_ON for permanent interlock.",
                "    VAR wztemporary wz_shared;",
                "    VAR shapedata vol_shared;",
                "    VAR bool bWZActive := FALSE;",
                f"    CONST pos pWzLow := [{_fmt_num(wz_lo[0], 1)},{_fmt_num(wz_lo[1], 1)},{_fmt_num(wz_lo[2], 1)}];",
                f"    CONST pos pWzHigh := [{_fmt_num(wz_hi[0], 1)},{_fmt_num(wz_hi[1], 1)},{_fmt_num(wz_hi[2], 1)}];",
            ]
        )
    else:
        lines.append("    ! WorldZones disabled (--no-wz) for controllers using SafeMove without option 3108-1.")
    lines.extend(
        [
            "    VAR bool bInSyncMove := FALSE;",
            "    VAR iodev fLog;",
            "    VAR bool bLogOpen := FALSE;",
            "",
            "    VAR clock clkCase;",
            "    VAR clock clkSeg;",
            "    VAR num nCaseTime := 0;",
            "    VAR num nSegTime := 0;",
        ]
    )
    if not is_rob1:
        lines.append("    VAR bool bLaserOn := FALSE;")

    lines.append("")
    # Declarations: speeds, zones, metadata, entry jointtargets, and robtargets.
    target_counter = 1
    entry_counter = 1
    seg_data_names: dict[tuple[int, int], tuple[str, str, str | None, list[str]]] = {}

    for c_idx, (_, _, segs) in enumerate(cases):
        prev_q_end: np.ndarray | None = None
        for seg_pos, seg in enumerate(segs):
            v_name = f"v_c{c_idx}_s{seg.seg_idx}"
            speed_val = seg.speed_r1_mm_s if is_rob1 else seg.speed_r2_mm_s
            lines.append(f"    {_fmt_speeddata(v_name, speed_val)}")

            if seg.zone_radius_mm > 0.0:
                z_name = f"z_c{c_idx}_s{seg.seg_idx}"
                lines.append(f"    {_fmt_zonedata(z_name, seg.zone_radius_mm, seg.min_seg_mm)}")
            else:
                z_name = "fine"

            m_name = f"m_c{c_idx}_s{seg.seg_idx}"
            tp_case = sanitize_tp_tag(seg.case_id)
            lines.append(
                f'    CONST weld_meta {m_name} := ["{tp_case}",{seg.seg_idx},'
                f'"{seg.segment_type}","{sanitize_tp_tag(seg.seam_id, 20)}",{_fmt_num(seg.emitted_time_s, 4)}];'
            )

            need_entry_move = seg_pos == 0 or prev_q_end is None or (
                float(np.max(np.abs(np.rad2deg(seg.q_kept[0] - prev_q_end)))) > _DUP_JOINT_TOL_DEG
            )
            j_name: str | None = None
            if need_entry_move:
                j_name = f"j{'1' if is_rob1 else '2'}_{entry_counter:04d}"
                entry_counter += 1
                q0 = seg.q_kept[0, :6] if is_rob1 else seg.q_kept[0, 6:]
                lines.append(f"    {_fmt_jointtarget(j_name, q0)}")
            prev_q_end = seg.q_kept[-1]

            pt_names: list[str] = []
            prev_q: np.ndarray | None = None
            tfs = seg.t_b1_tcp1_kept if is_rob1 else seg.t_target2_kept
            confs = seg.conf1_kept if is_rob1 else seg.conf2_kept
            for k in range(1, len(tfs)):
                p_name = f"p{'1' if is_rob1 else '2'}_{target_counter:05d}"
                target_counter += 1
                decl, prev_q = _fmt_robtarget(p_name, tfs[k], confs[k], prev_q)
                lines.append(f"    {decl}")
                pt_names.append(p_name)

            seg_data_names[(c_idx, seg.seg_idx)] = (v_name, z_name, j_name, pt_names)

    lines.extend(
        [
            "",
            "    PROC WriteLog(string sLine)",
            "        TPWrite sLine;",
            "        IF bLogOpen THEN",
            "            Write fLog, sLine;",
            "        ENDIF",
            "    ENDPROC",
            "",
        ]
    )

    if enable_world_zones:
        lines.extend(
            [
                "    PROC SetupWorldZones()",
                "        IF bWZActive THEN",
                "            WZFree wz_shared;",
                "            bWZActive := FALSE;",
                "        ENDIF",
                "        WZBoxDef \\Outside, vol_shared, pWzLow, pWzHigh;",
                "        WZLimSup \\Temp, wz_shared, vol_shared;",
                "        bWZActive := TRUE;",
                "    ENDPROC",
                "",
            ]
        )

    if not is_rob1:
        lines.extend(
            [
                "    PROC SetLaserPower(bool bState)",
                "        bLaserOn := bState;",
                "        IF bState THEN",
                '            TPWrite "DUALWELD_LASER|ON";',
                "        ELSE",
                '            TPWrite "DUALWELD_LASER|OFF";',
                "        ENDIF",
                "    ENDPROC",
                "",
            ]
        )

    for c_idx, (case_id, proc_name, segs) in enumerate(cases):
        tp_case = sanitize_tp_tag(case_id)
        lines.extend(
            [
                f"    PROC {proc_name}()",
                f"        AccSet {acc_pct}, {ramp_pct};",
                "        ConfJ \\Off;",
                "        ConfL \\Off;",
            ]
        )
        for seg_pos, seg in enumerate(segs):
            v_name, z_name, j_name, pt_names = seg_data_names[(c_idx, seg.seg_idx)]
            s_st = f"sync_st_c{c_idx}_s{seg.seg_idx}"
            s_on = f"sync_on_c{c_idx}_s{seg.seg_idx}"
            s_of = f"sync_of_c{c_idx}_s{seg.seg_idx}"
            s_en = f"sync_en_c{c_idx}_s{seg.seg_idx}"
            lines.append(
                f"        ! Segment {seg.seg_idx}: {seg.segment_type} ({seg.seam_id}) "
                f"min={_fmt_num(seg.min_seg_mm, 2)}mm z={_fmt_num(seg.zone_radius_mm, 3)}mm"
            )
            if j_name is not None:
                lines.append(f"        MoveAbsJ {j_name}, v500, fine, {tool.name}\\WObj:=wobj0;")
            lines.append(f"        WaitSyncTask {s_st}, task_list;")
            if seg_pos == 0:
                lines.append("        ClkReset clkCase;")
                lines.append("        ClkStart clkCase;")
            lines.append("        ClkReset clkSeg;")
            lines.append("        ClkStart clkSeg;")
            lines.append(f"        SyncMoveOn {s_on}, task_list;")
            lines.append("        bInSyncMove := TRUE;")
            if not is_rob1 and seg.segment_type == "weld":
                lines.append("        SetLaserPower TRUE;")

            last_k = len(pt_names) - 1
            for k, p_name in enumerate(pt_names):
                zone_tok = "fine" if k == last_k else z_name
                sync_id = seg.sync_ids[k]
                if timing_mode == "time_t":
                    speed_tok = f"{v_name}\\T:={_fmt_num(seg.dts[k], 4)}"
                else:
                    speed_tok = v_name
                lines.append(
                    f"        MoveL {p_name}\\ID:={sync_id}, {speed_tok}, {zone_tok}, "
                    f"{tool.name}\\WObj:={wobj_name};"
                )

            if not is_rob1 and seg.segment_type == "weld":
                lines.append("        SetLaserPower FALSE;")
            lines.append(f"        SyncMoveOff {s_of};")
            lines.append("        bInSyncMove := FALSE;")
            lines.append("        ClkStop clkSeg;")
            lines.append("        nSegTime := ClkRead(clkSeg);")
            lines.append(f"        WaitSyncTask {s_en}, task_list;")
            lines.append(
                f'        WriteLog "DUALWELD_TIMING|{tp_case}|{seg.seg_idx}|{seg.segment_type}|"'
                " + ValToStr(Round(nSegTime\\Dec:=4));"
            )

        lines.extend(
            [
                "        ClkStop clkCase;",
                "        nCaseTime := ClkRead(clkCase);",
                f'        WriteLog "DUALWELD_TIMING|{tp_case}|TOTAL|cycle|"'
                " + ValToStr(Round(nCaseTime\\Dec:=4));",
                "        ConfL \\On;",
                "        ConfJ \\On;",
                "    ERROR",
            ]
        )
        if not is_rob1:
            lines.append("        SetLaserPower FALSE;")
        lines.extend(
            [
                f'        WriteLog "DUALWELD_ERR|{"ROB1" if is_rob1 else "ROB2"}|ERRNO=" + ValToStr(ERRNO);',
                "        StopMove;",
                "        ClearPath;",
                "        IF bInSyncMove THEN",
                "            bInSyncMove := FALSE;",
                "        ENDIF",
                "        IF bLogOpen THEN",
                "            Close fLog;",
                "            bLogOpen := FALSE;",
                "        ENDIF",
                "        Stop \\AllMoveTasks;",
                "    ENDPROC",
                "",
            ]
        )

    lines.append("    PROC main()")
    lines.append(f'        Open "HOME:" \\File:="{log_file}", fLog \\Write;')
    lines.append("        bLogOpen := TRUE;")
    if enable_world_zones:
        lines.append("        SetupWorldZones;")
    lines.append(f"        AccSet {acc_pct}, {ramp_pct};")
    for _, proc_name, _ in cases:
        lines.append(f"        {proc_name};")
    if enable_world_zones:
        lines.extend(
            [
                "        IF bWZActive THEN",
                "            WZFree wz_shared;",
                "            bWZActive := FALSE;",
                "        ENDIF",
            ]
        )
    lines.extend(
        [
            "        IF bLogOpen THEN",
            "            Close fLog;",
            "            bLogOpen := FALSE;",
            "        ENDIF",
            "    ERROR",
        ]
    )
    if not is_rob1:
        lines.append("        SetLaserPower FALSE;")
    lines.extend(
        [
            f'        TPWrite "DUALWELD_MAIN_ERR|{"ROB1" if is_rob1 else "ROB2"}|ERRNO=" + ValToStr(ERRNO);',
            "        IF bLogOpen THEN",
            f'            Write fLog, "DUALWELD_MAIN_ERR|{"ROB1" if is_rob1 else "ROB2"}|ERRNO=" + ValToStr(ERRNO);',
            "            Close fLog;",
            "            bLogOpen := FALSE;",
            "        ENDIF",
            "        StopMove;",
            "        ClearPath;",
            "        IF bInSyncMove THEN",
            "            bInSyncMove := FALSE;",
            "        ENDIF",
            "        Stop \\AllMoveTasks;",
            "    ENDPROC",
            "ENDMODULE",
            "",
        ]
    )
    return "\n".join(lines)


def compile_batch_timing_rapid(
    case_bundles: dict[str, tuple[list[DualTrajectory], list[ToppResult]]],
    cfg: CellConfig,
    *,
    timing_mode: str = "time_t",
    wobj_mode: str = "coordinated_moving",
    enable_world_zones: bool = True,
    task_frame: BasePose | None = None,
) -> RapidBundle:
    """Compile multiple cases into one synchronized dual-task MultiMove timing module pair."""
    if not case_bundles:
        raise ValueError("case_bundles must not be empty")
    if timing_mode not in VALID_TIMING_MODES:
        raise ValueError(f"Invalid timing_mode {timing_mode!r}; expected one of {sorted(VALID_TIMING_MODES)}")
    if wobj_mode not in VALID_WOBJ_MODES:
        raise ValueError(f"Invalid wobj_mode {wobj_mode!r}; expected one of {sorted(VALID_WOBJ_MODES)}")

    chain = DualArmClosedChain(cfg)
    if task_frame is not None:
        t_task_w = inv_tf(base_transform(task_frame))
        t_b1_w = t_task_w
        t_b2_w = t_task_w
    else:
        t_b1_w = inv_tf(base_transform(cfg.base1))
        t_b2_w = inv_tf(base_transform(cfg.base2))

    next_sync_id = _INITIAL_SYNC_ID
    used_procs: set[str] = set()
    compiled_cases: list[tuple[str, str, list[_CompiledSegment]]] = []
    manifest: list[dict[str, Any]] = []

    for case_id, (segments, topp_results) in case_bundles.items():
        _validate_case_inputs(
            segments,
            topp_results,
            case_id=case_id,
            timing_mode=timing_mode,
            wobj_mode=wobj_mode,
        )
        base_proc = sanitize_rapid_id(case_id, prefix="RunCase_", max_len=_MAX_RAPID_IDENT_LEN)
        proc_name = base_proc
        suffix_idx = 2
        while proc_name in used_procs:
            tag = f"_{suffix_idx}"
            proc_name = f"{base_proc[: _MAX_RAPID_IDENT_LEN - len(tag)]}{tag}"
            suffix_idx += 1
        used_procs.add(proc_name)

        segs_compiled: list[_CompiledSegment] = []
        for seg_idx, (seg, topp) in enumerate(zip(segments, topp_results, strict=True)):
            c_seg, next_sync_id = _build_segment(
                seg,
                topp,
                cfg,
                chain,
                t_b1_w,
                t_b2_w,
                case_id=case_id,
                seg_idx=seg_idx,
                wobj_mode=wobj_mode,
                next_sync_id=next_sync_id,
            )
            segs_compiled.append(c_seg)
            manifest.append(
                {
                    "case_id": case_id,
                    "seg_idx": seg_idx,
                    "segment_type": c_seg.segment_type,
                    "seam_id": c_seg.seam_id,
                    "num_input_waypoints": c_seg.num_input_waypoints,
                    "num_emitted_waypoints": int(c_seg.q_kept.shape[0]),
                    "num_sync_moves": len(c_seg.sync_ids),
                    "duplicates_filtered": c_seg.duplicates_filtered,
                    "lookahead_merged": c_seg.lookahead_merged,
                    "subdivisions_added": c_seg.subdivisions_added,
                    "max_decimation_chord_mm": c_seg.max_decimation_chord_mm,
                    "max_decimation_joint_deg": c_seg.max_decimation_joint_deg,
                    "min_seg_mm": c_seg.min_seg_mm,
                    "max_seg_mm": c_seg.max_seg_mm,
                    "zone_radius_mm": c_seg.zone_radius_mm,
                    "planned_time_s": c_seg.planned_time_s,
                    "emitted_time_s": c_seg.emitted_time_s,
                    "first_sync_id": c_seg.sync_ids[0],
                    "last_sync_id": c_seg.sync_ids[-1],
                    "timing_mode": timing_mode,
                    "wobj_mode": wobj_mode,
                }
            )
        compiled_cases.append((case_id, proc_name, segs_compiled))

    total_sync_count = next_sync_id - _INITIAL_SYNC_ID
    rob1_mod = _emit_task_module(
        is_rob1=True,
        cases=compiled_cases,
        cfg=cfg,
        timing_mode=timing_mode,
        wobj_mode=wobj_mode,
        total_sync_count=total_sync_count,
        enable_world_zones=enable_world_zones,
        task_frame=task_frame,
    )
    rob2_mod = _emit_task_module(
        is_rob1=False,
        cases=compiled_cases,
        cfg=cfg,
        timing_mode=timing_mode,
        wobj_mode=wobj_mode,
        total_sync_count=total_sync_count,
        enable_world_zones=enable_world_zones,
        task_frame=task_frame,
    )
    bundle = RapidBundle(
        rob1_module=rob1_mod,
        rob2_module=rob2_mod,
        sync_count=total_sync_count,
        segment_manifest=manifest,
    )
    verify_rapid_bundle(bundle)
    return bundle


def compile_multimove_rapid(
    segments: list[DualTrajectory],
    topp_results: list[ToppResult],
    cfg: CellConfig,
    *,
    case_id: str,
    timing_mode: str = "time_t",
    wobj_mode: str = "coordinated_moving",
    enable_world_zones: bool = True,
    task_frame: BasePose | None = None,
) -> RapidBundle:
    """Compile a single dual-arm cycle into paired OmniCore MultiMove RAPID modules."""
    _validate_case_inputs(
        segments,
        topp_results,
        case_id=case_id,
        timing_mode=timing_mode,
        wobj_mode=wobj_mode,
    )
    return compile_batch_timing_rapid(
        {case_id: (segments, topp_results)},
        cfg,
        timing_mode=timing_mode,
        wobj_mode=wobj_mode,
        enable_world_zones=enable_world_zones,
        task_frame=task_frame,
    )
