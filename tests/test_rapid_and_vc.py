"""Tests for Task 8: OmniCore MultiMove RAPID compiler, calibration harness, and VC log parser."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from dualweld_opt.collision import DualArmCollisionChecker
from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    BUILTIN_CASE_IDS,
    build_builtin_weldment,
    build_seam_curve,
    extract_seam_from_dual_mesh,
)
from dualweld_opt.kinematics import DualArmClosedChain
from dualweld_opt.kinematics.robot6dof import inv_tf, make_tf, rot_z
from dualweld_opt.models import DualTrajectory, ToppResult
from dualweld_opt.planner import plan_weldment_full_cycle
from dualweld_opt.rapid import (
    RapidBundle,
    compile_batch_timing_rapid,
    compile_multimove_rapid,
    export_station_manifest,
    generate_fk_calibration_rapid,
    parse_vc_calibration_log,
    parse_vc_timing_log,
    verify_rapid_bundle,
)
from dualweld_opt.toppra import solve_full_cycle_toppra

_ID_RE = re.compile(r"\\ID:=\s*(-?\d+)")
_T_RE = re.compile(r"\\T:=\s*(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")
_ZONE_DEF_RE = re.compile(
    r"CONST\s+zonedata\s+(\w+)\s*:=\s*\[\s*FALSE\s*,\s*([0-9.eE+-]+)\s*,"
    r"\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*,"
    r"\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]\s*;"
)
_SYNC_ON_RE = re.compile(r"\bSyncMoveOn\b")
_SYNC_OFF_RE = re.compile(r"\bSyncMoveOff\b")
_SYNC_DECL_RE = re.compile(r"^\s*VAR\s+syncident\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", re.MULTILINE)
_SYNC_CALL_RE = re.compile(
    r"^\s*(WaitSyncTask|SyncMoveOn|SyncMoveOff)\s+([A-Za-z_][A-Za-z0-9_]*)\s*[,;]",
    re.MULTILINE,
)


def _extract_ids(mod: str) -> list[int]:
    return [int(m) for m in _ID_RE.findall(mod)]


def _extract_times(mod: str) -> list[float]:
    return [float(m) for m in _T_RE.findall(mod)]


def _extract_zone_radii(mod: str) -> dict[str, float]:
    return {m.group(1): float(m.group(2)) for m in _ZONE_DEF_RE.finditer(mod)}


def _extract_zone_tcp_and_ori(mod: str) -> dict[str, tuple[float, float]]:
    return {m.group(1): (float(m.group(2)), float(m.group(3))) for m in _ZONE_DEF_RE.finditer(mod)}


def _assert_moveabsj_uses_wobj0_outside_sync(mod: str, label: str) -> None:
    in_sync = False
    for line_no, raw in enumerate(mod.splitlines(), start=1):
        code = raw.split("!", 1)[0].strip()
        if not code:
            continue
        if _SYNC_ON_RE.search(code):
            in_sync = True
            continue
        if _SYNC_OFF_RE.search(code):
            in_sync = False
            continue
        if not in_sync and code.startswith("MoveAbsJ"):
            assert "wobj_part_rob1" not in code, f"{label}:{line_no} MoveAbsJ uses moving wobj_part_rob1: {code}"
            assert r"\WObj:=wobj0" in code, f"{label}:{line_no} MoveAbsJ outside SyncMoveOn must use wobj0: {code}"


def _make_synthetic_cycle(
    chain: DualArmClosedChain,
    seam_id: str = "seam_0",
    n_weld: int = 16,
    offset_rad: float = 0.0,
) -> tuple[list[DualTrajectory], list[ToppResult]]:
    """Create a lightweight kinematics-valid dual-arm cycle for batch compilation tests."""
    q1_base = np.deg2rad([0.0, 20.0, -15.0, 0.0, 45.0, 0.0]) + offset_rad
    q2_base = np.deg2rad([0.0, 15.0, -10.0, 0.0, 50.0, 0.0]) - 0.5 * offset_rad
    q_start = np.concatenate([q1_base, q2_base])

    s_app = np.linspace(0.0, 1.0, 4)
    q_app = np.array([q_start + (t - 1.0) * np.deg2rad([0, -5, 5, 0, 0, 0, 0, -6, 4, 0, 0, 0]) for t in s_app])

    s_weld = np.linspace(0.0, 1.0, n_weld)
    q_weld = np.empty((n_weld, 12), dtype=np.float64)
    seam_pts = np.empty((n_weld, 3), dtype=np.float64)
    for i, u in enumerate(s_weld):
        theta = 2.0 * math.pi * u
        dq1 = np.array([0.08 * math.sin(theta), 0.05 * math.cos(theta), 0.04 * math.sin(theta), 0.0, 0.03 * math.cos(theta), 0.05 * theta])
        dq2 = np.array([-0.06 * math.sin(theta), 0.06 * math.cos(theta), -0.04 * math.sin(theta), 0.04 * math.cos(theta), 0.03 * math.sin(theta), -0.04 * theta])
        q_weld[i] = np.concatenate([q1_base + dq1, q2_base + dq2])
        seam_pts[i] = np.array([55.0 * math.cos(theta), 55.0 * math.sin(theta), 12.0 * math.sin(2.0 * theta)])

    s_ret = np.linspace(0.0, 1.0, 4)
    q_ret = np.array([q_weld[-1] + t * np.deg2rad([0, -5, 5, 0, 0, 0, 0, -6, 4, 0, 0, 0]) for t in s_ret])

    c1 = chain.rob1.compute_confdata(q_weld[0, :6], 0).as_tuple()
    c2 = chain.rob2.compute_confdata(q_weld[0, 6:], 0).as_tuple()

    segs = [
        DualTrajectory(segment_type="approach", seam_id=seam_id, s_grid=s_app, q_traj_rad=q_app, conf1=c1, conf2=c2),
        DualTrajectory(
            segment_type="weld",
            seam_id=seam_id,
            s_grid=s_weld,
            q_traj_rad=q_weld,
            seam_points_part_mm=seam_pts,
            conf1=c1,
            conf2=c2,
            closed=False,
        ),
        DualTrajectory(segment_type="retract", seam_id=seam_id, s_grid=s_ret, q_traj_rad=q_ret, conf1=c1, conf2=c2),
    ]
    topps = solve_full_cycle_toppra(segs, chain.cfg)
    return segs, topps


def _assert_common_multimove_invariants(bundle: RapidBundle, *, timing_mode: str, wobj_mode: str) -> None:
    rob1 = bundle.rob1_module
    rob2 = bundle.rob2_module

    for label, mod in (("T_ROB1", rob1), ("T_ROB2", rob2)):
        assert "MODULE Module1" in mod, label
        assert "ENDMODULE" in mod, label
        assert "RECORD weld_meta" in mod, label
        assert "ENDRECORD" in mod, label
        assert "PERS tasks task_list{2}" in mod, label
        assert "WaitSyncTask" in mod, label
        assert "AccSet 60, 60;" in mod, label
        assert "VAR wztemporary wz_shared;" in mod, label
        assert "VAR shapedata vol_shared;" in mod, label
        assert "VAR bool bWZActive := FALSE;" in mod, label
        assert "VAR bool bInSyncMove := FALSE;" in mod, label
        assert "WZBoxDef \\Outside, vol_shared" in mod, label
        assert "WZLimSup \\Temp, wz_shared, vol_shared;" in mod, label
        assert "WZFree wz_shared;" in mod, label
        assert "bEnablePowerOnWZ" not in mod, label
        assert "\n        SetupWorldZones;\n" in mod, label
        assert "StopMove;" in mod, label
        assert "ClearPath;" in mod, label
        assert "Stop \\AllMoveTasks;" in mod, label
        assert "TRYNEXT;" not in mod, label
        assert "ClkReset" in mod, label
        assert "ClkStart" in mod, label
        assert "ClkStop" in mod, label
        assert "ClkRead(" in mod, label
        assert "DUALWELD_TIMING|" in mod, label
        assert "ERROR" in mod, label
        assert mod.isascii(), f"{label} contains non-ASCII characters"
        assert max(len(line) for line in mod.splitlines()) <= 160, f"{label} has overly long line"

        sync_decls = _SYNC_DECL_RE.findall(mod)
        sync_calls = _SYNC_CALL_RE.findall(mod)
        assert sync_decls and len(sync_decls) == len(set(sync_decls))
        assert all(len(name) <= 32 for name in sync_decls)
        used_idents = [ident for _, ident in sync_calls]
        assert len(used_idents) == len(set(used_idents)), f"{label} reused a syncident"
        assert set(used_idents) == set(sync_decls)

    assert _SYNC_CALL_RE.findall(rob1) == _SYNC_CALL_RE.findall(rob2)
    _assert_moveabsj_uses_wobj0_outside_sync(rob1, "T_ROB1")
    _assert_moveabsj_uses_wobj0_outside_sync(rob2, "T_ROB2")
    case_order: list[str] = []
    min_seg_by_zone: dict[str, float] = {}
    for entry in bundle.segment_manifest:
        assert "max_decimation_chord_mm" in entry
        assert "max_decimation_joint_deg" in entry
        cid = entry["case_id"]
        if cid not in case_order:
            case_order.append(cid)
        c_idx = case_order.index(cid)
        min_seg_by_zone[f"z_c{c_idx}_s{entry['seg_idx']}"] = float(entry["min_seg_mm"])
    for label, mod in (("T_ROB1", rob1), ("T_ROB2", rob2)):
        for z_name, (r_tcp, r_ori) in _extract_zone_tcp_and_ori(mod).items():
            min_seg = min_seg_by_zone[z_name]
            assert r_tcp <= r_ori, f"{label} {z_name}: pzone_ori ({r_ori}) < pzone_tcp ({r_tcp})"
            assert r_ori <= 0.45 * min_seg + 1e-9, f"{label} {z_name}: pzone_ori ({r_ori}) > 0.45 * {min_seg}"
            assert r_ori <= 0.5 * min_seg, f"{label} {z_name}: pzone_ori ({r_ori}) > 0.5 * {min_seg}"

    assert "PERS tooldata tGripper" in rob1
    assert "PERS tooldata tLaserHead" in rob2
    assert "PROC SetLaserPower(" in rob2
    assert "SetLaserPower FALSE;" in rob2

    if wobj_mode == "coordinated_moving":
        assert 'PERS wobjdata wobj_part_rob1 := [FALSE, FALSE, "ROB_1"' in rob2
        assert r"\WObj:=wobj_part_rob1" in rob2
    else:
        assert r"\WObj:=wobj0" in rob2
        assert "wobj_part_rob1" not in rob2

    on1 = len(_SYNC_ON_RE.findall(rob1))
    off1 = len(_SYNC_OFF_RE.findall(rob1))
    on2 = len(_SYNC_ON_RE.findall(rob2))
    off2 = len(_SYNC_OFF_RE.findall(rob2))
    assert on1 >= 1 and on1 == off1 == on2 == off2

    ids1 = _extract_ids(rob1)
    ids2 = _extract_ids(rob2)
    assert len(ids1) > 0
    assert ids1 == ids2
    assert ids1 == sorted(set(ids1))
    assert all(i > 0 for i in ids1)
    assert bundle.sync_count == len(ids1)

    ts1 = _extract_times(rob1)
    ts2 = _extract_times(rob2)
    if timing_mode == "time_t":
        assert len(ts1) == len(ids1)
        assert ts1 == pytest.approx(ts2, abs=1e-9)
        assert all(dt >= 0.02 - 1e-9 for dt in ts1)
    else:
        assert len(ts1) == 0
        assert len(ts2) == 0
        assert "CONST speeddata v_" in rob1
        assert "CONST speeddata v_" in rob2

    verify_rapid_bundle(bundle)


def test_single_case_and_batch_rapid_sync_integrity() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)

    asset2 = build_builtin_weldment("case2_oblique_saddle45")
    spec2 = asset2.seam_specs[0]
    loops2 = extract_seam_from_dual_mesh(
        asset2.part_meshes[spec2["part_a"]],
        asset2.part_meshes[spec2["part_b"]],
        closed_hint=spec2["closed"],
    )
    pts2, nrms2, dihs2 = loops2[0]
    seam2 = build_seam_curve(pts2, nrms2, dihs2, closed=spec2["closed"], num_samples=48, seam_id=spec2["seam_id"])
    checker2 = DualArmCollisionChecker(cfg, chain, asset2)
    case2_segs = plan_weldment_full_cycle(
        asset2,
        [seam2],
        chain,
        checker2,
        method="ours",
    )
    case2_topps = solve_full_cycle_toppra(case2_segs, cfg)

    single = compile_multimove_rapid(
        case2_segs,
        case2_topps,
        cfg,
        case_id="case2_oblique_saddle45_ours",
        timing_mode="time_t",
        wobj_mode="coordinated_moving",
    )
    _assert_common_multimove_invariants(single, timing_mode="time_t", wobj_mode="coordinated_moving")
    assert len(single.segment_manifest) == len(case2_segs)
    for entry, topp in zip(single.segment_manifest, case2_topps, strict=True):
        assert entry["emitted_time_s"] == pytest.approx(max(topp.total_time_s, 0.02), abs=5e-3)

    single_speed = compile_multimove_rapid(
        case2_segs,
        case2_topps,
        cfg,
        case_id="case2_oblique_saddle45_ours",
        timing_mode="speeddata",
        wobj_mode="world_sync",
    )
    _assert_common_multimove_invariants(single_speed, timing_mode="speeddata", wobj_mode="world_sync")

    batch_cases: dict[str, tuple[list[DualTrajectory], list[ToppResult]]] = {}
    for idx, cid in enumerate(BUILTIN_CASE_IDS):
        if cid == "case2_oblique_saddle45":
            batch_cases[f"{cid}_ours"] = (case2_segs, case2_topps)
        else:
            batch_cases[f"{cid}_ours"] = _make_synthetic_cycle(chain, seam_id="seam_0", offset_rad=0.02 * idx)
        batch_cases[f"{cid}_b3"] = _make_synthetic_cycle(chain, seam_id="seam_0", offset_rad=-0.02 * (idx + 1))

    batch = compile_batch_timing_rapid(batch_cases, cfg, timing_mode="time_t", wobj_mode="coordinated_moving")
    _assert_common_multimove_invariants(batch, timing_mode="time_t", wobj_mode="coordinated_moving")
    for case_id in batch_cases:
        assert f"DUALWELD_TIMING|{case_id}|TOTAL|cycle|" in batch.rob1_module
    assert len(batch.segment_manifest) == sum(len(v[0]) for v in batch_cases.values())


def test_review_focus_5_duplicate_point_filtering_and_zone_clamping() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)

    q1_hold = np.deg2rad([0.0, 20.0, -15.0, 0.0, 45.0, 0.0])
    q2_start = np.deg2rad([0.0, 15.0, -10.0, 0.0, 50.0, 0.0])
    t2_start = chain.rob2.fk_tcp(q2_start, cfg.laser_head)

    def _ik_q2_shifted(dx_mm: float, dy_mm: float, ref_q: np.ndarray) -> np.ndarray:
        target = t2_start.copy()
        target[0, 3] += dx_mm
        target[1, 3] += dy_mm
        sols = [s for s in chain.rob2.solve_ik_8branch(target, cfg.laser_head, ref_q=ref_q) if s.in_limits]
        assert sols, f"No valid IK for shift ({dx_mm}, {dy_mm}) mm"
        return min(sols, key=lambda s: float(np.linalg.norm(s.q_rad - ref_q))).q_rad

    # Build a path with < 0.2 mm / < 0.05 deg duplicate points and a real 0.80 mm short segment.
    q2_dup = _ik_q2_shifted(0.05, 0.0, q2_start)
    q2_tiny = _ik_q2_shifted(0.80, 0.0, q2_dup)
    q2_p3 = _ik_q2_shifted(8.80, 0.0, q2_tiny)
    q2_p4 = _ik_q2_shifted(16.80, 2.0, q2_p3)
    q2_dup_end = _ik_q2_shifted(16.85, 2.0, q2_p4)

    q_waypoints = np.vstack([
        np.concatenate([q1_hold, q2_start]),
        np.concatenate([q1_hold, q2_dup]),
        np.concatenate([q1_hold, q2_tiny]),
        np.concatenate([q1_hold, q2_p3]),
        np.concatenate([q1_hold, q2_p4]),
        np.concatenate([q1_hold, q2_dup_end]),
    ])
    # Ensure duplicate joint deltas are strictly below 0.05 deg.
    assert float(np.max(np.abs(np.rad2deg(q_waypoints[1] - q_waypoints[0])))) < 0.05
    assert float(np.max(np.abs(np.rad2deg(q_waypoints[5] - q_waypoints[4])))) < 0.05

    s_grid = np.array([0.0, 0.05, 0.15, 0.55, 0.95, 1.0], dtype=np.float64)
    # Include a tiny dt = 0.008 s on the duplicate edge to verify time summing & dt >= 0.02 s.
    t_grid = np.array([0.0, 0.008, 0.050, 0.130, 0.210, 0.220], dtype=np.float64)
    zeros_1d = np.zeros_like(s_grid)
    zeros_2d = np.zeros_like(q_waypoints)

    seg = DualTrajectory(
        segment_type="approach",
        seam_id="seam_tiny",
        s_grid=s_grid,
        q_traj_rad=q_waypoints,
        conf1=chain.rob1.compute_confdata(q1_hold, 0).as_tuple(),
        conf2=chain.rob2.compute_confdata(q2_start, 0).as_tuple(),
    )
    topp = ToppResult(
        segment_type="approach",
        seam_id="seam_tiny",
        s_grid=s_grid,
        t_grid=t_grid,
        s_dot=zeros_1d,
        s_ddot=zeros_1d,
        q_vel_rad_s=zeros_2d,
        q_acc_rad_s2=zeros_2d,
        rel_tcp_speed_mm_s=zeros_1d,
        bottleneck_labels=["ROB2_J1_Vel"] * len(s_grid),
        const_speed_retention_pct=0.0,
        total_time_s=float(t_grid[-1]),
    )

    bundle = compile_multimove_rapid([seg], [topp], cfg, case_id="tiny_zone_test")
    entry = bundle.segment_manifest[0]
    assert entry["duplicates_filtered"] >= 2
    assert entry["emitted_time_s"] == pytest.approx(float(t_grid[-1]), abs=1e-3)
    assert entry["min_seg_mm"] == pytest.approx(0.80, abs=0.05)

    max_allowed_zone = min(cfg.process.zone_radius_mm, 0.5, 0.35 * entry["min_seg_mm"])
    for mod in (bundle.rob1_module, bundle.rob2_module):
        zones = _extract_zone_tcp_and_ori(mod)
        assert zones, "Expected at least one custom continuous zonedata constant"
        for r_tcp, r_ori in zones.values():
            assert 0.0 < r_tcp <= max_allowed_zone + 1e-9
            assert r_tcp <= r_ori <= 0.45 * entry["min_seg_mm"] + 1e-9
            assert r_ori <= 0.5 * entry["min_seg_mm"]
        assert "fine, t" in mod

    # Direct check on tight 1.0 mm segment: 1.5 * 0.35 = 0.525 > 0.500 must be capped to 0.450.
    from dualweld_opt.rapid.emitter import _fmt_zonedata

    tight_zone_decl = _fmt_zonedata("z_tight", 0.350, 1.000)
    tight_zones = _extract_zone_tcp_and_ori(tight_zone_decl)
    assert tight_zones["z_tight"] == pytest.approx((0.35, 0.45), abs=1e-9)

    ts1 = _extract_times(bundle.rob1_module)
    assert all(dt >= 0.02 - 1e-9 for dt in ts1)
    assert sum(ts1) == pytest.approx(float(t_grid[-1]), abs=2e-3)

    # Degenerate zero-motion segment must never emit zero or negative \T.
    seg_zero = DualTrajectory(
        segment_type="retract",
        seam_id="seam_zero",
        s_grid=np.array([0.0, 1.0]),
        q_traj_rad=np.vstack([np.concatenate([q1_hold, q2_start]), np.concatenate([q1_hold, q2_start])]),
    )
    topp_zero = ToppResult(
        segment_type="retract",
        seam_id="seam_zero",
        s_grid=np.array([0.0, 1.0]),
        t_grid=np.array([0.0, 0.0]),
        s_dot=np.zeros(2),
        s_ddot=np.zeros(2),
        q_vel_rad_s=np.zeros((2, 12)),
        q_acc_rad_s2=np.zeros((2, 12)),
        rel_tcp_speed_mm_s=np.zeros(2),
        bottleneck_labels=["ROB1_J1_Vel", "ROB1_J1_Vel"],
        const_speed_retention_pct=0.0,
        total_time_s=0.0,
    )
    zero_bundle = compile_multimove_rapid([seg_zero], [topp_zero], cfg, case_id="zero_motion")
    assert all(dt >= 0.02 - 1e-9 for dt in _extract_times(zero_bundle.rob1_module))

    # Mismatch and invalid-argument ValueError checks.
    with pytest.raises(ValueError, match="length"):
        compile_multimove_rapid([seg, seg_zero], [topp], cfg, case_id="bad_len")
    with pytest.raises(ValueError, match="segment_type"):
        bad_topp = topp.model_copy(update={"segment_type": "weld"})
        compile_multimove_rapid([seg], [bad_topp], cfg, case_id="bad_type")
    with pytest.raises(ValueError, match="seam_id"):
        bad_topp = topp.model_copy(update={"seam_id": "other_seam"})
        compile_multimove_rapid([seg], [bad_topp], cfg, case_id="bad_seam")
    with pytest.raises(ValueError, match="timing_mode"):
        compile_multimove_rapid([seg], [topp], cfg, case_id="bad_timing", timing_mode="invalid")
    with pytest.raises(ValueError, match="wobj_mode"):
        compile_multimove_rapid([seg], [topp], cfg, case_id="bad_wobj", wobj_mode="invalid")
    with pytest.raises(ValueError, match="empty"):
        compile_multimove_rapid([], [], cfg, case_id="empty")
    with pytest.raises(ValueError, match="empty"):
        compile_batch_timing_rapid({}, cfg)

    # Tampered \ID mismatch and non-positive \T must be rejected by built-in verifier.
    tampered_id = RapidBundle(
        rob1_module=bundle.rob1_module,
        rob2_module=bundle.rob2_module.replace(r"\ID:=10", r"\ID:=99", 1),
        sync_count=bundle.sync_count,
        segment_manifest=bundle.segment_manifest,
    )
    with pytest.raises(ValueError, match="ID"):
        verify_rapid_bundle(tampered_id)

    tampered_t = RapidBundle(
        rob1_module=re.sub(r"\\T:=[0-9.]+", r"\\T:=0.0000", bundle.rob1_module, count=1),
        rob2_module=re.sub(r"\\T:=[0-9.]+", r"\\T:=0.0000", bundle.rob2_module, count=1),
        sync_count=bundle.sync_count,
        segment_manifest=bundle.segment_manifest,
    )
    with pytest.raises(ValueError, match=r"\\T"):
        verify_rapid_bundle(tampered_t)


def test_calibration_generator_and_vc_log_parser(tmp_path: Path) -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)

    cal_bundle, ref = generate_fk_calibration_rapid(cfg, num_points=20, seed=7)
    assert ref["num_points"] == 20
    assert len(ref["rob1"]["points"]) == 20
    assert len(ref["rob2"]["points"]) == 20
    assert "CalcRobT(" in cal_bundle.rob1_module
    assert "CalcRobT(" in cal_bundle.rob2_module
    assert "PROC RunDynAccProbe()" in cal_bundle.rob1_module
    assert "PROC RunDynAccProbe()" in cal_bundle.rob2_module
    assert "DUALWELD_DYN|ROB1|" in cal_bundle.rob1_module
    assert "DUALWELD_DYN|ROB2|" in cal_bundle.rob2_module
    assert "DUALWELD_CAL|ROB1|" in cal_bundle.rob1_module
    assert "DUALWELD_CAL|ROB2|" in cal_bundle.rob2_module
    assert cal_bundle.rob1_module.count("|POS|") == 20
    assert cal_bundle.rob1_module.count("|ORI|") == 20
    assert cal_bundle.rob2_module.count("|POS|") == 20
    assert cal_bundle.rob2_module.count("|ORI|") == 20

    # Cross-check expected reference FK against robot base (wobj0) transforms.
    t_w_b1 = make_tf(rot_z(math.radians(cfg.base1.rz_deg)), np.asarray(cfg.base1.pos_mm))
    t_w_b2 = make_tf(rot_z(math.radians(cfg.base2.rz_deg)), np.asarray(cfg.base2.pos_mm))
    for pt in ref["rob1"]["points"]:
        t_b1 = inv_tf(t_w_b1) @ chain.rob1.fk_tcp(np.deg2rad(pt["q_deg"]), cfg.gripper)
        assert pt["pos_mm"] == pytest.approx(t_b1[:3, 3].tolist(), abs=1e-6)
    for pt in ref["rob2"]["points"]:
        t_b2 = inv_tf(t_w_b2) @ chain.rob2.fk_tcp(np.deg2rad(pt["q_deg"]), cfg.laser_head)
        assert pt["pos_mm"] == pytest.approx(t_b2[:3, 3].tolist(), abs=1e-6)

    # Export station manifest and verify STLs, RAPID modules, and JSON structure.
    asset = build_builtin_weldment("case2_oblique_saddle45")
    manifest_path = export_station_manifest(asset, cfg, tmp_path / "station", rapid_bundle=cal_bundle)
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["case_id"] == "case2_oblique_saddle45"
    assert manifest["robots"]["T_ROB1"]["name"] == cfg.rob1.name
    assert manifest["robots"]["T_ROB2"]["name"] == cfg.rob2.name
    wz = manifest["world_zones"]
    assert wz["mode"] == "temporary_runtime"
    assert wz["shape"] == "box_outside_lim_sup"
    assert set(wz["world_bounds_mm"].keys()) == {"x", "y", "z"}
    assert len(wz["T_ROB1_base_bounds_mm"]["low"]) == 3
    assert len(wz["T_ROB1_base_bounds_mm"]["high"]) == 3
    assert len(wz["T_ROB2_base_bounds_mm"]["low"]) == 3
    assert len(wz["T_ROB2_base_bounds_mm"]["high"]) == 3
    assert "POWER_ON" in wz["power_on_note"]
    assert len(manifest["meshes"]) == len(asset.part_names)
    for rel_mesh in manifest["meshes"].values():
        mesh_file = manifest_path.parent / rel_mesh
        assert mesh_file.is_file() and mesh_file.stat().st_size > 0
    for task_key in ("T_ROB1", "T_ROB2"):
        rapid_file = manifest_path.parent / manifest["rapid_modules"][task_key]
        assert rapid_file.is_file() and "MODULE Module1" in rapid_file.read_text(encoding="utf-8")

    # Parse simulated OmniCore OutputWindow/EventLog with timestamps, task prefixes, and noise.
    simulated_log = "\r\n".join([
        "2026-12-25 14:01:02.104 [Info] Controller restarted",
        "2026-12-25 14:01:05.221 [T_ROB1] DUALWELD_TIMING|case2_ours|0|approach|0.8421",
        "2026-12-25 14:01:05.225 [T_ROB2] DUALWELD_TIMING|case2_ours|0|approach|0.8415",
        "2026-12-25 14:01:09.100 [T_ROB1] TPWrite: DUALWELD_TIMING|case2_ours|1|weld|3.1542",
        "2026-12-25 14:01:10.002 [T_ROB1] DUALWELD_TIMING|case2_ours|2|retract|0.7120",
        "2026-12-25 14:01:10.010 [T_ROB1] DUALWELD_TIMING|case2_ours|TOTAL|cycle|4.7083",
        "10042;T_ROB1;DUALWELD_TIMING|case2_b3|0|approach|1.2500",
        "10043;T_ROB1;DUALWELD_TIMING|case2_b3|TOTAL|cycle|6.8810",
        "2026-12-25 14:01:11.000 [T_ROB1] DUALWELD_CAL|ROB1|0|POS|812.345|-12.500|1024.875",
        "2026-12-25 14:01:11.001 [T_ROB1] DUALWELD_CAL|ROB1|0|ORI|0.923880|0.000000|0.382683|0.000000",
        "2026-12-25 14:01:11.050 [T_ROB2] DUALWELD_CAL|ROB2|1|650.100|20.200|910.300|0.707107|0.0|0.707107|0.0",
        "2026-12-25 14:01:12.000 [T_ROB1] DUALWELD_DYN|ROB1|J1|0.4120",
        "2026-12-25 14:01:12.500 [T_ROB2] DUALWELD_DYN|ROB2|J2|0.2980",
    ])

    parsed = parse_vc_timing_log(simulated_log)
    assert set(parsed.keys()) == {"case2_ours", "case2_b3"}
    assert parsed["case2_ours"]["seg_0_approach"] == pytest.approx(0.8421)
    assert parsed["case2_ours"]["seg_1_weld"] == pytest.approx(3.1542)
    assert parsed["case2_ours"]["seg_2_retract"] == pytest.approx(0.7120)
    assert parsed["case2_ours"]["total_s"] == pytest.approx(4.7083)
    assert parsed["case2_b3"]["seg_0_approach"] == pytest.approx(1.2500)
    assert parsed["case2_b3"]["total_s"] == pytest.approx(6.8810)

    cal_parsed = parse_vc_calibration_log(simulated_log)
    assert cal_parsed["rob1"][0]["pos_mm"] == pytest.approx([812.345, -12.5, 1024.875])
    assert cal_parsed["rob1"][0]["quat_wxyz"] == pytest.approx([0.92388, 0.0, 0.382683, 0.0])
    assert cal_parsed["rob2"][1]["pos_mm"] == pytest.approx([650.1, 20.2, 910.3])
    assert cal_parsed["rob2"][1]["quat_wxyz"] == pytest.approx([0.707107, 0.0, 0.707107, 0.0])
    assert cal_parsed["dyn_probe"]["rob1"]["J1"] == pytest.approx(0.4120)
    assert cal_parsed["dyn_probe"]["rob2"]["J2"] == pytest.approx(0.2980)


def test_calibration_dyn_probe_collision_free_and_serialized() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment("case2_oblique_saddle45")
    checker = DualArmCollisionChecker(cfg, chain, asset)

    cal_bundle, ref = generate_fk_calibration_rapid(cfg, num_points=20, seed=7)
    dyn = ref["dyn_probe"]
    assert dyn["serialized"] is True

    q1_base = np.deg2rad(dyn["rob1_base_q_deg"])
    q2_base = np.deg2rad(dyn["rob2_base_q_deg"])
    step_rad = math.radians(float(dyn["step_deg"]))

    # Verify base pose and every single joint step pose (plus interpolated sweep) while partner is parked.
    rep_base = checker.check_state(q1_base, q2_base)
    assert rep_base.min_clearance_mm > 50.0, f"Base pose clearance too low: {rep_base}"

    for j_idx in range(6):
        q1_step = q1_base.copy()
        q1_step[j_idx] += step_rad
        rep_r1 = checker.check_state(q1_step, q2_base)
        assert rep_r1.min_clearance_mm > 50.0, f"ROB1 J{j_idx + 1} step clearance too low: {rep_r1}"
        sweep_r1 = checker.verify_trajectory_clearance(
            np.vstack([np.concatenate([q1_base, q2_base]), np.concatenate([q1_step, q2_base])])
        )
        assert sweep_r1.min_clearance_mm > 50.0, f"ROB1 J{j_idx + 1} sweep clearance too low: {sweep_r1}"

        q2_step = q2_base.copy()
        q2_step[j_idx] += step_rad
        rep_r2 = checker.check_state(q1_base, q2_step)
        assert rep_r2.min_clearance_mm > 50.0, f"ROB2 J{j_idx + 1} step clearance too low: {rep_r2}"
        sweep_r2 = checker.verify_trajectory_clearance(
            np.vstack([np.concatenate([q1_base, q2_base]), np.concatenate([q1_base, q2_step])])
        )
        assert sweep_r2.min_clearance_mm > 50.0, f"ROB2 J{j_idx + 1} sweep clearance too low: {sweep_r2}"

    # Verify WaitSyncTask serialization order: ROB_1 probes execute strictly between r1_beg and r1_end,
    # while ROB_2 waits parked and executes strictly between r1_end and r2_end.
    r1_mod = cal_bundle.rob1_module
    r2_mod = cal_bundle.rob2_module
    assert _SYNC_CALL_RE.findall(r1_mod) == _SYNC_CALL_RE.findall(r2_mod)
    r1_idents = [ident for _, ident in _SYNC_CALL_RE.findall(r1_mod)]
    assert r1_idents == [
        "sync_dyn_r1_beg",
        "sync_dyn_r1_end",
        "sync_dyn_r2_end",
        "sync_cal_start",
        "sync_cal_end",
    ]
    assert (
        r1_mod.index("WaitSyncTask sync_cal_start")
        < r1_mod.index("RunFkCalibration;")
        < r1_mod.index("WaitSyncTask sync_cal_end")
        < r1_mod.index("RunDynAccProbe;")
    )
    assert (
        r1_mod.index("WaitSyncTask sync_dyn_r1_beg")
        < r1_mod.index("DUALWELD_DYN|ROB1|J1|")
        < r1_mod.index("DUALWELD_DYN|ROB1|J6|")
        < r1_mod.index("WaitSyncTask sync_dyn_r1_end")
        < r1_mod.index("WaitSyncTask sync_dyn_r2_end")
    )
    assert (
        r2_mod.index("WaitSyncTask sync_dyn_r1_beg")
        < r2_mod.index("WaitSyncTask sync_dyn_r1_end")
        < r2_mod.index("DUALWELD_DYN|ROB2|J1|")
        < r2_mod.index("DUALWELD_DYN|ROB2|J6|")
        < r2_mod.index("WaitSyncTask sync_dyn_r2_end")
    )


def test_verifier_rejects_unsafe_error_handlers_and_reused_syncidents() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    segs, topps = _make_synthetic_cycle(chain, seam_id="seam_err", n_weld=10)
    bundle = compile_multimove_rapid(segs, topps, cfg, case_id="err_guard_case")

    # Raw MoveL inside ERROR without StorePath must fail (ABB Error 41739).
    bad_movel = bundle.rob1_module.replace(
        "        StopMove;\n",
        "        MoveL RelTool(CRobT(\\Tool:=tGripper\\WObj:=wobj0),0,0,-40), v100, fine, tGripper\\WObj:=wobj0;\n",
        1,
    )
    with pytest.raises(ValueError, match="StorePath"):
        verify_rapid_bundle(
            RapidBundle(bad_movel, bundle.rob2_module, bundle.sync_count, bundle.segment_manifest)
        )

    # Guarded StorePath -> MoveL -> RestoPath passes, while a follow-up MoveL after RestoPath fails.
    good_guarded = bundle.rob1_module.replace(
        "        StopMove;\n",
        "        StorePath;\n"
        "        MoveL RelTool(CRobT(\\Tool:=tGripper\\WObj:=wobj0),0,0,-40), v100, fine, tGripper\\WObj:=wobj0;\n"
        "        RestoPath;\n"
        "        StopMove;\n",
        1,
    )
    verify_rapid_bundle(
        RapidBundle(good_guarded, bundle.rob2_module, bundle.sync_count, bundle.segment_manifest)
    )
    bad_after_resto = good_guarded.replace(
        "        RestoPath;\n",
        "        RestoPath;\n"
        "        MoveL RelTool(CRobT(\\Tool:=tGripper\\WObj:=wobj0),0,0,-40), v100, fine, tGripper\\WObj:=wobj0;\n",
        1,
    )
    with pytest.raises(ValueError, match="StorePath"):
        verify_rapid_bundle(
            RapidBundle(bad_after_resto, bundle.rob2_module, bundle.sync_count, bundle.segment_manifest)
        )

    # TRYNEXT inside MultiMove main() ERROR handler must fail.
    bad_trynext = bundle.rob1_module.replace(
        "        Stop \\AllMoveTasks;\n    ENDPROC\nENDMODULE",
        "        TRYNEXT;\n    ENDPROC\nENDMODULE",
        1,
    )
    with pytest.raises(ValueError, match="TRYNEXT"):
        verify_rapid_bundle(
            RapidBundle(bad_trynext, bundle.rob2_module, bundle.sync_count, bundle.segment_manifest)
        )

    # Disabling WorldZones omits all WZ* symbols while preserving HOME file logging and sync integrity.
    no_wz = compile_multimove_rapid(
        segs,
        topps,
        cfg,
        case_id="no_wz_case",
        enable_world_zones=False,
        task_frame=cfg.base2,
    )
    for mod in (no_wz.rob1_module, no_wz.rob2_module):
        assert "WZBoxDef" not in mod
        assert "WZLimSup" not in mod
        assert "WZFree" not in mod
        assert 'Open "HOME:"' in mod
        assert "Write fLog," in mod
    # Verify task_frame=cfg.base2 maps ROB_1 wobj0 targets by Rz(180) + [1700, 0, 0] while keeping ROB_2 wobj_part_rob1 invariant.
    rt_re = re.compile(r"CONST robtarget p1_00001 := \[\[([^,]+),([^,]+),([^,]+)\]")
    m_base = rt_re.search(bundle.rob1_module)
    m_tf2 = rt_re.search(no_wz.rob1_module)
    assert m_base is not None and m_tf2 is not None
    p_b = [float(m_base.group(i)) for i in (1, 2, 3)]
    p_t = [float(m_tf2.group(i)) for i in (1, 2, 3)]
    assert p_t[0] == pytest.approx(1700.0 - p_b[0], abs=2e-3)
    assert p_t[1] == pytest.approx(-p_b[1], abs=2e-3)
    assert p_t[2] == pytest.approx(p_b[2], abs=2e-3)
    p2_re = re.compile(r"CONST robtarget p2_00001 := ([^;]+);")
    assert p2_re.search(bundle.rob2_module).group(1) == p2_re.search(no_wz.rob2_module).group(1)
    verify_rapid_bundle(no_wz)

    # Reused syncident across distinct sync points must fail.
    reused_r1 = bundle.rob1_module.replace("sync_st_c0_s1", "sync_st_c0_s0")
    reused_r2 = bundle.rob2_module.replace("sync_st_c0_s1", "sync_st_c0_s0")
    with pytest.raises(ValueError, match="syncident"):
        verify_rapid_bundle(RapidBundle(reused_r1, reused_r2, bundle.sync_count, bundle.segment_manifest))

    # Cross-task mismatched syncident must fail.
    mismatch_r2 = bundle.rob2_module.replace("sync_st_c0_s0", "sync_st_c0_x0")
    with pytest.raises(ValueError, match="syncident"):
        verify_rapid_bundle(
            RapidBundle(bundle.rob1_module, mismatch_r2, bundle.sync_count, bundle.segment_manifest)
        )


def test_curved_decimation_respects_geometric_bounds() -> None:
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)

    n_pts = 41
    s_grid = np.linspace(0.0, 1.0, n_pts)
    # Dense 0.005 s timestamps force Step 4 lookahead decimation on a sharply curved path.
    t_grid = np.linspace(0.0, 0.005 * (n_pts - 1), n_pts)
    q1_base = np.deg2rad([0.0, 10.0, -15.0, 0.0, 45.0, 0.0])
    q2_base = np.deg2rad([0.0, 10.0, -10.0, 0.0, 45.0, 0.0])
    q_traj = np.empty((n_pts, 12), dtype=np.float64)
    for i, u in enumerate(s_grid):
        ang = 2.0 * math.pi * u
        q_traj[i, :6] = q1_base + np.deg2rad([
            18.0 * math.sin(ang),
            10.0 * math.cos(ang),
            8.0 * math.sin(2.0 * ang),
            0.0,
            6.0 * math.cos(ang),
            0.0,
        ])
        q_traj[i, 6:] = q2_base + np.deg2rad([
            -16.0 * math.sin(ang),
            12.0 * math.cos(ang),
            -9.0 * math.sin(2.0 * ang),
            0.0,
            5.0 * math.sin(ang),
            0.0,
        ])

    zeros_1d = np.zeros_like(s_grid)
    zeros_2d = np.zeros_like(q_traj)
    c1 = chain.rob1.compute_confdata(q_traj[0, :6], 0).as_tuple()
    c2 = chain.rob2.compute_confdata(q_traj[0, 6:], 0).as_tuple()

    seg_unwind = DualTrajectory(
        segment_type="unwind",
        seam_id="seam_curve",
        s_grid=s_grid,
        q_traj_rad=q_traj,
        conf1=c1,
        conf2=c2,
    )
    topp_unwind = ToppResult(
        segment_type="unwind",
        seam_id="seam_curve",
        s_grid=s_grid,
        t_grid=t_grid,
        s_dot=zeros_1d,
        s_ddot=zeros_1d,
        q_vel_rad_s=zeros_2d,
        q_acc_rad_s2=zeros_2d,
        rel_tcp_speed_mm_s=zeros_1d,
        bottleneck_labels=["ROB1_J1_Vel"] * n_pts,
        const_speed_retention_pct=0.0,
        total_time_s=float(t_grid[-1]),
    )

    unwind_bundle = compile_multimove_rapid([seg_unwind], [topp_unwind], cfg, case_id="curved_unwind")
    u_entry = unwind_bundle.segment_manifest[0]
    assert u_entry["num_emitted_waypoints"] > 10
    assert 0.0 <= u_entry["max_decimation_chord_mm"] <= 5.0 + 1e-9
    assert 0.0 <= u_entry["max_decimation_joint_deg"] <= 4.0 + 1e-9
    assert all(dt >= 0.02 - 1e-9 for dt in _extract_times(unwind_bundle.rob1_module))

    seg_weld = seg_unwind.model_copy(update={"segment_type": "weld"})
    topp_weld = topp_unwind.model_copy(update={"segment_type": "weld"})
    weld_bundle = compile_multimove_rapid([seg_weld], [topp_weld], cfg, case_id="curved_weld")
    w_entry = weld_bundle.segment_manifest[0]
    assert w_entry["num_emitted_waypoints"] > 20
    assert 0.0 <= w_entry["max_decimation_chord_mm"] <= 0.05 + 1e-9
    assert 0.0 <= w_entry["max_decimation_joint_deg"] <= 1.0 + 1e-9
    assert all(dt >= 0.02 - 1e-9 for dt in _extract_times(weld_bundle.rob1_module))
