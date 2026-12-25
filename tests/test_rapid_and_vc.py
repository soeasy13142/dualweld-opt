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
)
_SYNC_ON_RE = re.compile(r"\bSyncMoveOn\b")
_SYNC_OFF_RE = re.compile(r"\bSyncMoveOff\b")


def _extract_ids(mod: str) -> list[int]:
    return [int(m) for m in _ID_RE.findall(mod)]


def _extract_times(mod: str) -> list[float]:
    return [float(m) for m in _T_RE.findall(mod)]


def _extract_zone_radii(mod: str) -> dict[str, float]:
    return {name: float(val) for name, val in _ZONE_DEF_RE.findall(mod)}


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
        assert "VAR syncident sync_start;" in mod, label
        assert "VAR syncident sync_end;" in mod, label
        assert "WaitSyncTask" in mod, label
        assert "AccSet 60, 60;" in mod, label
        assert "VAR wzstationary wz_shared;" in mod, label
        assert "VAR shapedata vol_shared;" in mod, label
        assert "WZBoxDef" in mod, label
        assert "WZLimSup" in mod, label
        assert "ClkReset" in mod, label
        assert "ClkStart" in mod, label
        assert "ClkStop" in mod, label
        assert "ClkRead(" in mod, label
        assert "DUALWELD_TIMING|" in mod, label
        assert "ERROR" in mod, label
        assert mod.isascii(), f"{label} contains non-ASCII characters"
        assert max(len(line) for line in mod.splitlines()) <= 160, f"{label} has overly long line"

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
        zones = _extract_zone_radii(mod)
        assert zones, "Expected at least one custom continuous zonedata constant"
        for radius in zones.values():
            assert 0.0 < radius <= max_allowed_zone + 1e-9
        assert "fine, t" in mod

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
