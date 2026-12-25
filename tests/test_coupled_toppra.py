"""Unit and integration tests for Task 7: 12-DOF coupled TOPP-RA and bottleneck attribution."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from dualweld_opt.collision import DualArmCollisionChecker
from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    build_builtin_weldment,
    build_seam_curve,
    extract_seam_from_dual_mesh,
)
from dualweld_opt.kinematics import DualArmClosedChain
from dualweld_opt.models import DualTrajectory
from dualweld_opt.planner import plan_weldment_full_cycle
from dualweld_opt.toppra import solve_coupled_toppra, solve_full_cycle_toppra

VALID_BOTTLENECK_LABELS = frozenset(
    {"Laser_ConstSpeed"}
    | {f"ROB1_J{j}_{kind}" for j in range(1, 7) for kind in ("Vel", "Acc")}
    | {f"ROB2_J{j}_{kind}" for j in range(1, 7) for kind in ("Vel", "Acc")}
)


def _load_case2(num_samples: int = 120):
    cfg = load_cell_config()
    chain = DualArmClosedChain(cfg)
    asset = build_builtin_weldment("case2_oblique_saddle45")
    seams = []
    for spec in asset.seam_specs:
        loops = extract_seam_from_dual_mesh(
            asset.part_meshes[spec["part_a"]],
            asset.part_meshes[spec["part_b"]],
            closed_hint=spec["closed"],
        )
        pts, nrms, dihs = loops[0]
        seams.append(
            build_seam_curve(
                pts,
                nrms,
                dihs,
                closed=spec["closed"],
                num_samples=num_samples,
                seam_id=spec["seam_id"],
            )
        )
    checker = DualArmCollisionChecker(cfg, chain, asset)
    return cfg, chain, asset, seams, checker


def _limits_rad(cfg, conservative_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    v_max = np.deg2rad(
        np.asarray([*cfg.rob1.vel_limit_deg_s, *cfg.rob2.vel_limit_deg_s], dtype=np.float64)
    ) * conservative_scale
    a_max = np.deg2rad(
        np.asarray([*cfg.rob1.acc_limit_deg_s2, *cfg.rob2.acc_limit_deg_s2], dtype=np.float64)
    ) * conservative_scale
    return v_max, a_max


def _assert_topp_result_valid(
    res,
    cfg,
    *,
    expect_weld_speed_mm_s: float | None,
    conservative_scale: float = 1.0,
) -> None:
    v_max, a_max = _limits_rad(cfg, conservative_scale=conservative_scale)
    n = res.s_grid.shape[0]
    assert n >= 2
    assert res.t_grid.shape == (n,)
    assert res.s_dot.shape == (n,)
    assert res.s_ddot.shape == (n,)
    assert res.q_vel_rad_s.shape == (n, 12)
    assert res.q_acc_rad_s2.shape == (n, 12)
    assert res.rel_tcp_speed_mm_s.shape == (n,)
    assert len(res.bottleneck_labels) == n

    for arr in (
        res.s_grid,
        res.t_grid,
        res.s_dot,
        res.s_ddot,
        res.q_vel_rad_s,
        res.q_acc_rad_s2,
        res.rel_tcp_speed_mm_s,
    ):
        assert np.all(np.isfinite(arr))

    assert math.isfinite(res.total_time_s) and res.total_time_s > 0.0
    assert res.t_grid[0] == pytest.approx(0.0, abs=1e-12)
    assert res.t_grid[-1] == pytest.approx(res.total_time_s, rel=1e-9, abs=1e-9)
    assert np.all(np.diff(res.s_grid) > 0.0)
    assert np.all(np.diff(res.t_grid) > 0.0)
    assert np.all(res.s_dot >= 0.0)
    assert res.s_dot[0] == pytest.approx(0.0, abs=1e-9)
    assert res.s_dot[-1] == pytest.approx(0.0, abs=1e-9)

    assert np.all(np.abs(res.q_vel_rad_s) <= 1.005 * v_max[None, :])
    assert np.all(np.abs(res.q_acc_rad_s2) <= 1.02 * a_max[None, :])
    assert set(res.bottleneck_labels).issubset(VALID_BOTTLENECK_LABELS)

    if expect_weld_speed_mm_s is not None:
        assert np.all(res.rel_tcp_speed_mm_s <= 1.005 * expect_weld_speed_mm_s)
        assert 0.0 <= res.const_speed_retention_pct <= 100.0
        assert res.target_weld_speed_mm_s == pytest.approx(expect_weld_speed_mm_s)
    else:
        assert np.allclose(res.rel_tcp_speed_mm_s, 0.0)
        assert res.const_speed_retention_pct == 0.0
        assert res.target_weld_speed_mm_s is None
        assert "Laser_ConstSpeed" not in res.bottleneck_labels


@pytest.fixture(scope="module")
def case2_plans():
    cfg, chain, asset, seams, checker = _load_case2()
    ours_segs = plan_weldment_full_cycle(asset, seams, chain, checker, method="ours", seed=42)
    b3_segs = plan_weldment_full_cycle(asset, seams, chain, checker, method="b3_stage1_dp", seed=42)
    return cfg, ours_segs, b3_segs


def test_coupled_toppra_respects_all_12_vel_and_acc_bounds(case2_plans):
    """Case-2 at 120 mm/s respects all 12-axis vel/acc bounds, TCP cap, and strict time monotonicity."""
    cfg, ours_segs, _ = case2_plans
    weld_segs = [s for s in ours_segs if s.segment_type == "weld"]
    assert len(weld_segs) == 1
    weld_res = solve_coupled_toppra(weld_segs[0], cfg, weld_speed_mm_s=120.0)
    _assert_topp_result_valid(weld_res, cfg, expect_weld_speed_mm_s=120.0)

    # Full-cycle wrapper applies laser speed cap only to weld segments.
    cycle_res = solve_full_cycle_toppra(ours_segs, cfg, weld_speed_mm_s=120.0)
    assert len(cycle_res) == len(ours_segs)
    for seg, res in zip(ours_segs, cycle_res, strict=True):
        expected_cap = 120.0 if seg.segment_type == "weld" else None
        _assert_topp_result_valid(res, cfg, expect_weld_speed_mm_s=expected_cap)

    # Minimal 2-point straight approach segment resamples cleanly without failing.
    two_pt = DualTrajectory(
        segment_type="approach",
        seam_id="straight_2pt",
        s_grid=np.array([0.0, 1.0], dtype=np.float64),
        q_traj_rad=np.vstack(
            [
                np.zeros(12, dtype=np.float64),
                np.deg2rad(np.array([25.0, -15.0, 20.0, 30.0, -25.0, 45.0, -20.0, 10.0, -15.0, 0.0, 20.0, -30.0])),
            ]
        ),
    )
    two_pt_res = solve_coupled_toppra(two_pt, cfg)
    _assert_topp_result_valid(two_pt_res, cfg, expect_weld_speed_mm_s=None)
    assert two_pt_res.s_grid.shape[0] > 2


def test_oblique45_high_speed_triggers_real_rob1_bottleneck_switching(case2_plans):
    """At 120-140 mm/s, Case-2 activates genuine ROB1_J* bottlenecks and beats conservative B3 cycle time."""
    cfg, ours_segs, b3_segs = case2_plans
    ours_weld = next(s for s in ours_segs if s.segment_type == "weld")

    res_120 = solve_coupled_toppra(ours_weld, cfg, weld_speed_mm_s=120.0)
    res_140 = solve_coupled_toppra(ours_weld, cfg, weld_speed_mm_s=140.0)
    _assert_topp_result_valid(res_120, cfg, expect_weld_speed_mm_s=120.0)
    _assert_topp_result_valid(res_140, cfg, expect_weld_speed_mm_s=140.0)

    rob1_120 = sum(1 for lbl in res_120.bottleneck_labels if lbl.startswith("ROB1_J"))
    rob1_140 = sum(1 for lbl in res_140.bottleneck_labels if lbl.startswith("ROB1_J"))
    # Exclude pure start/end ramp samples to verify interior high-curvature ROB1 takeover.
    interior_140 = res_140.bottleneck_labels[10:-10]
    rob1_interior_140 = sum(1 for lbl in interior_140 if lbl.startswith("ROB1_J"))
    rob1_interior_120 = sum(1 for lbl in res_120.bottleneck_labels[10:-10] if lbl.startswith("ROB1_J"))

    assert rob1_120 > 0
    assert rob1_140 > 0
    assert max(rob1_interior_120, rob1_interior_140) >= 3
    assert set(res_140.bottleneck_labels) != {"Laser_ConstSpeed"}
    assert res_140.total_time_s < res_120.total_time_s

    # Compare full-cycle time: Ours (nominal limits, 120 mm/s) vs conservative B3 (0.6x scale).
    ours_cycle_t = sum(r.total_time_s for r in solve_full_cycle_toppra(ours_segs, cfg, weld_speed_mm_s=120.0))
    b3_cons_t = sum(r.total_time_s for r in solve_full_cycle_toppra(b3_segs, cfg, conservative_scale=0.6))
    assert ours_cycle_t < 0.75 * b3_cons_t


def test_review_focus_4_empty_acc_interval_handled_without_nan():
    """Review Focus #4: synthetic curvature spike where a_min(u_vel) > a_max(u_vel) is safely clipped."""
    cfg = load_cell_config()
    v_max, a_max = _limits_rad(cfg)

    s_grid = np.linspace(0.0, 1.0, 301, dtype=np.float64)
    q = np.zeros((s_grid.shape[0], 12), dtype=np.float64)
    # Strong opposing linear motion on J1/J2 paired with an extreme narrow Gaussian bump on J1
    # produces opposite-sign alpha_k = -q''_k / q'_k so a_min(u_vel) > a_max(u_vel) strictly!
    sigma = 0.012
    bump = 0.35 * np.exp(-0.5 * ((s_grid - 0.5) / sigma) ** 2)
    q[:, 0] = 1.6 * s_grid + bump
    q[:, 1] = -1.6 * s_grid + 0.05 * np.sin(2.0 * np.pi * s_grid)
    q[:, 5] = 2.0 * s_grid - 0.8 * bump
    q[:, 6] = 1.2 * s_grid + 0.4 * bump

    # Confirm the synthetic path genuinely induces an empty acceleration interval at u_vel!
    cs = CubicSpline(s_grid, q, bc_type="not-a-knot")
    qp = cs(s_grid, 1)
    qpp = cs(s_grid, 2)
    empty_count = 0
    u_vel_arr = np.min((v_max[None, :] / (np.abs(qp) + 1e-12)) ** 2, axis=1)
    for i in range(s_grid.shape[0]):
        a_lo = -math.inf
        a_hi = math.inf
        for k in range(12):
            if abs(qp[i, k]) > 1e-9:
                c = -qpp[i, k] * u_vel_arr[i] / qp[i, k]
                hw = a_max[k] / abs(qp[i, k])
                a_lo = max(a_lo, c - hw)
                a_hi = min(a_hi, c + hw)
        if a_lo > a_hi:
            empty_count += 1
    assert empty_count >= 3, f"Test path must trigger empty acc intervals, got {empty_count}"

    traj = DualTrajectory(
        segment_type="transition",
        seam_id="synthetic_spike_rf4",
        s_grid=s_grid,
        q_traj_rad=q,
    )
    res = solve_coupled_toppra(traj, cfg)
    _assert_topp_result_valid(res, cfg, expect_weld_speed_mm_s=None)

    # Confirm solver actually throttled u well below u_vel at the curvature spike center.
    mid = s_grid.shape[0] // 2
    assert res.s_dot[mid] ** 2 < 0.5 * u_vel_arr[mid]


def test_weld_segment_without_seam_points_raises():
    """Weld segments missing seam_points_part_mm must fail fast instead of dropping speed cap."""
    cfg = load_cell_config()
    traj = DualTrajectory(
        segment_type="weld",
        seam_id="missing_seam_pts",
        s_grid=np.array([0.0, 0.5, 1.0], dtype=np.float64),
        q_traj_rad=np.zeros((3, 12), dtype=np.float64),
        seam_points_part_mm=None,
    )
    with pytest.raises(ValueError, match="seam_points_part_mm"):
        solve_coupled_toppra(traj, cfg)
