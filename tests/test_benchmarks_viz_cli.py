"""Tests for Task 9: 5x4 ablation benchmark suite, Plotly 3D HTML, Matplotlib paper plots, and CLI."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dualweld_opt.collision import DualArmCollisionChecker
from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    build_builtin_weldment,
    build_seam_curve,
    extract_seam_from_dual_mesh,
)
from dualweld_opt.kinematics import DualArmClosedChain
from dualweld_opt.models import BenchmarkMetrics
from dualweld_opt.planner import plan_weldment_full_cycle
from dualweld_opt.toppra import solve_full_cycle_toppra

ALL_METHODS = [
    "b0_single_arm",
    "b1_decoupled_gravity",
    "b2_local_clik",
    "b3_stage1_dp",
    "ours",
]

EXPECTED_FIG_STEMS = (
    "fig1_ablation_overview",
    "fig2_stage1_vs_stage2_smoothness",
    "fig3_coupled_toppra_bottleneck",
    "fig4_vc_timing_validation",
)


def _load_case2():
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
                num_samples=int(spec.get("num_samples", 120)),
                seam_id=spec["seam_id"],
            )
        )
    checker = DualArmCollisionChecker(cfg, chain, asset)
    return cfg, chain, asset, seams, checker


def test_benchmark_runner_and_paper_plots_end_to_end(tmp_path: Path) -> None:
    """Run subset benchmark on Case-2 x 5 methods + speed sweep and generate all 4 PNG/SVG figures."""
    from dualweld_opt.benchmarks import run_ablation_benchmark
    from dualweld_opt.viz import generate_paper_figures

    cfg = load_cell_config()
    bench_dir = tmp_path / "bench"
    summary = run_ablation_benchmark(
        cfg,
        bench_dir,
        cases=["case2_oblique_saddle45"],
        methods=ALL_METHODS,
        speed_sweep_mm_s=[80.0, 100.0, 120.0, 140.0],
    )

    summary_json = bench_dir / "benchmark_summary.json"
    csv_path = bench_dir / "ablation_table.csv"
    md_path = bench_dir / "ablation_table.md"
    assert summary_json.is_file() and summary_json.stat().st_size > 200
    assert csv_path.is_file() and csv_path.stat().st_size > 100
    assert md_path.is_file() and md_path.stat().st_size > 100

    parsed = json.loads(summary_json.read_text(encoding="utf-8"))
    assert len(parsed["rows"]) == 5
    for row in parsed["rows"]:
        m = BenchmarkMetrics.model_validate(row)
        assert m.case_id == "case2_oblique_saddle45"
        if not m.feasible:
            assert m.min_clearance_mm != 0.0 or m.max_gravity_dev_deg != 0.0

    ours_row = next(r for r in parsed["rows"] if r["method"] == "ours")
    b3_row = next(r for r in parsed["rows"] if r["method"] == "b3_stage1_dp")
    assert ours_row["feasible"] is True
    assert ours_row["collision_free"] is True
    assert ours_row["min_clearance_mm"] > 0.0
    assert ours_row["max_gravity_dev_deg"] <= cfg.process.max_gravity_dev_deg + 1e-4
    assert ours_row["min_sigma"] >= 0.03
    assert ours_row["rms_jerk_rad_s3"] < b3_row["rms_jerk_rad_s3"]
    assert "case2_oblique_saddle45" in parsed["b3_nominal_timing"]
    assert parsed["b3_nominal_timing"]["case2_oblique_saddle45"]["b3_nominal_time_s"] < b3_row["total_time_s"]
    assert len(parsed["speed_sweep"]) == 4
    assert len(summary["rows"]) == 5

    with csv_path.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 5

    md_text = md_path.read_text(encoding="utf-8")
    assert "工装算例" in md_text
    assert "规划方法" in md_text
    assert "ours" in md_text

    # 1) Offline mode (no VC timing JSON)
    fig_dir = tmp_path / "figs_offline"
    paths = generate_paper_figures(summary_json, fig_dir, vc_timing_json=None)
    assert len(paths) == 8
    for stem in EXPECTED_FIG_STEMS:
        png = fig_dir / f"{stem}.png"
        svg = fig_dir / f"{stem}.svg"
        assert png.is_file() and png.stat().st_size > 5_000
        assert svg.is_file() and svg.stat().st_size > 2_000

    # 2) Paired VC timing mode (with VC timing JSON)
    vc_json = tmp_path / "vc_timing.json"
    vc_json.write_text(
        json.dumps({"case2_oblique_saddle45": {"total_s": ours_row["total_time_s"] * 1.02}}),
        encoding="utf-8",
    )
    fig_vc_dir = tmp_path / "figs_vc"
    vc_paths = generate_paper_figures(summary_json, fig_vc_dir, vc_timing_json=vc_json)
    assert len(vc_paths) == 8
    assert (fig_vc_dir / "fig4_vc_timing_validation.png").stat().st_size > 5_000
    assert (fig_vc_dir / "fig4_vc_timing_validation.svg").stat().st_size > 2_000


def test_plotly_interactive_3d_html_generation(tmp_path: Path) -> None:
    """Generate standalone Plotly 3D dual-arm animation + 2x2 diagnostic HTML for Case-2."""
    from dualweld_opt.viz import export_interactive_3d_html

    cfg, chain, asset, seams, checker = _load_case2()
    segments = plan_weldment_full_cycle(asset, seams, chain, checker, method="ours", seed=42)
    topp_results = solve_full_cycle_toppra(segments, cfg)

    out_html = tmp_path / "case2_ours_3d.html"
    ret_path = export_interactive_3d_html(asset, segments, topp_results, chain, checker, out_html)
    assert ret_path == out_html
    assert out_html.is_file()

    size_bytes = out_html.stat().st_size
    assert 100_000 < size_bytes < 8 * 1024 * 1024

    def _has_text(blob: str, txt: str) -> bool:
        return (txt in blob) or (json.dumps(txt)[1:-1] in blob)

    html = out_html.read_text(encoding="utf-8")
    assert "ROB_1" in html
    assert "ROB_2" in html
    assert "sliders" in html
    assert _has_text(html, "播放") and _has_text(html, "暂停")
    assert _has_text(html, "12轴关节角")
    assert _has_text(html, "相对激光焊速")
    assert _has_text(html, "奇异")
    assert _has_text(html, "碰撞净空")
    assert "165" in html


def test_cli_entry_points(tmp_path: Path) -> None:
    """Verify dualweld-opt CLI --help, plan, and parse-vc-log subcommands end to end."""
    help_proc = subprocess.run(
        ["dualweld-opt", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if help_proc.returncode != 0:
        # Fallback to current Python interpreter's module entry if script PATH differs.
        help_proc = subprocess.run(
            [sys.executable, "-m", "dualweld_opt.cli", "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    assert help_proc.returncode == 0, help_proc.stderr
    for subcmd in ("plan", "bench", "viz", "export-rs", "parse-vc-log"):
        assert subcmd in help_proc.stdout

    plan_out = tmp_path / "cli_plan"
    plan_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dualweld_opt.cli",
            "plan",
            "--case",
            "case2_oblique_saddle45",
            "--method",
            "ours",
            "--speed",
            "120",
            "--out",
            str(plan_out),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert plan_proc.returncode == 0, plan_proc.stderr
    assert (plan_out / "station_manifest.json").is_file()
    assert (plan_out / "plan_summary.json").is_file()
    assert (plan_out / "rapid" / "T_ROB1" / "Module1.mod").is_file()
    assert (plan_out / "rapid" / "T_ROB2" / "Module1.mod").is_file()
    html_files = list(plan_out.glob("*.html"))
    assert len(html_files) == 1 and html_files[0].stat().st_size > 100_000

    # Test parse-vc-log subcommand for both timing and calibration logs.
    log_file = tmp_path / "vc_out.log"
    log_file.write_text(
        "DUALWELD_TIMING|case2_oblique_saddle45|0|approach|0.82\n"
        "DUALWELD_TIMING|case2_oblique_saddle45|1|weld|11.45\n"
        "DUALWELD_TIMING|case2_oblique_saddle45|TOTAL|cycle|13.21\n",
        encoding="utf-8",
    )
    parsed_json = tmp_path / "parsed_timing.json"
    parse_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "dualweld_opt.cli",
            "parse-vc-log",
            "--log",
            str(log_file),
            "--out",
            str(parsed_json),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert parse_proc.returncode == 0, parse_proc.stderr
    timing_data = json.loads(parsed_json.read_text(encoding="utf-8"))
    assert timing_data["case2_oblique_saddle45"]["total_s"] == pytest.approx(13.21)


def test_cli_empty_and_infeasible_trajectory_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import numpy as np

    import dualweld_opt.cli as cli_mod
    from dualweld_opt.models import DualTrajectory

    one_pt = DualTrajectory(
        segment_type="weld",
        seam_id="seam_0",
        s_grid=np.array([0.0], dtype=np.float64),
        q_traj_rad=np.zeros((1, 12), dtype=np.float64),
        feasible=False,
    )

    for label, fake_segs in (("empty", []), ("single_pt", [one_pt])):
        monkeypatch.setattr(cli_mod, "plan_weldment_full_cycle", lambda *a, _s=fake_segs, **kw: _s)

        rc_plan = cli_mod.main(
            ["plan", "--case", "case2_oblique_saddle45", "--out", str(tmp_path / f"plan_{label}")]
        )
        err_plan = capsys.readouterr().err
        assert rc_plan == 2
        assert "infeasible" in err_plan.lower() or "empty" in err_plan.lower()

        rc_viz = cli_mod.main(
            ["viz", "--case", "case2_oblique_saddle45", "--out", str(tmp_path / f"viz_{label}.html")]
        )
        err_viz = capsys.readouterr().err
        assert rc_viz == 2
        assert "infeasible" in err_viz.lower() or "empty" in err_viz.lower()


def test_cli_plan_uses_length_weighted_retention_pct(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import numpy as np

    import dualweld_opt.cli as cli_mod
    from dualweld_opt.models import DualTrajectory, ToppResult

    s_grid = np.array([0.0, 1.0], dtype=np.float64)
    q_traj = np.zeros((2, 12), dtype=np.float64)
    fake_seams = [
        SimpleNamespace(seam_id="seam_short", total_length_mm=100.0),
        SimpleNamespace(seam_id="seam_long", total_length_mm=300.0),
    ]
    fake_segs = [
        DualTrajectory(segment_type="weld", seam_id="seam_short", s_grid=s_grid, q_traj_rad=q_traj, feasible=True),
        DualTrajectory(segment_type="weld", seam_id="seam_long", s_grid=s_grid, q_traj_rad=q_traj, feasible=True),
    ]
    fake_topps = [
        ToppResult(
            segment_type="weld",
            seam_id="seam_short",
            s_grid=s_grid,
            t_grid=np.array([0.0, 1.0]),
            s_dot=np.zeros(2),
            s_ddot=np.zeros(2),
            q_vel_rad_s=np.zeros((2, 12)),
            q_acc_rad_s2=np.zeros((2, 12)),
            rel_tcp_speed_mm_s=np.full(2, 120.0),
            bottleneck_labels=["Laser_ConstSpeed", "Laser_ConstSpeed"],
            const_speed_retention_pct=100.0,
            total_time_s=1.0,
        ),
        ToppResult(
            segment_type="weld",
            seam_id="seam_long",
            s_grid=s_grid,
            t_grid=np.array([0.0, 3.0]),
            s_dot=np.zeros(2),
            s_ddot=np.zeros(2),
            q_vel_rad_s=np.zeros((2, 12)),
            q_acc_rad_s2=np.zeros((2, 12)),
            rel_tcp_speed_mm_s=np.full(2, 100.0),
            bottleneck_labels=["ROB1_J1_Vel", "ROB1_J1_Vel"],
            const_speed_retention_pct=20.0,
            total_time_s=3.0,
        ),
    ]
    fake_asset = SimpleNamespace(case_id="multi_seam_mock")
    fake_bundle = SimpleNamespace(sync_count=2)

    monkeypatch.setattr(cli_mod, "_load_weldment_and_seams", lambda *a, **kw: (fake_asset, fake_seams))
    monkeypatch.setattr(cli_mod, "DualArmCollisionChecker", lambda *a, **kw: object())
    monkeypatch.setattr(cli_mod, "plan_weldment_full_cycle", lambda *a, **kw: fake_segs)
    monkeypatch.setattr(cli_mod, "solve_full_cycle_toppra", lambda *a, **kw: fake_topps)
    monkeypatch.setattr(cli_mod, "compile_multimove_rapid", lambda *a, **kw: fake_bundle)
    monkeypatch.setattr(cli_mod, "export_station_manifest", lambda *a, out_dir=None, **kw: tmp_path / "m.json")
    monkeypatch.setattr(cli_mod, "export_interactive_3d_html", lambda *a, **kw: tmp_path / "v.html")

    out_dir = tmp_path / "weighted_plan"
    rc = cli_mod.main(["plan", "--case", "case2_oblique_saddle45", "--out", str(out_dir)])
    assert rc == 0
    summary = json.loads((out_dir / "plan_summary.json").read_text(encoding="utf-8"))
    # (100 * 100% + 300 * 20%) / 400 = 40.0%, NOT unweighted mean 60.0%.
    assert summary["const_speed_retention_pct"] == pytest.approx(40.0)


def test_prepare_display_mesh_decimates_dense_mesh() -> None:
    import numpy as np
    import trimesh

    from dualweld_opt.geometry import WeldmentAsset
    from dualweld_opt.viz.plotly_3d import _prepare_display_mesh

    dense = trimesh.creation.icosphere(subdivisions=5, radius=100.0)
    assert len(dense.faces) > 10_000
    orig_faces = int(len(dense.faces))
    asset = WeldmentAsset(
        case_id="dense_synthetic",
        mesh_combined=dense,
        part_meshes=[dense],
        part_names=["dense"],
        grasp_transform=np.eye(4, dtype=np.float64),
        seam_specs=[],
    )

    verts, faces = _prepare_display_mesh(asset)
    assert len(dense.faces) == orig_faces
    assert 0 < len(faces) <= 6000
    assert verts.ndim == 2 and verts.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert int(faces.min()) >= 0 and int(faces.max()) < len(verts)
    assert np.all(faces[:, 0] != faces[:, 1])
    assert np.all(faces[:, 1] != faces[:, 2])
    assert np.all(faces[:, 0] != faces[:, 2])
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    assert np.all(areas > 1e-12)
