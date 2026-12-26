"""Command-line interface for DualWeld-Opt."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from dualweld_opt.benchmarks import (
    DEFAULT_METHODS,
    extract_weldment_seams,
    run_ablation_benchmark,
    weighted_retention_pct,
)
from dualweld_opt.collision import DualArmCollisionChecker
from dualweld_opt.config import load_cell_config
from dualweld_opt.geometry import (
    BUILTIN_CASE_IDS,
    WeldmentAsset,
    build_builtin_weldment,
    load_external_weldment,
)
from dualweld_opt.geometry.weldments import _make_grasp_transform
from dualweld_opt.kinematics import DualArmClosedChain
from dualweld_opt.models import BasePose, CellConfig, SeamCurve
from dualweld_opt.planner import VALID_METHODS, plan_weldment_full_cycle
from dualweld_opt.rapid import (
    VALID_TIMING_MODES,
    VALID_WOBJ_MODES,
    compile_batch_timing_rapid,
    compile_multimove_rapid,
    export_station_manifest,
    generate_fk_calibration_rapid,
    parse_vc_calibration_log,
    parse_vc_timing_log,
)
from dualweld_opt.toppra import solve_full_cycle_toppra
from dualweld_opt.viz import export_interactive_3d_html, generate_paper_figures


def _resolve_task_frame(task_frame_choice: str, cfg: CellConfig) -> BasePose | None:
    if task_frame_choice == "auto_base":
        return None
    if task_frame_choice == "rob1_base":
        return cfg.base1
    if task_frame_choice == "rob2_base":
        return cfg.base2
    if task_frame_choice == "world":
        return BasePose(pos_mm=(0.0, 0.0, 0.0), rz_deg=0.0)
    raise ValueError(f"Unsupported task_frame choice: {task_frame_choice!r}")


def _load_effective_config(config_path: Path | None, speed_mm_s: float | None) -> CellConfig:
    cfg = load_cell_config(config_path)
    if speed_mm_s is not None:
        proc = cfg.process.model_copy(update={"weld_speed_mm_s": float(speed_mm_s)})
        cfg = cfg.model_copy(update={"process": proc})
    return cfg


def _load_weldment_and_seams(
    case_id: str,
    stl_paths: list[Path] | None,
    guide_json: Path | None,
) -> tuple[WeldmentAsset, list[SeamCurve]]:
    if stl_paths:
        combined, seams = load_external_weldment(stl_paths, guide_json=guide_json)
        grasp_tf = _make_grasp_transform(combined)
        ext_id = stl_paths[0].stem
        asset = WeldmentAsset(
            case_id=ext_id,
            mesh_combined=combined,
            part_meshes=[combined],
            part_names=[ext_id],
            grasp_transform=grasp_tf,
            seam_specs=[],
        )
        return asset, seams

    asset = build_builtin_weldment(case_id)
    seams = extract_weldment_seams(asset)
    return asset, seams


def _cmd_plan(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args.config, args.speed)
    asset, seams = _load_weldment_and_seams(args.case, args.stl, args.guide)
    chain = DualArmClosedChain(cfg)
    checker = DualArmCollisionChecker(cfg, chain, asset)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    segments = plan_weldment_full_cycle(asset, seams, chain, checker, method=args.method, seed=42)
    if not segments or any(s.q_traj_rad.shape[0] < 2 for s in segments):
        print(
            f"[plan] Error: planning failed or produced infeasible/empty trajectory "
            f"for case={asset.case_id!r}, method={args.method!r}.",
            file=sys.stderr,
        )
        return 2
    topp_scale = 0.6 if args.method == "b3_stage1_dp" else 1.0
    topp_results = solve_full_cycle_toppra(segments, cfg, conservative_scale=topp_scale)

    rapid_bundle = compile_multimove_rapid(
        segments,
        topp_results,
        cfg,
        case_id=asset.case_id,
        timing_mode=args.timing_mode,
        wobj_mode=args.wobj_mode,
        enable_world_zones=not args.no_wz,
        task_frame=_resolve_task_frame(args.task_frame, cfg),
    )
    manifest_path = export_station_manifest(asset, cfg, out_dir, rapid_bundle=rapid_bundle)

    html_path = out_dir / f"{asset.case_id}_{args.method}_3d.html"
    export_interactive_3d_html(asset, segments, topp_results, chain, checker, html_path)

    weld_segs = [s for s in segments if s.segment_type == "weld"]
    weld_topps = [t for t in topp_results if t.segment_type == "weld"]
    summary: dict[str, Any] = {
        "case_id": asset.case_id,
        "method": args.method,
        "weld_speed_mm_s": float(cfg.process.weld_speed_mm_s),
        "feasible": bool(segments) and all(s.feasible for s in segments),
        "min_clearance_mm": float(min(s.min_clearance_mm for s in segments)),
        "max_gravity_dev_deg": float(max(s.max_gravity_dev_deg for s in weld_segs)) if weld_segs else 0.0,
        "max_pos_err_mm": float(max(s.max_pos_err_mm for s in weld_segs)) if weld_segs else 0.0,
        "max_ori_err_deg": float(max(s.max_ori_err_deg for s in weld_segs)) if weld_segs else 0.0,
        "min_sigma": float(min(s.min_sigma for s in segments)),
        "min_abs_q5_deg": float(min(s.min_abs_q5_deg for s in segments)),
        "const_speed_retention_pct": weighted_retention_pct(weld_topps, seams),
        "total_time_s": float(sum(t.total_time_s for t in topp_results)),
        "sync_count": rapid_bundle.sync_count,
        "station_manifest": str(manifest_path),
        "interactive_html": str(html_path),
    }
    summary_path = out_dir / "plan_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[plan] Exported manifest={manifest_path}, html={html_path}, total_time={summary['total_time_s']:.3f}s")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args.config, None)
    out_dir = Path(args.out)
    summary = run_ablation_benchmark(
        cfg,
        out_dir,
        cases=args.cases,
        methods=args.methods,
        speed_sweep_mm_s=args.speed_sweep,
    )
    figs = generate_paper_figures(
        out_dir / "benchmark_summary.json",
        out_dir,
        vc_timing_json=args.vc_timing,
    )
    print(
        f"[bench] Completed {len(summary['rows'])} benchmark runs and generated {len(figs)} figure files in {out_dir}"
    )
    return 0


def _cmd_viz(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args.config, args.speed)
    asset, seams = _load_weldment_and_seams(args.case, args.stl, args.guide)
    chain = DualArmClosedChain(cfg)
    checker = DualArmCollisionChecker(cfg, chain, asset)

    segments = plan_weldment_full_cycle(asset, seams, chain, checker, method=args.method, seed=42)
    if not segments or any(s.q_traj_rad.shape[0] < 2 for s in segments):
        print(
            f"[viz] Error: planning failed or produced infeasible/empty trajectory "
            f"for case={asset.case_id!r}, method={args.method!r}.",
            file=sys.stderr,
        )
        return 2
    topp_scale = 0.6 if args.method == "b3_stage1_dp" else 1.0
    topp_results = solve_full_cycle_toppra(segments, cfg, conservative_scale=topp_scale)

    out_target = Path(args.out)
    if out_target.suffix.lower() == ".html":
        html_path = out_target
    else:
        out_target.mkdir(parents=True, exist_ok=True)
        html_path = out_target / f"{asset.case_id}_{args.method}_3d.html"

    export_interactive_3d_html(asset, segments, topp_results, chain, checker, html_path)
    print(f"[viz] Exported interactive 3D HTML: {html_path} ({html_path.stat().st_size / (1024 * 1024):.2f} MB)")
    return 0


def _cmd_export_rs(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args.config, None)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    chain = DualArmClosedChain(cfg)

    asset = build_builtin_weldment(args.case)
    seams = extract_weldment_seams(asset)
    checker = DualArmCollisionChecker(cfg, chain, asset)
    segments = plan_weldment_full_cycle(asset, seams, chain, checker, method="ours", seed=42)
    topp_results = solve_full_cycle_toppra(segments, cfg)
    tf_choice = _resolve_task_frame(args.task_frame, cfg)
    single_bundle = compile_multimove_rapid(
        segments,
        topp_results,
        cfg,
        case_id=asset.case_id,
        timing_mode=args.timing_mode,
        wobj_mode=args.wobj_mode,
        enable_world_zones=not args.no_wz,
        task_frame=tf_choice,
    )
    manifest_path = export_station_manifest(asset, cfg, out_dir, rapid_bundle=single_bundle)

    cal_bundle, cal_ref = generate_fk_calibration_rapid(cfg)
    cal_dir = out_dir / "calibration"
    for task_name, mod_text in (("T_ROB1", cal_bundle.rob1_module), ("T_ROB2", cal_bundle.rob2_module)):
        mod_path = cal_dir / task_name / "Module1.mod"
        mod_path.parent.mkdir(parents=True, exist_ok=True)
        mod_path.write_text(mod_text, encoding="utf-8")
    (cal_dir / "calibration_ref.json").write_text(json.dumps(cal_ref, indent=2), encoding="utf-8")

    if args.batch:
        case_bundles: dict[str, tuple[Any, Any]] = {}
        for cid in BUILTIN_CASE_IDS:
            if cid == args.case:
                case_bundles[cid] = (segments, topp_results)
            else:
                b_asset = build_builtin_weldment(cid)
                b_seams = extract_weldment_seams(b_asset)
                b_checker = DualArmCollisionChecker(cfg, chain, b_asset)
                b_segs = plan_weldment_full_cycle(b_asset, b_seams, chain, b_checker, method="ours", seed=42)
                b_topps = solve_full_cycle_toppra(b_segs, cfg)
                case_bundles[cid] = (b_segs, b_topps)

        batch_bundle = compile_batch_timing_rapid(
            case_bundles,
            cfg,
            timing_mode=args.timing_mode,
            wobj_mode=args.wobj_mode,
            enable_world_zones=not args.no_wz,
            task_frame=tf_choice,
        )
        batch_dir = out_dir / "batch_timing"
        for task_name, mod_text in (("T_ROB1", batch_bundle.rob1_module), ("T_ROB2", batch_bundle.rob2_module)):
            mod_path = batch_dir / task_name / "Module1.mod"
            mod_path.parent.mkdir(parents=True, exist_ok=True)
            mod_path.write_text(mod_text, encoding="utf-8")
        (batch_dir / "batch_manifest.json").write_text(
            json.dumps(
                {
                    "cases": list(BUILTIN_CASE_IDS),
                    "sync_count": batch_bundle.sync_count,
                    "segments": batch_bundle.segment_manifest,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"[export-rs] Exported station manifest, calibration harness, and RAPID modules to {manifest_path.parent}")
    return 0


def _cmd_parse_vc_log(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    if not log_path.is_file():
        raise FileNotFoundError(f"VC log file not found: {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_vc_calibration_log(log_text) if args.cal else parse_vc_timing_log(log_text)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    print(f"[parse-vc-log] Parsed {'calibration' if args.cal else 'timing'} log -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``dualweld-opt`` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="dualweld-opt",
        description="DualWeld-Opt: 12-DOF dual-arm closed-chain planning, TOPP-RA, OmniCore RAPID & visualization CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # plan
    p_plan = sub.add_parser("plan", help="Plan a single weldment cycle, run TOPP-RA, compile RAPID, and export 3D HTML")
    p_plan.add_argument("--case", default="case2_oblique_saddle45", choices=list(BUILTIN_CASE_IDS))
    p_plan.add_argument("--stl", nargs="+", type=Path, default=None, help="External .stl/.obj weldment file(s)")
    p_plan.add_argument("--guide", type=Path, default=None, help="Optional guide JSON for external STL")
    p_plan.add_argument("--method", default="ours", choices=list(VALID_METHODS))
    p_plan.add_argument("--speed", type=float, default=None, help="Nominal laser weld speed (mm/s)")
    p_plan.add_argument("--timing-mode", default="time_t", choices=sorted(VALID_TIMING_MODES))
    p_plan.add_argument("--wobj-mode", default="coordinated_moving", choices=sorted(VALID_WOBJ_MODES))
    p_plan.add_argument("--no-wz", action="store_true", help="Omit WorldZones (for controllers without option 3108-1)")
    p_plan.add_argument(
        "--task-frame",
        default="auto_base",
        choices=["auto_base", "rob1_base", "rob2_base", "world"],
        help="Shared MultiMove controller Task Frame (wobj0) convention",
    )
    p_plan.add_argument("--config", type=Path, default=None, help="Optional cell YAML config path")
    p_plan.add_argument("--out", required=True, type=Path, help="Output directory")
    p_plan.set_defaults(func=_cmd_plan)

    # bench
    p_bench = sub.add_parser("bench", help="Run 5x4 ablation benchmark suite and generate Chinese paper plots")
    p_bench.add_argument("--cases", nargs="+", default=None, choices=list(BUILTIN_CASE_IDS))
    p_bench.add_argument("--methods", nargs="+", default=None, choices=list(DEFAULT_METHODS))
    p_bench.add_argument("--speed-sweep", nargs="+", type=float, default=[80.0, 100.0, 120.0, 140.0])
    p_bench.add_argument("--vc-timing", type=Path, default=None, help="Optional parsed VC timing JSON")
    p_bench.add_argument("--config", type=Path, default=None, help="Optional cell YAML config path")
    p_bench.add_argument("--out", required=True, type=Path, help="Output directory")
    p_bench.set_defaults(func=_cmd_bench)

    # viz
    p_viz = sub.add_parser("viz", help="Generate standalone interactive Plotly 3D animation + diagnostic HTML")
    p_viz.add_argument("--case", default="case2_oblique_saddle45", choices=list(BUILTIN_CASE_IDS))
    p_viz.add_argument("--stl", nargs="+", type=Path, default=None, help="External .stl/.obj weldment file(s)")
    p_viz.add_argument("--guide", type=Path, default=None, help="Optional guide JSON for external STL")
    p_viz.add_argument("--method", default="ours", choices=list(VALID_METHODS))
    p_viz.add_argument("--speed", type=float, default=None, help="Nominal laser weld speed (mm/s)")
    p_viz.add_argument("--config", type=Path, default=None, help="Optional cell YAML config path")
    p_viz.add_argument("--out", required=True, type=Path, help="Output HTML file or directory")
    p_viz.set_defaults(func=_cmd_viz)

    # export-rs
    p_exp = sub.add_parser("export-rs", help="Export RobotStudio station manifest, STLs, calibration & MultiMove RAPID")
    p_exp.add_argument("--case", default="case2_oblique_saddle45", choices=list(BUILTIN_CASE_IDS))
    p_exp.add_argument("--batch", action="store_true", help="Also compile all 4 built-in cases into batch_timing/")
    p_exp.add_argument("--timing-mode", default="time_t", choices=sorted(VALID_TIMING_MODES))
    p_exp.add_argument("--wobj-mode", default="coordinated_moving", choices=sorted(VALID_WOBJ_MODES))
    p_exp.add_argument("--no-wz", action="store_true", help="Omit WorldZones (for controllers without option 3108-1)")
    p_exp.add_argument(
        "--task-frame",
        default="auto_base",
        choices=["auto_base", "rob1_base", "rob2_base", "world"],
        help="Shared MultiMove controller Task Frame (wobj0) convention",
    )
    p_exp.add_argument("--config", type=Path, default=None, help="Optional cell YAML config path")
    p_exp.add_argument("--out", required=True, type=Path, help="Output directory")
    p_exp.set_defaults(func=_cmd_export_rs)

    # parse-vc-log
    p_parse = sub.add_parser("parse-vc-log", help="Parse OmniCore VC DUALWELD_TIMING or DUALWELD_CAL log into JSON")
    p_parse.add_argument("--log", required=True, type=Path, help="Input VC log text file")
    p_parse.add_argument("--cal", action="store_true", help="Parse calibration (DUALWELD_CAL/DYN) instead of timing")
    p_parse.add_argument("--out", required=True, type=Path, help="Output JSON path")
    p_parse.set_defaults(func=_cmd_parse_vc_log)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``dualweld-opt``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
