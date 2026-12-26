"""Publication-grade 300 DPI Chinese Matplotlib figures (PNG + SVG) for DualWeld-Opt."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

_PREFERRED_CJK_FONTS = (
    "Microsoft YaHei",
    "Noto Sans SC",
    "SimHei",
    "PingFang SC",
    "WenQuanYi Zen Hei",
    "Source Han Sans SC",
    "Arial Unicode MS",
)

_METHOD_SHORT_ZH: dict[str, str] = {
    "b0_single_arm": "B0\n单臂固定",
    "b1_decoupled_gravity": "B1\n解耦重力",
    "b2_local_clik": "B2\n局部CLIK",
    "b3_stage1_dp": "B3\n阶段一DP",
    "ours": "Ours\n全局+C²+TOPP",
}

_METHOD_COLORS: dict[str, str] = {
    "b0_single_arm": "#64748b",
    "b1_decoupled_gravity": "#e69f00",
    "b2_local_clik": "#cc79a7",
    "b3_stage1_dp": "#0072b2",
    "ours": "#009e73",
}

_CASE_SHORT_ZH: dict[str, str] = {
    "case1_ortho_saddle": "Case-1\n正交鞍形管",
    "case2_oblique_saddle45": "Case-2\n45°斜交马鞍管",
    "case3_curved_manifold": "Case-3\n弯曲歧管",
    "case4_ribbed_frame_multi": "Case-4\n多焊缝框架",
}


def _configure_matplotlib_style() -> None:
    """Detect installed Chinese fonts and apply clean academic styling without warnings."""
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen = [name for name in _PREFERRED_CJK_FONTS if name in installed]
    chosen.append("DejaVu Sans")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": chosen,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, svg_path]


def _plot_fig1_ablation(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 1: 5 methods x 4 weldments multi-panel ablation overview."""
    cases: list[str] = list(summary.get("cases", []))
    methods: list[str] = list(summary.get("methods", []))
    rows_by_key = {(r["case_id"], r["method"]): r for r in summary.get("rows", [])}

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), layout="constrained")
    x = np.arange(len(cases), dtype=np.float64)
    n_m = max(len(methods), 1)
    bar_w = min(0.15, 0.78 / n_m)
    offsets = (np.arange(n_m, dtype=np.float64) - 0.5 * (n_m - 1)) * bar_w

    # Panel (a): Max gravity deviation (deg)
    ax = axes[0, 0]
    for idx, m in enumerate(methods):
        vals = []
        for c in cases:
            row = rows_by_key.get((c, m))
            v = 180.0 if row is None else float(row["max_gravity_dev_deg"])
            vals.append(min(v, 95.0))
        ax.bar(
            x + offsets[idx],
            vals,
            width=bar_w,
            color=_METHOD_COLORS.get(m, "#334155"),
            label=_METHOD_SHORT_ZH.get(m, m).replace("\n", " "),
            edgecolor="#1e293b",
            linewidth=0.4,
        )
    ax.axhline(10.0, color="#dc2626", linestyle="--", linewidth=1.3, label="PA平焊上限 (10°)")
    ax.set_title("(a) 最大熔池重力偏差 (°)")
    ax.set_ylabel("重力偏差 (°)")
    ax.set_xticks(x)
    ax.set_xticklabels([_CASE_SHORT_ZH.get(c, c) for c in cases])
    ax.set_ylim(0.0, 102.0)

    # Panel (b): Minimum 4-class collision clearance (mm)
    ax = axes[0, 1]
    for idx, m in enumerate(methods):
        vals = []
        for c in cases:
            row = rows_by_key.get((c, m))
            v = -60.0 if row is None else float(row["min_clearance_mm"])
            vals.append(max(v, -60.0))
        ax.bar(
            x + offsets[idx],
            vals,
            width=bar_w,
            color=_METHOD_COLORS.get(m, "#334155"),
            edgecolor="#1e293b",
            linewidth=0.4,
        )
    ax.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.3, label="碰撞阈值 (0 mm)")
    ax.axhline(10.0, color="#0284c7", linestyle=":", linewidth=1.2, label="安全裕度 (10 mm)")
    ax.set_title("(b) 4类多体最小碰撞净空 (mm)")
    ax.set_ylabel("最小净空 (mm)")
    ax.set_xticks(x)
    ax.set_xticklabels([_CASE_SHORT_ZH.get(c, c) for c in cases])
    ax.legend(loc="upper right", frameon=True)

    # Panel (c): Minimum manipulability sigma_min
    ax = axes[1, 0]
    for idx, m in enumerate(methods):
        vals = [float(rows_by_key.get((c, m), {}).get("min_sigma", 0.0)) for c in cases]
        ax.bar(
            x + offsets[idx],
            vals,
            width=bar_w,
            color=_METHOD_COLORS.get(m, "#334155"),
            edgecolor="#1e293b",
            linewidth=0.4,
        )
    ax.axhline(0.03, color="#dc2626", linestyle="--", linewidth=1.3, label="奇异门槛 (0.03)")
    ax.set_title("(c) 双臂最小奇异值 $\\sigma_{\\min}$")
    ax.set_ylabel("$\\sigma_{\\min}$")
    ax.set_xticks(x)
    ax.set_xticklabels([_CASE_SHORT_ZH.get(c, c) for c in cases])
    ax.legend(loc="upper right", frameon=True)

    # Panel (d): Method-level feasibility pass rate & mean RMS jerk
    ax = axes[1, 1]
    mx = np.arange(len(methods), dtype=np.float64)
    pass_rates = []
    for m in methods:
        sub = [rows_by_key[(c, m)] for c in cases if (c, m) in rows_by_key]
        rate = 100.0 * sum(1 for r in sub if r["feasible"]) / max(len(sub), 1)
        pass_rates.append(rate)
    bars = ax.bar(
        mx,
        pass_rates,
        width=0.52,
        color=[_METHOD_COLORS.get(m, "#334155") for m in methods],
        edgecolor="#1e293b",
        linewidth=0.6,
    )
    for bar, rate in zip(bars, pass_rates, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(rate + 2.5, 105.0),
            f"{rate:.0f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("(d) 全约束一次通过率 (%)")
    ax.set_ylabel("通过率 (%)")
    ax.set_xticks(mx)
    ax.set_xticklabels([_METHOD_SHORT_ZH.get(m, m) for m in methods])
    ax.set_ylim(0.0, 114.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=min(len(labels), 6),
        frameon=True,
    )
    fig.suptitle("图1  5种规划方法 × 4类工业焊件消融对比总览", fontsize=13, fontweight="bold", y=1.08)
    return _save_both(fig, out_dir, "fig1_ablation_overview")


def _plot_fig2_smoothness(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 2: Stage I discrete DP vs Stage II C2 spline acceleration & jerk smoothness."""
    fig2_data = summary.get("fig2_smoothness", {})
    methods_data = fig2_data.get("methods", {})
    case_id = fig2_data.get("case_id", "case2_oblique_saddle45")

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, layout="constrained")
    b3 = methods_data.get("b3_stage1_dp")
    ours = methods_data.get("ours")

    if b3 is not None:
        s_b3 = np.asarray(b3["s_grid"], dtype=np.float64)
        axes[0].plot(
            s_b3,
            b3["acc_rms_rad_s2"],
            color="#0072b2",
            linewidth=1.5,
            alpha=0.85,
            label=f"阶段一 B3 (离散DP+IK, RMS={b3['rms_acc_rad_s2']:.2f} rad/s²)",
        )
        axes[1].plot(
            s_b3,
            b3["jerk_rms_rad_s3"],
            color="#0072b2",
            linewidth=1.5,
            alpha=0.85,
            label=f"阶段一 B3 (离散DP+IK, RMS={b3['rms_jerk_rad_s3']:.2f} rad/s³)",
        )

    if ours is not None:
        s_ours = np.asarray(ours["s_grid"], dtype=np.float64)
        axes[0].plot(
            s_ours,
            ours["acc_rms_rad_s2"],
            color="#009e73",
            linewidth=2.2,
            label=f"阶段二 Ours ($C^2$ 样条精化, RMS={ours['rms_acc_rad_s2']:.2f} rad/s²)",
        )
        axes[1].plot(
            s_ours,
            ours["jerk_rms_rad_s3"],
            color="#009e73",
            linewidth=2.2,
            label=f"阶段二 Ours ($C^2$ 样条精化, RMS={ours['rms_jerk_rad_s3']:.2f} rad/s³)",
        )

    if b3 is not None and ours is not None and float(b3["rms_jerk_rad_s3"]) > 1e-6:
        drop_pct = 100.0 * (1.0 - float(ours["rms_jerk_rad_s3"]) / float(b3["rms_jerk_rad_s3"]))
        axes[1].text(
            0.02,
            0.86,
            f"RMS Jerk 降幅: {drop_pct:.1f}%",
            transform=axes[1].transAxes,
            fontsize=10,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ecfdf5", "edgecolor": "#009e73"},
        )

    axes[0].set_title(f"(a) 12轴关节角加速度瞬时 RMS 包络 ({case_id})")
    axes[0].set_ylabel("加速度 RMS (rad/s²)")
    axes[0].legend(loc="upper right", frameon=True)

    axes[1].set_title("(b) 12轴关节加加速度 (Jerk) 平滑性对比")
    axes[1].set_ylabel("加加速度 RMS (rad/s³)")
    axes[1].set_xlabel("归一化焊缝弧长 $s \\in [0, 1]$")
    axes[1].legend(loc="upper right", frameon=True)

    fig.suptitle("图2  阶段一离散全局 DP 与阶段二 $C^2$ 连续样条轨迹平滑性对比", fontsize=12.5, fontweight="bold")
    return _save_both(fig, out_dir, "fig2_stage1_vs_stage2_smoothness")


def _plot_fig3_toppra(summary: dict[str, Any], out_dir: Path) -> list[Path]:
    """Figure 3: Coupled TOPP-RA phase plane, bottleneck color bands, and speed sweep."""
    fig3_data = summary.get("fig3_toppra", {})
    weld_seg = fig3_data.get("weld_segment")
    sweep = list(summary.get("speed_sweep", []))

    fig = plt.figure(figsize=(13.5, 7.6), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1.0])
    ax_phase = fig.add_subplot(gs[0, 0])
    ax_speed = fig.add_subplot(gs[1, 0], sharex=ax_phase)
    ax_sweep = fig.add_subplot(gs[:, 1])

    if weld_seg is not None:
        s = np.asarray(weld_seg["s_grid"], dtype=np.float64)
        s_dot = np.asarray(weld_seg["s_dot"], dtype=np.float64)
        sdot_vel = np.asarray(weld_seg["s_dot_vel_env"], dtype=np.float64)
        sdot_proc = np.asarray(weld_seg["s_dot_proc_env"], dtype=np.float64)
        rel_spd = np.asarray(weld_seg["rel_tcp_speed_mm_s"], dtype=np.float64)
        v_target = float(weld_seg["target_weld_speed_mm_s"])
        ret_pct = float(weld_seg["const_speed_retention_pct"])
        labels = list(weld_seg["bottleneck_labels"])

        ax_phase.plot(s, s_dot, color="#0f172a", linewidth=2.2, label="TOPP-RA 最优相轨线 $\\dot{s}(s)$")
        ax_phase.plot(s, sdot_vel, color="#dc2626", linestyle="--", linewidth=1.4, label="12轴关节速度包络")
        ax_phase.plot(s, sdot_proc, color="#0284c7", linestyle=":", linewidth=1.6, label=f"激光焊速上限 ({v_target:.0f} mm/s)")
        ax_phase.fill_between(s, 0.0, s_dot, color="#cbd5e1", alpha=0.35)
        ax_phase.set_title(f"(a) 耦合 TOPP-RA 相平面 $(s, \\dot{{s}})$ ({fig3_data.get('case_id', '')})")
        ax_phase.set_ylabel("路径速度 $\\dot{s}$ (1/s)")
        ax_phase.legend(loc="upper right", frameon=True)

        # Bottom-left: relative laser speed + bottleneck color band
        ax_speed.plot(s, rel_spd, color="#0f172a", linewidth=2.1, label=f"相对激光焊速 (恒速保持率 {ret_pct:.1f}%)")
        ax_speed.axhline(v_target, color="#64748b", linestyle="--", linewidth=1.2, label=f"目标焊速 {v_target:.0f} mm/s")
        ax_speed.axhline(0.95 * v_target, color="#94a3b8", linestyle=":", linewidth=1.0, label="95% 恒速阈值")

        band_color_map = {
            "laser": "#10b981",
            "rob1": "#2563eb",
            "rob2": "#ef4444",
        }
        for i in range(len(s) - 1):
            lbl = labels[i]
            if lbl == "Laser_ConstSpeed":
                key = "laser"
            elif lbl.startswith("ROB1_"):
                key = "rob1"
            else:
                key = "rob2"
            ax_speed.axvspan(s[i], s[i + 1], ymin=0.0, ymax=0.075, color=band_color_map[key], alpha=0.88, linewidth=0)

        legend_handles, legend_labels = ax_speed.get_legend_handles_labels()
        legend_handles.extend(
            [
                Patch(facecolor="#10b981", label="瓶颈: 激光恒速限制"),
                Patch(facecolor="#2563eb", label="瓶颈: ROB_1 关节限制"),
                Patch(facecolor="#ef4444", label="瓶颈: ROB_2 关节限制"),
            ]
        )
        ax_speed.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=7.8)
        ax_speed.set_title("(b) 相对焊速曲线与分段瓶颈归因彩带", pad=18)
        ax_speed.set_ylabel("相对焊速 (mm/s)")
        ax_speed.set_xlabel("归一化焊缝弧长 $s \\in [0, 1]$")
        ax_speed.set_ylim(-0.11 * v_target, max(v_target * 1.25, float(np.max(rel_spd)) * 1.25))

    # Right: speed sensitivity sweep (80 / 100 / 120 / 140 mm/s)
    if sweep:
        spds = [float(item["speed_mm_s"]) for item in sweep]
        rets = [float(item["const_speed_retention_pct"]) for item in sweep]
        arm_bn = [
            float(item["bottleneck_group_pcts"]["ROB1_Limits"])
            + float(item["bottleneck_group_pcts"]["ROB2_Limits"])
            for item in sweep
        ]
        w_times = [float(item["weld_time_s"]) for item in sweep]
        c_times = [float(item["cycle_time_s"]) for item in sweep]
        x = np.arange(len(spds), dtype=np.float64)

        ax_sweep_t = ax_sweep.twinx()
        ax_sweep_t.spines["top"].set_visible(False)

        bars = ax_sweep.bar(x - 0.17, rets, width=0.34, color="#009e73", edgecolor="#1e293b", linewidth=0.5, label="恒速保持率 (%)")
        bars_arm = ax_sweep.bar(x + 0.17, arm_bn, width=0.34, color="#2563eb", alpha=0.82, edgecolor="#1e293b", linewidth=0.5, label="机械臂关节瓶颈占比 (%)")
        l1 = ax_sweep_t.plot(x, c_times, marker="o", color="#0f172a", linewidth=2.0, label="整周期节拍 (s)")
        l2 = ax_sweep_t.plot(x, w_times, marker="s", color="#e69f00", linestyle="--", linewidth=1.8, label="焊接段时间 (s)")

        for bar, r_val in zip(bars, rets, strict=True):
            ax_sweep.text(bar.get_x() + bar.get_width() / 2.0, r_val + 1.5, f"{r_val:.1f}%", ha="center", va="bottom", fontsize=7.8)
        for bar, a_val in zip(bars_arm, arm_bn, strict=True):
            ax_sweep.text(bar.get_x() + bar.get_width() / 2.0, a_val + 1.5, f"{a_val:.1f}%", ha="center", va="bottom", fontsize=7.8)

        ax_sweep.set_title("(c) 多档名义焊速灵敏度分析")
        ax_sweep.set_xticks(x)
        ax_sweep.set_xticklabels([f"{int(v)} mm/s" for v in spds])
        ax_sweep.set_ylabel("百分比 (%)")
        ax_sweep.set_ylim(0.0, 118.0)
        ax_sweep_t.set_ylabel("运行时间 (s)")
        ax_sweep_t.set_ylim(0.0, max(c_times) * 1.28)
        ax_sweep_t.grid(False)

        h1, lb1 = ax_sweep.get_legend_handles_labels()
        h2, lb2 = ax_sweep_t.get_legend_handles_labels()
        ax_sweep.legend(h1 + h2, lb1 + lb2, loc="upper center", ncol=2, frameon=True, fontsize=8)
        _ = l1, l2

    fig.suptitle("图3  12-DOF 耦合 TOPP-RA 相平面、瓶颈切换与焊速灵敏度分析", fontsize=12.5, fontweight="bold")
    return _save_both(fig, out_dir, "fig3_coupled_toppra_bottleneck")


def _extract_vc_details(vc_data: Any) -> tuple[dict[str, float], dict[str, int]]:
    """Normalize parsed VC timing JSON into ``({case_id: total_s}, {case_id: num_fine_segments})``."""
    totals: dict[str, float] = {}
    seg_counts: dict[str, int] = {}
    if isinstance(vc_data, dict):
        for k, v in vc_data.items():
            if isinstance(v, dict) and "total_s" in v:
                cid = str(k)
                totals[cid] = float(v["total_s"])
                n_seg = sum(1 for sk in v if str(sk).startswith("seg_"))
                if n_seg > 0:
                    seg_counts[cid] = n_seg
            elif isinstance(v, (int, float)):
                totals[str(k)] = float(v)
    elif isinstance(vc_data, list):
        for item in vc_data:
            if isinstance(item, dict) and "case_id" in item and "total_s" in item:
                totals[str(item["case_id"])] = float(item["total_s"])
    return totals, seg_counts


def _plot_fig4_vc_timing(
    summary: dict[str, Any],
    out_dir: Path,
    vc_timing_json: Path | None,
) -> list[Path]:
    """Figure 4: Offline TOPP-RA predicted vs OmniCore VC measured cycle-time consistency."""
    cases: list[str] = list(summary.get("cases", []))
    rows_by_key = {(r["case_id"], r["method"]): r for r in summary.get("rows", [])}
    b3_nom = summary.get("b3_nominal_timing", {})

    vc_totals: dict[str, float] = {}
    vc_seg_counts: dict[str, int] = {}
    has_vc = vc_timing_json is not None and Path(vc_timing_json).is_file()
    if has_vc and vc_timing_json is not None:
        vc_raw = json.loads(Path(vc_timing_json).read_text(encoding="utf-8"))
        vc_totals, vc_seg_counts = _extract_vc_details(vc_raw)
        has_vc = len(vc_totals) > 0

    ours_times = [float(rows_by_key.get((c, "ours"), {}).get("total_time_s", 0.0)) for c in cases]
    b3_cons_times = [float(rows_by_key.get((c, "b3_stage1_dp"), {}).get("total_time_s", 0.0)) for c in cases]
    b3_nom_times = [float(b3_nom.get(c, {}).get("b3_nominal_time_s", 0.0)) for c in cases]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), layout="constrained")
    x = np.arange(len(cases), dtype=np.float64)

    # Left panel: Ours vs B3 (and VC measured if provided)
    ax_bar = axes[0]
    if has_vc:
        vc_vals = [float(vc_totals.get(c, np.nan)) for c in cases]
        w = 0.26
        b1 = ax_bar.bar(x - w, ours_times, width=w, color="#009e73", edgecolor="#1e293b", linewidth=0.5, label="Ours 离线预测 (1.0×)")
        b2 = ax_bar.bar(x, [0.0 if math.isnan(v) else v for v in vc_vals], width=w, color="#0284c7", edgecolor="#1e293b", linewidth=0.5, label="OmniCore VC 实测 (含队列清空)")
        b3 = ax_bar.bar(x + w, b3_cons_times, width=w, color="#64748b", alpha=0.82, edgecolor="#1e293b", linewidth=0.5, label="B3 保守对照 (0.6×)")
        for bar, tv in zip(b2, vc_vals, strict=True):
            if not math.isnan(tv):
                ax_bar.text(bar.get_x() + bar.get_width() / 2.0, tv + 0.45, f"{tv:.2f}s", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0369a1")
        for bar, tb in zip(b3, b3_cons_times, strict=True):
            ax_bar.text(bar.get_x() + bar.get_width() / 2.0, tb + 0.45, f"{tb:.1f}s", ha="center", va="bottom", fontsize=7.5, color="#475569")
        _ = b1
    else:
        w = 0.25
        ax_bar.bar(x - w, ours_times, width=w, color="#009e73", edgecolor="#1e293b", linewidth=0.5, label="Ours 离线预测 (1.0×)")
        ax_bar.bar(x, b3_nom_times, width=w, color="#56b4e9", edgecolor="#1e293b", linewidth=0.5, label="B3 名义上限 (1.0×)")
        ax_bar.bar(x + w, b3_cons_times, width=w, color="#0072b2", edgecolor="#1e293b", linewidth=0.5, label="B3 保守基准 (0.6×)")

    ax_bar.set_title("(a) Ours 与 B3 整周期节拍对比 (s)")
    ax_bar.set_ylabel("整周期节拍时间 (s)")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([_CASE_SHORT_ZH.get(c, c) for c in cases])
    ax_bar.set_ylim(0.0, max(b3_cons_times + [10.0]) * 1.14)
    ax_bar.legend(loc="upper left", frameon=True)

    # Right panel: Predicted vs VC parity scatter + +/-5% error band
    ax_sc = axes[1]
    paired = [
        (c, float(rows_by_key[(c, "ours")]["total_time_s"]), float(vc_totals[c]), vc_seg_counts.get(c, 0))
        for c in cases
        if (c, "ours") in rows_by_key and c in vc_totals
    ]
    max_t = max([t for t in ours_times + list(vc_totals.values()) if t > 0.0] + [10.0]) * 1.15
    grid = np.linspace(0.0, max_t, 50)
    ax_sc.plot(grid, grid, color="#0f172a", linewidth=1.4, label="1:1 理想一致线")
    ax_sc.fill_between(grid, 0.95 * grid, 1.05 * grid, color="#cbd5e1", alpha=0.48, label="±5% 误差带")

    if paired:
        servo_q_s = 0.193536  # OmniCore MOC.cfg std_servo_queue_time per fine SyncMoveOff boundary
        px = [p[1] for p in paired]
        py = [p[2] for p in paired]
        ax_sc.scatter(px, py, s=78, color="#0284c7", edgecolor="#0f172a", zorder=6, label="VC 整周期实测（含 fine 队列清空）")

        adj_pts = [(c, tx, ty - n_seg * servo_q_s) for c, tx, ty, n_seg in paired if n_seg > 0]
        if adj_pts:
            ax_sc.scatter(
                [p[1] for p in adj_pts],
                [p[2] for p in adj_pts],
                s=70,
                marker="D",
                color="#009e73",
                edgecolor="#0f172a",
                zorder=7,
                label="扣伺服队列后净运动时间 (0.194s/段)",
            )
            for _, tx, ty, n_seg in paired:
                if n_seg > 0:
                    ax_sc.plot([tx, tx], [ty - n_seg * servo_q_s, ty], color="#94a3b8", linestyle=":", linewidth=1.1, zorder=4)

        # Deterministic non-overlapping offsets for closely spaced cases (e.g., Case-1 & Case-2).
        offsets_map = {
            "case1": (16, -24),
            "case2": (-68, 18),
            "case3": (-58, 16),
            "case4": (-68, 12),
        }
        for idx, (cid, tx, ty, n_seg) in enumerate(paired):
            short_lbl = cid.split("_")[0].replace("case", "Case-")
            err_pct = 100.0 * (ty - tx) / max(tx, 1e-9)
            xytext = offsets_map.get(cid.split("_")[0], (8, 8 if idx % 2 == 0 else -18))
            if n_seg > 0:
                adj_pct = 100.0 * ((ty - n_seg * servo_q_s) - tx) / max(tx, 1e-9)
                txt = f"{short_lbl}\n实测 {err_pct:+.1f}% / 净 {adj_pct:+.1f}%"
            else:
                txt = f"{short_lbl} ({err_pct:+.1f}%)"
            ax_sc.annotate(
                txt,
                (tx, ty),
                textcoords="offset points",
                xytext=xytext,
                fontsize=8.0,
                arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.75},
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.92},
            )
        if adj_pts:
            ax_sc.text(
                0.98,
                0.04,
                "OmniCore 实测偏差物理归因 (MOC.cfg):\n"
                "• fine 停顿伺服队列清空: 0.1935 s/段\n"
                "• 4 ms IPO 插补周期向上量化",
                transform=ax_sc.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.8,
                color="#334155",
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )
        ax_sc.set_title("(b) 离线 TOPP-RA 预测 vs OmniCore VC 实测一致性")
    else:
        ax_sc.scatter(ours_times, ours_times, s=65, facecolors="none", edgecolors="#009e73", linewidths=1.8, label="离线预测占位点")
        ax_sc.text(
            0.5,
            0.55,
            "离线预测对照（待 Task 10 真机 VC 实测回填）",
            transform=ax_sc.transAxes,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#b45309",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#fef3c7", "edgecolor": "#d97706"},
        )
        ax_sc.set_title("(b) 离线预测对照（待 Task 10 真机 VC 实测回填）")

    ax_sc.set_xlabel("离线 TOPP-RA 预测节拍 (s)")
    ax_sc.set_ylabel("OmniCore VC 实测节拍 (s)")
    ax_sc.set_xlim(0.0, max_t)
    ax_sc.set_ylim(0.0, max_t)
    ax_sc.legend(loc="upper left", frameon=True, fontsize=8.0)

    title_suffix = "（含 VC 实测对标）" if has_vc else "（离线预测模式）"
    fig.suptitle(f"图4  节拍预测与 OmniCore 虚拟控制器时间一致性验证{title_suffix}", fontsize=12.5, fontweight="bold")
    return _save_both(fig, out_dir, "fig4_vc_timing_validation")


def generate_paper_figures(
    benchmark_json: Path,
    out_dir: Path,
    *,
    vc_timing_json: Path | None = None,
) -> list[Path]:
    """Generate 300 DPI Chinese paper figures 1-4 (both PNG and SVG) from benchmark JSON."""
    json_path = Path(benchmark_json)
    if not json_path.is_file():
        raise FileNotFoundError(f"Benchmark JSON not found: {json_path}")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    _configure_matplotlib_style()

    summary = json.loads(json_path.read_text(encoding="utf-8"))
    out_paths: list[Path] = []
    out_paths.extend(_plot_fig1_ablation(summary, target_dir))
    out_paths.extend(_plot_fig2_smoothness(summary, target_dir))
    out_paths.extend(_plot_fig3_toppra(summary, target_dir))
    out_paths.extend(_plot_fig4_vc_timing(summary, target_dir, vc_timing_json))
    return out_paths
