"""Ablation benchmark runner and telemetry aggregation."""

from dualweld_opt.benchmarks.runner import (
    DEFAULT_METHODS,
    extract_weldment_seams,
    run_ablation_benchmark,
    weighted_retention_pct,
)

__all__ = [
    "DEFAULT_METHODS",
    "extract_weldment_seams",
    "run_ablation_benchmark",
    "weighted_retention_pct",
]
