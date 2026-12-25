"""General 3D weldment geometry, seam extraction, and C2 Bishop framing package."""

from dualweld_opt.geometry.seam_extract import (
    extract_seam_from_dual_mesh,
    extract_seam_from_single_mesh,
)
from dualweld_opt.geometry.spline_frame import build_seam_curve
from dualweld_opt.geometry.weldments import (
    BUILTIN_CASE_IDS,
    WeldmentAsset,
    build_builtin_weldment,
    export_weldment_stls,
    load_external_weldment,
)

__all__ = [
    "BUILTIN_CASE_IDS",
    "WeldmentAsset",
    "build_builtin_weldment",
    "build_seam_curve",
    "export_weldment_stls",
    "extract_seam_from_dual_mesh",
    "extract_seam_from_single_mesh",
    "load_external_weldment",
]
